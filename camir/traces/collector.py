"""Resumable multi-tier trace collector.

For each prompt and each enabled tier, a TraceRow is produced once and cached under
(prompt_id, tier, config_hash). Re-running skips finished rows, so an interrupted run can be
restarted and hosted calls are never paid for twice.

With a verifier tier configured, the verifier also scores the small tier's answer in one
prefill pass (VerificationRow). These are the verification traces Phase 3 (P5) replays.
"""

import json
import uuid
from typing import Any, Dict, List, Optional

from camir.accounting.cost import calculate_token_cost
from camir.tiers.base import BaseTier
from camir.tiers.prompting import PROMPT_TEMPLATE_VERSION, max_tokens_for, system_prompt_for
from camir.traces.schema import TierResult, TokenLogprob, TraceRow, VerificationRow
from camir.traces.store import TraceStore
from camir.utils.hashing import compute_config_hash

MC_LETTERS = set("ABCDEFGHIJ")


def tier_config_hash(tier: BaseTier, max_tokens: int) -> str:
    return compute_config_hash(
        {
            "model_id": tier.model_id,
            "quantization": getattr(tier, "quantization", "unknown"),
            "backend": getattr(tier, "backend_name", "unknown"),
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "prompt_template": PROMPT_TEMPLATE_VERSION,
            "hardware_profile": getattr(tier, "hardware_profile", None),
            "reasoning_effort": getattr(tier, "reasoning_effort", None),
        }
    )


def answer_letter_logprob(logprobs: List[TokenLogprob]) -> Optional[float]:
    """Log-prob of the first choice-letter token (MC prompts), scanning the first 8 tokens."""
    for lp in logprobs[:8]:
        if lp.token_str.strip().strip("().:").upper() in MC_LETTERS and len(lp.token_str.strip("() .:\n")) == 1:
            return lp.logprob
    return None


def build_trace_row(item: Dict[str, Any], tier_name: str, config_hash: str, res: TierResult) -> TraceRow:
    lps = [lp.logprob for lp in res.logprobs]
    margins = [lp.top2_margin for lp in res.logprobs if lp.top2_margin is not None]
    is_mc = item.get("scorer") == "multiple_choice"
    return TraceRow(
        trace_id=str(uuid.uuid4()),
        prompt_id=item["prompt_id"],
        group_id=item.get("group_id", item["prompt_id"]),
        dataset=item.get("dataset", "unknown"),
        tier=tier_name,
        model_id=res.model_id,
        config_hash=config_hash,
        prompt_text=item["prompt"],
        output_text=res.text,
        finish_reason=res.finish_reason,
        prompt_tokens=res.prompt_tokens,
        output_tokens=res.output_tokens,
        mean_logprob=round(sum(lps) / len(lps), 5) if lps else None,
        min_logprob=round(min(lps), 5) if lps else None,
        mean_top2_margin=round(sum(margins) / len(margins), 5) if margins else None,
        answer_token_logprob=answer_letter_logprob(res.logprobs) if is_mc else None,
        token_logprobs_json=json.dumps([round(x, 4) for x in lps]) if lps else None,
        cost_usd=calculate_token_cost(res.model_id, res.prompt_tokens, res.output_tokens),
        t_load_s=res.timing.t_load_s,
        t_prefill_s=res.timing.t_prefill_s,
        t_ttft_s=res.timing.t_ttft_s,
        t_decode_s=res.timing.t_decode_s,
        t_total_s=res.timing.t_total_s,
        tpot_s=res.timing.tpot_s,
        ttft_measured=res.timing.ttft_measured,
        energy_j=res.energy_j,
        energy_method=res.energy_method,
        cache_disabled=res.timing.cache_disabled,
        thermal_state=res.timing.thermal_state,
        hardware_profile=res.hardware_profile,
    )


class TraceCollector:
    def __init__(
        self,
        store: TraceStore,
        small_tier: Optional[BaseTier] = None,
        medium_tier: Optional[BaseTier] = None,
        hosted_tier: Optional[BaseTier] = None,
        verifier_tier: Optional[BaseTier] = None,
    ):
        self.store = store
        self.tiers: Dict[str, Optional[BaseTier]] = {
            "small": small_tier,
            "medium": medium_tier,
            "large": hosted_tier,
        }
        self.verifier = verifier_tier
        self.new_rows = 0
        self.cache_hits = 0

    def collect_one(self, item: Dict[str, Any], tier_name: str) -> Optional[TraceRow]:
        tier = self.tiers.get(tier_name)
        if tier is None:
            return None
        max_tokens = max_tokens_for(item)
        chash = tier_config_hash(tier, max_tokens)
        cached = self.store.get_trace(item["prompt_id"], tier_name, chash)
        if cached is not None:
            self.cache_hits += 1
            return cached
        res = tier.generate(
            prompt=item["prompt"],
            max_tokens=max_tokens,
            temperature=0.0,
            seed=42,
            system_prompt=system_prompt_for(item),
        )
        row = build_trace_row(item, tier_name, chash, res)
        if self.store.save_trace(row):
            self.new_rows += 1
        return row

    def verify_one(self, item: Dict[str, Any], candidate: TraceRow) -> Optional[VerificationRow]:
        """Verifier scores the candidate's answer (prefill only)."""
        if self.verifier is None or not hasattr(self.verifier, "score_prefill"):
            return None
        vhash = compute_config_hash(
            {
                "model_id": self.verifier.model_id,
                "quantization": getattr(self.verifier, "quantization", "unknown"),
                "prompt_template": PROMPT_TEMPLATE_VERSION + "+prefill_verify",
                "max_tokens": 0,
            }
        )
        cached = self.store.get_verification(item["prompt_id"], candidate.tier, candidate.config_hash, vhash)
        if cached is not None:
            return cached
        lps, secs, joules, method = self.verifier.score_prefill(
            item["prompt"], candidate.output_text, system_prompt_for(item)
        )
        from camir.utils.hardware import get_thermal_state

        row = VerificationRow(
            verification_id=str(uuid.uuid4()),
            prompt_id=item["prompt_id"],
            candidate_tier=candidate.tier,
            candidate_config_hash=candidate.config_hash,
            verifier_tier=self.verifier.tier_name,
            verifier_model_id=self.verifier.model_id,
            verifier_config_hash=vhash,
            answer_tokens=len(lps),
            mean_logprob=round(sum(lps) / len(lps), 5),
            min_logprob=round(min(lps), 5),
            cost_usd=0.0,
            t_prefill_s=secs,
            energy_j=joules,
            energy_method=method,
            thermal_state=get_thermal_state(),
        )
        self.store.save_verification(row)
        return row

    def collect_prompt_traces(self, item: Dict[str, Any], verify_small: bool = False) -> List[TraceRow]:
        rows = []
        for tier_name in ("small", "medium", "large"):
            row = self.collect_one(item, tier_name)
            if row is not None:
                rows.append(row)
                if verify_small and tier_name == "small":
                    self.verify_one(item, row)
        return rows
