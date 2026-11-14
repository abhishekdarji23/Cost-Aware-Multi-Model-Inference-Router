"""Resumable multi-tier trace collector for CAMIR."""

import uuid
from typing import Any, Dict, List, Optional
from camir.accounting.cost import calculate_token_cost
from camir.tiers.base import BaseTier
from camir.traces.schema import TraceRow
from camir.traces.store import TraceStore
from camir.utils.hashing import compute_config_hash


class TraceCollector:
    """Collects inference traces across Small, Medium, and Large tiers with caching."""

    def __init__(
        self,
        store: TraceStore,
        small_tier: Optional[BaseTier] = None,
        medium_tier: Optional[BaseTier] = None,
        hosted_tier: Optional[BaseTier] = None,
    ):
        self.store = store
        self.tiers: Dict[str, Optional[BaseTier]] = {
            "small": small_tier,
            "medium": medium_tier,
            "large": hosted_tier,
        }

    def collect_prompt_traces(
        self,
        prompt_item: Dict[str, Any],
        max_tokens: int = 128,
        skip_medium: bool = False,
        skip_large: bool = False,
    ) -> List[TraceRow]:
        """Collect traces for a single prompt across all enabled tiers."""
        prompt_id = prompt_item["prompt_id"]
        dataset = prompt_item.get("dataset", "unknown")
        prompt_text = prompt_item["prompt"]

        results: List[TraceRow] = []

        for tier_name, tier_adapter in self.tiers.items():
            if tier_adapter is None:
                continue
            if tier_name == "medium" and skip_medium:
                continue
            if tier_name == "large" and skip_large:
                continue

            config = {
                "model_id": tier_adapter.model_id,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "seed": 42,
                "prompt_template": "chat_instruct",
            }
            config_hash = compute_config_hash(config)

            # Check cache
            existing = self.store.get_trace(
                prompt_id=prompt_id, tier=tier_name, config_hash=config_hash
            )
            if existing is not None:
                results.append(existing)
                continue

            # Execute inference
            tier_res = tier_adapter.generate(
                prompt=prompt_text,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42,
            )

            cost_usd = calculate_token_cost(
                tier_res.model_id, tier_res.prompt_tokens, tier_res.output_tokens
            )

            # Extract answer token logprob if available
            ans_logprob = None
            if tier_res.logprobs:
                ans_logprob = tier_res.logprobs[0].logprob

            trace_row = TraceRow(
                trace_id=str(uuid.uuid4()),
                prompt_id=prompt_id,
                dataset=dataset,
                tier=tier_name,
                model_id=tier_res.model_id,
                config_hash=config_hash,
                prompt_text=prompt_text,
                output_text=tier_res.text,
                prompt_tokens=tier_res.prompt_tokens,
                output_tokens=tier_res.output_tokens,
                answer_token_logprob=ans_logprob,
                cost_usd=cost_usd,
                t_prefill_s=tier_res.timing.t_prefill_s,
                t_ttft_s=tier_res.timing.t_ttft_s,
                t_decode_s=tier_res.timing.t_decode_s,
                t_total_s=tier_res.timing.t_total_s,
                tpot_s=tier_res.timing.tpot_s,
                energy_j=tier_res.energy_j,
                energy_method=tier_res.energy_method,
                cache_disabled=tier_res.timing.cache_disabled,
                thermal_state=tier_res.timing.thermal_state,
                hardware_profile=tier_res.hardware_profile,
            )

            self.store.save_trace(trace_row)
            results.append(trace_row)

        return results

