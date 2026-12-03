"""Offline replay over cached traces (Phase 2).

1. build_outcomes(): join prompts with cached TraceRows and score every (prompt, tier) answer
   exactly once. Result: one row per (prompt_id, tier) with correctness, $, s, J and signals.
2. ReplayEngine.evaluate(policy): for each prompt the policy names the tiers it calls; the last
   one is served. Every call is charged:
       dollars  = sum of call costs
       seconds  = sum of call latencies (calls are sequential)
       joules   = sum of LOCAL call energies (estimated). Hosted calls add 0 local joules: the
                  provider's energy is unknown, so J/query is "energy spent on this laptop".
   The three are reported side by side and never combined.

Only prompts with traces for every tier in `tiers` are replayed, so all policies are compared on
the same prompt set. Accuracy uses scorable prompts only (correct is not None).
"""

import zlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from camir.evaluation.scorers import score_prediction
from camir.replay.baselines import TIER_ORDER, BasePolicy, RandomMixPolicy, fit_logistic, predict_logistic, prompt_features
from camir.traces.store import TraceStore

SIGNALS = ("mean_logprob", "min_logprob", "mean_top2_margin", "answer_token_logprob")


def build_outcomes(prompts: Iterable[Dict], store: TraceStore) -> pd.DataFrame:
    by_id = {p["prompt_id"]: p for p in prompts}
    verif = {}
    for v in store.get_all_verifications():
        if v.candidate_tier == "small":
            verif[v.prompt_id] = v
    # If a prompt/tier was traced under more than one config (e.g. after a library upgrade),
    # keep only the newest row so each (prompt, tier) is counted once.
    latest = {}
    for t in store.get_all_traces():
        k = (t.prompt_id, t.tier)
        if k not in latest or t.created_at > latest[k].created_at:
            latest[k] = t
    if len(latest) < store.count_traces():
        print(f"[replay] note: {store.count_traces() - len(latest)} older duplicate rows ignored")
    rows = []
    for t in latest.values():
        p = by_id.get(t.prompt_id)
        if p is None:
            continue
        correct = score_prediction(
            p["dataset"], t.output_text, p.get("reference_answer", ""), p.get("metadata", {}), prompt=p["prompt"]
        )
        v = verif.get(t.prompt_id) if t.tier == "small" else None
        rows.append(
            {
                "prompt_id": t.prompt_id,
                "group_id": p.get("group_id", t.prompt_id),
                "dataset": p["dataset"],
                "is_perturbed": bool(p.get("is_perturbed", False)),
                "noise_type": p.get("noise_type", "clean"),
                "tier": t.tier,
                "model_id": t.model_id,
                "correct": correct,
                "finish_reason": t.finish_reason,
                "prompt_tokens": t.prompt_tokens,
                "output_tokens": t.output_tokens,
                "cost_usd": t.cost_usd,
                "t_total_s": t.t_total_s,
                "t_ttft_s": t.t_ttft_s,
                "tpot_s": t.tpot_s,
                "ttft_measured": t.ttft_measured,
                "energy_j": t.energy_j,
                "energy_method": t.energy_method,
                "thermal_state": t.thermal_state,
                **{s: getattr(t, s) for s in SIGNALS},
                "verifier_mean_logprob": v.mean_logprob if v else None,
                "verifier_min_logprob": v.min_logprob if v else None,
                "verifier_t_s": v.t_prefill_s if v else None,
                "verifier_energy_j": v.energy_j if v else None,
            }
        )
    return pd.DataFrame(rows)


def _local_joules(x) -> float:
    """Energy of a call on this machine; hosted/unknown energy (None or NaN) counts as 0 local J."""
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


@dataclass
class PolicyEvaluationResult:
    policy_name: str
    n_prompts: int
    n_scored: int
    accuracy: float
    avg_cost_usd: float
    mean_latency_s: float
    p50_latency_s: float
    p95_latency_s: float
    p99_latency_s: float
    avg_energy_j: float
    tier_distribution: Dict[str, float]
    escalation_rate: float
    wasted_latency_share: float
    wasted_energy_share: float
    wasted_cost_share: float
    per_source_accuracy: Dict[str, float] = field(default_factory=dict)

    def as_row(self) -> Dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("tier_distribution", "per_source_accuracy")}
        d.update({f"share_{t}": v for t, v in self.tier_distribution.items()})
        return d


class ReplayEngine:
    def __init__(self, outcomes: pd.DataFrame, prompts: Iterable[Dict], tiers: Optional[Sequence[str]] = None):
        self.prompts = {p["prompt_id"]: p for p in prompts}
        have = [t for t in TIER_ORDER if t in set(outcomes["tier"])] if len(outcomes) else []
        self.tiers = [t for t in TIER_ORDER if t in (tiers or have)]
        complete = outcomes.groupby("prompt_id")["tier"].apply(lambda s: set(self.tiers) <= set(s))
        ids = sorted(complete[complete].index)
        self.outcomes = outcomes[outcomes.prompt_id.isin(ids) & outcomes.tier.isin(self.tiers)]
        self.by_prompt: Dict[str, Dict[str, Dict]] = {}
        for rec in self.outcomes.to_dict("records"):
            self.by_prompt.setdefault(rec["prompt_id"], {})[rec["tier"]] = rec
        self.prompt_ids = ids

    def evaluate(self, policy: BasePolicy, prompt_ids: Optional[Sequence[str]] = None) -> PolicyEvaluationResult:
        if isinstance(policy, RandomMixPolicy):
            policy.reset()
        ids = list(prompt_ids) if prompt_ids is not None else self.prompt_ids
        lat, cost, energy, served_correct, served_ds = [], [], [], [], []
        w_lat = w_cost = w_energy = 0.0
        counts = {t: 0 for t in self.tiers}
        escalations = 0
        for pid in ids:
            oc = self.by_prompt[pid]
            calls = policy.calls(self.prompts[pid], oc, self.tiers)
            served = calls[-1]
            counts[served] += 1
            escalations += len(calls) > 1
            c_lat = [oc[t]["t_total_s"] for t in calls]
            c_cost = [oc[t]["cost_usd"] for t in calls]
            # Hosted calls have no energy figure (None/NaN): they add 0 *local* joules.
            c_en = [_local_joules(oc[t]["energy_j"]) for t in calls]
            lat.append(sum(c_lat))
            cost.append(sum(c_cost))
            energy.append(sum(c_en))
            w_lat += sum(c_lat[:-1])
            w_cost += sum(c_cost[:-1])
            w_energy += sum(c_en[:-1])
            served_correct.append(oc[served]["correct"])
            served_ds.append(oc[served]["dataset"])
        n = max(1, len(ids))
        scored = [(c, d) for c, d in zip(served_correct, served_ds) if c is not None]
        acc = float(np.mean([c for c, _ in scored])) if scored else float("nan")
        per_src = {}
        for d in sorted({d for _, d in scored}):
            vals = [c for c, dd in scored if dd == d]
            per_src[d] = float(np.mean(vals))
        la = np.array(lat) if lat else np.zeros(1)
        return PolicyEvaluationResult(
            policy_name=policy.name,
            n_prompts=len(ids),
            n_scored=len(scored),
            accuracy=acc,
            avg_cost_usd=float(np.sum(cost) / n),
            mean_latency_s=float(la.mean()),
            p50_latency_s=float(np.percentile(la, 50)),
            p95_latency_s=float(np.percentile(la, 95)),
            p99_latency_s=float(np.percentile(la, 99)),
            avg_energy_j=float(np.sum(energy) / n),
            tier_distribution={t: counts[t] / n for t in self.tiers},
            escalation_rate=escalations / n,
            wasted_latency_share=w_lat / max(1e-12, float(np.sum(lat))),
            wasted_energy_share=w_energy / max(1e-12, float(np.sum(energy))),
            wasted_cost_share=w_cost / max(1e-12, float(np.sum(cost))) if np.sum(cost) > 0 else 0.0,
            per_source_accuracy=per_src,
        )


def crossfit_feature_router(engine: ReplayEngine, folds: int = 5, seed: int = 42) -> Dict[str, float]:
    """P(small correct) per prompt from a logistic model fitted on the other folds.

    Folds are formed over group_id, so a prompt's noisy twins never train its own prediction.
    """
    rows = engine.outcomes[(engine.outcomes.tier == "small") & engine.outcomes.correct.notna()]
    groups = sorted(rows.group_id.unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    fold_of = {g: i % folds for i, g in enumerate(groups)}
    X_all = {pid: prompt_features(engine.prompts[pid]["prompt"]) for pid in engine.prompt_ids}
    out: Dict[str, float] = {}
    for f in range(folds):
        tr = rows[rows.group_id.map(fold_of) != f]
        X = np.stack([X_all[p] for p in tr.prompt_id])
        y = tr.correct.astype(float).values
        params = fit_logistic(X, y)
        for pid in engine.prompt_ids:
            g = engine.prompts[pid].get("group_id", pid)
            if fold_of.get(g, zlib.crc32(g.encode()) % folds) == f:
                out[pid] = float(predict_logistic(params, X_all[pid][None, :])[0])
    return out


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Probability a random correct answer scores higher than a random wrong one (ties = 0.5)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))
