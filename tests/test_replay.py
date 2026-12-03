"""Replay engine and Phase 2 baselines on a hand-built outcome table."""

import math

import pandas as pd

from camir.replay.baselines import (
    AlwaysTierPolicy,
    ComplexityRouterPolicy,
    FeatureRouterPolicy,
    LogprobCascadePolicy,
    OraclePolicy,
    RandomMixPolicy,
    complexity_score,
)
from camir.replay.engine import ReplayEngine, auroc


def _outcomes():
    rows = []
    # p1: small wrong (low conf), medium right. p2: small right (high conf). p3: wildchat, unscorable.
    spec = {
        "p1": ("arc_easy", {"small": (False, -1.0, 1.0, 1.0), "medium": (True, -0.1, 4.0, 4.0)}),
        "p2": ("arc_easy", {"small": (True, -0.05, 1.0, 1.0), "medium": (True, -0.05, 4.0, 4.0)}),
        "p3": ("wildchat", {"small": (None, -0.3, 2.0, 2.0), "medium": (None, -0.2, 8.0, 8.0)}),
    }
    for pid, (ds, tiers) in spec.items():
        for t, (corr, lp, sec, joules) in tiers.items():
            rows.append(dict(prompt_id=pid, group_id=pid, dataset=ds, is_perturbed=False, tier=t, correct=corr,
                             cost_usd=0.0, t_total_s=sec, energy_j=joules, mean_logprob=lp, min_logprob=lp,
                             mean_top2_margin=1.0, answer_token_logprob=None))
    prompts = [{"prompt_id": p, "prompt": "Question?", "group_id": p} for p in spec]
    return pd.DataFrame(rows), prompts


def test_always_and_oracle():
    oc, prompts = _outcomes()
    eng = ReplayEngine(oc, prompts)
    assert eng.tiers == ["small", "medium"]
    s = eng.evaluate(AlwaysTierPolicy("small"))
    assert s.n_prompts == 3 and s.n_scored == 2 and s.accuracy == 0.5  # wildchat excluded from accuracy
    o = eng.evaluate(OraclePolicy())
    assert o.accuracy == 1.0 and o.tier_distribution["medium"] == 1 / 3


def test_cascade_pays_for_rejected_small_attempt():
    oc, prompts = _outcomes()
    eng = ReplayEngine(oc, prompts)
    r = eng.evaluate(LogprobCascadePolicy(tau=-0.5))
    # p1 escalates: 1 s small + 4 s medium; p2 stays small: 1 s; p3 small accepted (-0.3 >= -0.5): 2 s
    assert math.isclose(r.mean_latency_s, (5 + 1 + 2) / 3)
    assert math.isclose(r.avg_energy_j, (5 + 1 + 2) / 3)
    assert r.escalation_rate == 1 / 3 and r.accuracy == 1.0
    assert math.isclose(r.wasted_latency_share, 1 / 8)


def test_cascade_extremes_match_always_policies():
    oc, prompts = _outcomes()
    eng = ReplayEngine(oc, prompts)
    assert eng.evaluate(LogprobCascadePolicy(tau=-math.inf)).accuracy == eng.evaluate(AlwaysTierPolicy("small")).accuracy
    hi = eng.evaluate(LogprobCascadePolicy(tau=math.inf))
    assert hi.escalation_rate == 1.0 and hi.tier_distribution["medium"] == 1.0


def test_incomplete_prompts_are_dropped():
    oc, prompts = _outcomes()
    oc = oc[~((oc.prompt_id == "p2") & (oc.tier == "medium"))]
    assert ReplayEngine(oc, prompts).prompt_ids == ["p1", "p3"]


def test_random_mix_is_reproducible():
    oc, prompts = _outcomes()
    eng = ReplayEngine(oc, prompts)
    pol = RandomMixPolicy(seed=7)
    assert eng.evaluate(pol).tier_distribution == eng.evaluate(pol).tier_distribution


def test_feature_and_complexity_routers():
    oc, prompts = _outcomes()
    eng = ReplayEngine(oc, prompts)
    r = eng.evaluate(FeatureRouterPolicy({"p1": 0.2, "p2": 0.9, "p3": 0.9}, threshold=0.5))
    assert r.accuracy == 1.0
    assert complexity_score("What is 2+2?") < complexity_score("def f(x):\n    return x  # explain why, step by step")
    assert eng.evaluate(ComplexityRouterPolicy()).n_prompts == 3


def test_auroc():
    assert auroc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert auroc([0.1, 0.9], [True, False]) == 0.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5


def test_hosted_calls_add_zero_local_energy_not_nan():
    oc, prompts = _outcomes()
    oc = oc.copy()
    oc.loc[oc.tier == "medium", "energy_j"] = None  # behave like a hosted tier (no energy figure)
    r = ReplayEngine(oc, prompts).evaluate(AlwaysTierPolicy("medium"))
    assert r.avg_energy_j == 0.0
    c = ReplayEngine(oc, prompts).evaluate(LogprobCascadePolicy(tau=-0.5))
    assert not math.isnan(c.avg_energy_j) and math.isclose(c.avg_energy_j, (1 + 1 + 2) / 3)
