"""S5 / E7: does a live run agree with replay?

Re-runs N already-traced prompts live on the local tiers with the identical config (greedy, same
template, same token budget) and compares against the cached rows: identical text, same score,
and live/cached latency ratio. Nothing is written to the trace database.

    python scripts/run_s5_fidelity.py --n 50 [--tiers small medium]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from camir.evaluation.scorers import score_prediction  # noqa: E402
from camir.tiers.mlx_local import LocalMLXTier, MediumMLXTier  # noqa: E402
from camir.tiers.prompting import max_tokens_for, system_prompt_for  # noqa: E402
from camir.traces.collector import tier_config_hash  # noqa: E402
from camir.traces.store import TraceStore  # noqa: E402
from camir.utils.checkpoint import CheckpointManager  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--tiers", nargs="+", default=["small", "medium"])
    ap.add_argument("--prompts", default="data/test_group.jsonl")
    args = ap.parse_args()

    prompts = {p["prompt_id"]: p for p in (json.loads(l) for l in open(REPO / args.prompts))}
    store = TraceStore()
    tiers = {"small": LocalMLXTier(), "medium": MediumMLXTier()}
    lines = [f"S5 replay-vs-live fidelity (n up to {args.n} per tier)", ""]
    for name in args.tiers:
        tier = tiers[name]
        cached = sorted((t for t in store.get_all_traces() if t.tier == name and t.prompt_id in prompts),
                        key=lambda t: t.prompt_id)
        # spread the sample over sources
        by_ds = {}
        for t in cached:
            by_ds.setdefault(t.dataset, []).append(t)
        sample, i = [], 0
        while len(sample) < args.n and any(by_ds.values()):
            ds = sorted(by_ds)[i % len(by_ds)]
            if by_ds[ds]:
                sample.append(by_ds[ds].pop(0))
            i += 1
        same_text = same_score = 0
        ratios = []
        for t in sample:
            p = prompts[t.prompt_id]
            if t.config_hash != tier_config_hash(tier, max_tokens_for(p)):
                continue
            r = tier.generate(p["prompt"], max_tokens=max_tokens_for(p), system_prompt=system_prompt_for(p))
            same_text += r.text == t.output_text
            s_live = score_prediction(p["dataset"], r.text, p.get("reference_answer", ""), p.get("metadata", {}), prompt=p["prompt"])
            s_cached = score_prediction(p["dataset"], t.output_text, p.get("reference_answer", ""), p.get("metadata", {}), prompt=p["prompt"])
            same_score += s_live == s_cached
            if t.t_total_s > 0:
                ratios.append(r.timing.t_total_s / t.t_total_s)
        n = len(ratios)
        line = (f"{name}: {n} prompts | identical text {same_text}/{n} | same score {same_score}/{n} | "
                f"live/cached latency ratio median {np.median(ratios):.2f} (p10 {np.percentile(ratios, 10):.2f}, "
                f"p90 {np.percentile(ratios, 90):.2f})" if n else f"{name}: no comparable cached rows")
        print(line, flush=True)
        lines.append(line)
    CheckpointManager(phase=2).save_output("s5_fidelity_summary", "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
