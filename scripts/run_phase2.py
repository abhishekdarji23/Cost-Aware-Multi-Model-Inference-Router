"""Phase 2 replay: E1 table, baseline frontier, verifier analysis — all from cached traces.

Reads traces/camir_traces.sqlite (filled by scripts/collect_traces.py); makes no model calls.
Writes to results/phase_2/ and checkpoints/phase_2/outputs/phase2_summary.txt:

  e1_table.csv / .md         per source x tier: quality, $, TTFT, TPOT, p50/p95/p99, energy
  baselines.csv / .md        every Phase 2 baseline, replayed on the same prompt set
  cascade_sweep.csv          log-prob cascade at many thresholds (frontier curve)
  feature_sweep.csv          feature router at many thresholds
  frontier_latency.png       accuracy vs mean latency/query
  frontier_energy.png        accuracy vs energy/query (estimated)
  frontier_cost.png          accuracy vs $/query (only when the hosted tier was collected)
  verification.md            7B prefill verifier vs small-tier correctness (AUROC), cost of a check
  outcomes.csv               one row per (prompt, tier): correctness, $, s, J, signals (no text)
  sample_outputs.md          example prompts with each tier's answer and its score
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from camir.replay.baselines import (  # noqa: E402
    AlwaysTierPolicy,
    ComplexityRouterPolicy,
    FeatureRouterPolicy,
    LogprobCascadePolicy,
    OraclePolicy,
    RandomMixPolicy,
)
from camir.replay.engine import ReplayEngine, auroc, build_outcomes, crossfit_feature_router  # noqa: E402
from camir.traces.store import TraceStore  # noqa: E402
from camir.utils.checkpoint import CheckpointManager  # noqa: E402
from camir.utils.hardware import get_hardware_info  # noqa: E402

OUT = REPO / "results" / "phase_2"


def load_jsonl(p: Path) -> List[Dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


# --------------------------------------------------------------------------- E1
def e1_table(eng: ReplayEngine) -> pd.DataFrame:
    rows = []
    oc = eng.outcomes
    for ds in sorted(oc.dataset.unique()) + ["ALL"]:
        sub_ds = oc if ds == "ALL" else oc[oc.dataset == ds]
        for t in eng.tiers:
            s = sub_ds[sub_ds.tier == t]
            if s.empty:
                continue
            sc = s[s.correct.notna()]
            clean = sc[~sc.is_perturbed]
            lat = s.t_total_s.values * 1000
            ttft_ok = s[s.ttft_measured]
            en = s.energy_j.dropna()
            rows.append(
                {
                    "source": ds,
                    "tier": t,
                    "n": len(s),
                    "n_scored": len(sc),
                    "accuracy": pct(sc.correct.astype(float).mean()) if len(sc) else "unscored",
                    "acc_clean_only": pct(clean.correct.astype(float).mean()) if len(clean) else "-",
                    "usd_per_query": f"{s.cost_usd.mean():.6f}",
                    "ttft_ms": f"{ttft_ok.t_ttft_s.mean() * 1000:.0f}" if len(ttft_ok) else "not measured",
                    "tpot_ms": (f"{ttft_ok[ttft_ok.output_tokens > 1].tpot_s.mean() * 1000:.1f}"
                                if (ttft_ok.output_tokens > 1).any() else "not measured"),
                    "p50_ms": f"{np.percentile(lat, 50):.0f}",
                    "p95_ms": f"{np.percentile(lat, 95):.0f}",
                    "p99_ms": f"{np.percentile(lat, 99):.0f}",
                    "energy_J_per_query": (f"{en.mean():.2f} (est.)" if len(en) else "none"),
                    "mean_out_tokens": f"{s.output_tokens.mean():.0f}",
                    "truncated": pct((s.finish_reason == "length").mean()),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- baselines
def run_baselines(eng: ReplayEngine):
    small = eng.outcomes[eng.outcomes.tier == "small"]
    q = small.mean_logprob.dropna().quantile([0.25, 0.5, 0.75]).values
    p_small = crossfit_feature_router(eng)
    policies = [AlwaysTierPolicy(t) for t in eng.tiers]
    policies += [
        RandomMixPolicy(seed=42),
        OraclePolicy(),
        *[LogprobCascadePolicy(t, "mean_logprob") for t in sorted({round(float(x), 3) for x in q})],
        ComplexityRouterPolicy(),
        FeatureRouterPolicy(p_small, threshold=0.5),
    ]
    res = [eng.evaluate(p) for p in policies]

    # sweeps for the frontier
    sweep = []
    for sig in ("mean_logprob", "min_logprob", "answer_token_logprob"):
        vals = small[sig].dropna() if sig != "answer_token_logprob" else small[sig].fillna(small.mean_logprob).dropna()
        for qq in np.linspace(0, 1, 21):
            tau = float(vals.quantile(qq)) if qq > 0 else -np.inf
            if qq == 1.0:
                tau = np.inf
            r = eng.evaluate(LogprobCascadePolicy(tau, sig))
            sweep.append({"signal": sig, "quantile": qq, "tau": tau, **r.as_row()})
    fsweep = []
    for th in np.linspace(0.0, 1.0, 21):
        r = eng.evaluate(FeatureRouterPolicy(p_small, threshold=float(th)))
        fsweep.append({"threshold": th, **r.as_row()})
    return res, pd.DataFrame(sweep), pd.DataFrame(fsweep)


def plot_frontier(res, sweep: pd.DataFrame, fsweep: pd.DataFrame, x: str, xlabel: str, path: Path, logx=False):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = {"mean_logprob": "#2a6fdb", "min_logprob": "#8a5cf6", "answer_token_logprob": "#14a37f"}
    for sig, g in sweep.groupby("signal"):
        g = g.sort_values(x)
        ax.plot(g[x], 100 * g.accuracy, "-", lw=1.5, color=colors[sig], alpha=0.85, label=f"cascade sweep: {sig}")
    fs = fsweep.sort_values(x)
    ax.plot(fs[x], 100 * fs.accuracy, "--", lw=1.3, color="#d9822b", label="feature-router sweep")
    for r in res:
        v = getattr(r, x)
        m = "*" if r.policy_name == "oracle" else ("s" if r.policy_name.startswith("always") else "o")
        ax.scatter([v], [100 * r.accuracy], marker=m, s=70 if m != "*" else 160, zorder=5, color="#222")
        ax.annotate(r.policy_name.replace(" (LiteLLM-style, re-impl.)", ""), (v, 100 * r.accuracy),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    if logx:
        ax.set_xscale("symlog")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("accuracy on scorable prompts (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"Replayed baselines ({res[0].n_prompts} prompts, {res[0].n_scored} scorable)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- verifier
def verification_report(eng: ReplayEngine) -> str:
    s = eng.outcomes[(eng.outcomes.tier == "small") & eng.outcomes.correct.notna()]
    v = s[s.verifier_mean_logprob.notna()]
    lines = [
        "# Verification traces: 7B prefill verifier scoring the 1.5B answer",
        "",
        "For every traced prompt the medium tier (Qwen2.5-7B, 4-bit) scored the small tier's answer "
        "in one teacher-forced prefill pass (no decoding). AUROC = probability that a correct small "
        "answer gets a higher score than a wrong one (0.5 = no signal).",
        "",
        f"Scorable prompts with a verification trace: {len(v)}",
        "",
    ]
    rows = []
    for ds in sorted(v.dataset.unique()) + ["ALL"]:
        g = v if ds == "ALL" else v[v.dataset == ds]
        y = g.correct.astype(bool).values
        med = eng.outcomes[(eng.outcomes.tier == "medium") & eng.outcomes.prompt_id.isin(g.prompt_id)]
        rows.append(
            {
                "source": ds,
                "n": len(g),
                "small_acc": pct(y.mean()) if len(y) else "-",
                "AUROC verifier mean_lp": f"{auroc(g.verifier_mean_logprob, y):.3f}",
                "AUROC small self mean_lp": f"{auroc(g.mean_logprob, y):.3f}",
                "verify time ms (mean)": f"{1000 * g.verifier_t_s.mean():.0f}",
                "7B generate time ms (mean)": f"{1000 * med.t_total_s.mean():.0f}" if len(med) else "-",
                "verify J (est.)": f"{g.verifier_energy_j.mean():.2f}",
            }
        )
    lines.append(md_table(pd.DataFrame(rows)))
    lines += [
        "",
        "Reading: the verifier is useful for P5 (Phase 3) only where its AUROC is clearly above 0.5 "
        "AND one verification pass is much cheaper than generating with the bigger model. For "
        "one-token multiple-choice answers, a prefill pass costs about as much as 7B generation, so "
        "the saving can only come from long-answer sources (math, code).",
    ]
    return "\n".join(lines)


def sample_outputs(eng: ReplayEngine, prompts: Dict[str, Dict], store: TraceStore, per_source: int = 1) -> str:
    traces = {(t.prompt_id, t.tier): t for t in store.get_all_traces()}
    lines = ["# Sample traced outputs (first clean prompt(s) per source)", ""]
    oc = eng.outcomes
    for ds in sorted(oc.dataset.unique()):
        ids = sorted(oc[(oc.dataset == ds) & (~oc.is_perturbed)].prompt_id.unique())[:per_source]
        for pid in ids:
            p = prompts[pid]
            lines += [f"## {ds} · `{pid}`", "", "**Prompt (truncated):**", "", "```text", p["prompt"][:700], "```", ""]
            if p.get("reference_answer") and p.get("scorer") in ("multiple_choice", "math"):
                lines += [f"**Reference answer:** `{p['reference_answer']}`", ""]
            for t in eng.tiers:
                tr = traces.get((pid, t))
                rec = eng.by_prompt[pid][t]
                verdict = {True: "correct", False: "wrong", None: "not scorable"}[rec["correct"]]
                lines += [
                    f"**{t}** (`{tr.model_id}`) — {verdict}; {tr.output_tokens} tokens, "
                    f"{tr.t_total_s * 1000:.0f} ms, mean log-prob {tr.mean_logprob}",
                    "",
                    "```text",
                    tr.output_text[:900],
                    "```",
                    "",
                ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", default=["data/test_group.jsonl"])
    ap.add_argument("--db", default=None)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    prompts: Dict[str, Dict] = {}
    for f in args.prompts:
        for p in load_jsonl(REPO / f):
            prompts.setdefault(p["prompt_id"], p)
    store = TraceStore(args.db) if args.db else TraceStore()
    outcomes = build_outcomes(prompts.values(), store)
    if outcomes.empty:
        print("No traces found. Run scripts/collect_traces.py first.")
        return 1
    eng = ReplayEngine(outcomes, prompts.values())
    print(f"Tiers with traces: {eng.tiers}; prompts traced on all of them: {len(eng.prompt_ids)}")

    outcomes.to_csv(OUT / "outcomes.csv", index=False)
    e1 = e1_table(eng)
    e1.to_csv(OUT / "e1_table.csv", index=False)

    res, sweep, fsweep = run_baselines(eng)
    base = pd.DataFrame([r.as_row() for r in res])
    base.to_csv(OUT / "baselines.csv", index=False)
    sweep.to_csv(OUT / "cascade_sweep.csv", index=False)
    fsweep.to_csv(OUT / "feature_sweep.csv", index=False)

    show = pd.DataFrame(
        [
            {
                "policy": r.policy_name,
                "accuracy": pct(r.accuracy),
                "usd/query": f"{r.avg_cost_usd:.6f}",
                "mean ms": f"{1000 * r.mean_latency_s:.0f}",
                "p95 ms": f"{1000 * r.p95_latency_s:.0f}",
                "p99 ms": f"{1000 * r.p99_latency_s:.0f}",
                "local J/query (est.)": f"{r.avg_energy_j:.2f}",
                "tier mix " + "/".join(t[0].upper() for t in eng.tiers): "/".join(
                    f"{100 * r.tier_distribution[t]:.0f}" for t in eng.tiers
                ),
                "escalated": pct(r.escalation_rate),
                "wasted time": pct(r.wasted_latency_share),
            }
            for r in res
        ]
    )
    plot_frontier(res, sweep, fsweep, "mean_latency_s", "mean latency per query (s)", OUT / "frontier_latency.png")
    plot_frontier(res, sweep, fsweep, "avg_energy_j", "local energy per query (J, estimated @12.5 W; hosted calls count 0)", OUT / "frontier_energy.png")
    if "large" in eng.tiers:
        plot_frontier(res, sweep, fsweep, "avg_cost_usd", "hosted $ per query", OUT / "frontier_cost.png")

    ver = verification_report(eng)
    (OUT / "verification.md").write_text(ver + "\n")
    (OUT / "sample_outputs.md").write_text(sample_outputs(eng, prompts, store) + "\n")

    hdr = [
        f"Hardware: {get_hardware_info()}",
        f"Tiers replayed: {', '.join(f'{t}={eng.outcomes[eng.outcomes.tier == t].model_id.iloc[0]}' for t in eng.tiers)}",
        f"Prompts traced on every tier: {len(eng.prompt_ids)} "
        f"({eng.outcomes[eng.outcomes.tier == eng.tiers[0]].is_perturbed.sum()} of them noisy twins); "
        f"scorable: {res[0].n_scored}",
        "Energy is ESTIMATED (constant 12.5 W x wall time), not measured, and covers this laptop only: "
        "hosted calls add 0 local J (provider energy unknown).",
        "Hosted (large) tier: TTFT/TPOT not measured (non-streaming API); only end-to-end latency.",
    ]
    if "large" not in eng.tiers:
        hdr.append("Hosted large tier NOT collected in this run (no API key): 'top tier' = medium (7B), and all $ are 0.")
    e1_md = md_table(e1)
    base_md = md_table(show)
    (OUT / "e1_table.md").write_text("# E1: per-tier, per-source characterization\n\n" + "\n".join(f"- {h}" for h in hdr) + "\n\n" + e1_md + "\n")
    (OUT / "baselines.md").write_text("# Phase 2 baselines (replayed)\n\n" + "\n".join(f"- {h}" for h in hdr) + "\n\n" + base_md + "\n")

    summary = "\n".join(
        ["CAMIR Phase 2 — replay over cached traces", ""]
        + hdr
        + ["", "E1 TABLE", e1_md, "", "BASELINES", base_md, "", ver]
    )
    CheckpointManager(phase=2).save_output("phase2_summary", summary)
    print(summary)
    print(f"\nWrote results to {OUT.relative_to(REPO)}/ and checkpoints/phase_2/outputs/phase2_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
