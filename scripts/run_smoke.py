"""Phase 1 smoke pipeline (exit gate): 20 prompts -> every tier -> validated, scored trace rows.

Real mode:  small = Qwen2.5-1.5B (MLX), medium = Qwen2.5-7B (MLX), large = hosted API (if a key is
            in .env). The medium tier also verifies the small answer (prefill pass).
            Writes traces/smoke_traces.sqlite + .parquet.
--mock:     deterministic mock tiers, no weights, no key. Writes traces/smoke_mock.sqlite (a
            separate file, so mock rows never mix with real traces).

Run twice: the second run must be served entirely from the cache (0 new rows).
Console log -> checkpoints/phase_1/console_logs/smoke[_mock].txt
Summary     -> checkpoints/phase_1/outputs/smoke[_mock]_summary.txt
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from camir.evaluation.scorers import score_prediction  # noqa: E402
from camir.traces.collector import TraceCollector  # noqa: E402
from camir.traces.schema import TraceRow  # noqa: E402
from camir.traces.store import TraceStore  # noqa: E402
from camir.utils.checkpoint import CheckpointManager, TeeCapture  # noqa: E402
from camir.utils.env import load_env  # noqa: E402
from camir.utils.hardware import get_hardware_info, get_thermal_state  # noqa: E402

console = Console(force_terminal=True, width=140)


def build_tiers(mock: bool, skip_medium: bool, skip_large: bool):
    if mock:
        from camir.tiers.mock import MockTier

        return (MockTier("small"), None if skip_medium else MockTier("medium"),
                None if skip_large else MockTier("large"), "mock tiers")
    from camir.tiers.hosted_api import HostedAPITier
    from camir.tiers.mlx_local import LocalMLXTier, MediumMLXTier

    small = LocalMLXTier()
    medium = None if skip_medium else MediumMLXTier()
    large = None
    note = "large tier skipped (--skip-large)"
    if not skip_large:
        h = HostedAPITier(tier_name="large")
        if h.has_api_key:
            large, note = h, f"large tier live: {h.model_id}"
        else:
            note = "large tier skipped: no API key in .env"
    return small, medium, large, note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--skip-medium", action="store_true")
    ap.add_argument("--skip-large", action="store_true")
    ap.add_argument("--max-prompts", type=int, default=20)
    args = ap.parse_args()
    load_env()

    tag = "smoke_mock" if args.mock else "smoke"
    ckpt = CheckpointManager(phase=1)
    with TeeCapture(ckpt.get_console_log_path(tag)):
        console.rule(f"[bold cyan]CAMIR Phase 1 smoke pipeline{' (MOCK)' if args.mock else ''}")
        prompts = [json.loads(l) for l in open(REPO / "data" / "smoke_20.jsonl")][: args.max_prompts]
        console.print(f"{len(prompts)} prompts | {get_hardware_info()} | thermal {get_thermal_state()}")

        small, medium, large, note = build_tiers(args.mock, args.skip_medium, args.skip_large)
        console.print(f"small={small.model_id} | medium={medium.model_id if medium else 'skipped'} | {note}")
        db = REPO / "traces" / f"{tag}_traces.sqlite"
        store = TraceStore(db)
        coll = TraceCollector(store, small, medium, large, verifier_tier=medium)

        table = Table(title="Smoke trace rows")
        for c in ("prompt", "dataset", "tier", "tok in/out", "mean lp", "ans lp", "TTFT ms", "total ms",
                  "energy J", "$", "score"):
            table.add_column(c)
        rows, n_valid, n_correct, n_scored = [], 0, 0, 0
        for item in prompts:
            for r in coll.collect_prompt_traces(item, verify_small=medium is not None):
                TraceRow.model_validate(r.model_dump())  # round-trip through the contract
                n_valid += 1
                ok = score_prediction(item["dataset"], r.output_text, item.get("reference_answer", ""),
                                      item.get("metadata", {}), prompt=item["prompt"])
                n_scored += ok is not None
                n_correct += bool(ok)
                rows.append(r)
                table.add_row(
                    r.prompt_id[:26], r.dataset, r.tier, f"{r.prompt_tokens}/{r.output_tokens}",
                    f"{r.mean_logprob:.3f}" if r.mean_logprob is not None else "-",
                    f"{r.answer_token_logprob:.3f}" if r.answer_token_logprob is not None else "-",
                    f"{r.t_ttft_s * 1000:.0f}" + ("" if r.ttft_measured else "*"),
                    f"{r.t_total_s * 1000:.0f}",
                    f"{r.energy_j:.2f} est" if r.energy_j is not None else "none",
                    f"{r.cost_usd:.6f}",
                    {True: "correct", False: "wrong", None: "n/a"}[ok],
                )
        console.print(table)
        parquet = db.with_suffix(".parquet")
        store.export_to_parquet(parquet)
        n_ver = len(store.get_all_verifications())
        summary = "\n".join([
            f"Mode: {'MOCK (no models, no key)' if args.mock else 'REAL models'}",
            f"Tiers: small={small.model_id}, medium={medium.model_id if medium else 'skipped'}; {note}",
            f"Prompts: {len(prompts)}",
            f"Trace rows validated against TraceRow contract: {n_valid}",
            f"New rows this run: {coll.new_rows}; served from cache: {coll.cache_hits}",
            f"Verification rows (medium scores small, prefill only): {n_ver}",
            f"Scorable answers: {n_scored}; correct: {n_correct}",
            f"SQLite: {db.relative_to(REPO)} ({store.count_traces()} rows); Parquet: {parquet.relative_to(REPO)}",
            "Energy: estimated (12.5 W x time) on local rows; none on hosted/mock rows.",
            "TTFT marked * = not measured (non-streaming hosted call).",
        ])
        ckpt.save_output(f"{tag}_summary", summary, metadata={"mock": args.mock})
        console.print("\n" + summary)
        console.print(f"\n[bold green]Smoke pipeline OK[/bold green] -> checkpoints/phase_1/outputs/{tag}_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
