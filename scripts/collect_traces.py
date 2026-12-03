"""Resumable trace collection (Phase 2).

Selects a deterministic, source-stratified sample from a split file, then for every prompt:
  - small tier (Qwen2.5-1.5B, MLX) generates;
  - medium tier (Qwen2.5-7B, MLX) generates;
  - large tier (hosted API) generates, only if an API key is configured and --skip-large is not set;
  - the medium tier scores the small tier's answer in one prefill pass (verification trace).

Everything is cached in traces/camir_traces.sqlite under (prompt_id, tier, config_hash), so the
script can be stopped and re-run at any time; finished rows are skipped.

    python scripts/collect_traces.py --input data/test_group.jsonl --per-dataset 12 --with-twins
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

from rich.console import Console

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from camir.tiers.mlx_local import LocalMLXTier, MediumMLXTier  # noqa: E402
from camir.traces.collector import TraceCollector  # noqa: E402
from camir.traces.store import TraceStore  # noqa: E402
from camir.utils.env import load_env  # noqa: E402
from camir.utils.hardware import get_hardware_info, get_thermal_state  # noqa: E402

console = Console(force_terminal=True, width=120)


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


HEAVY_SCORERS = {"math", "math_latex", "code", "pairwise_judge"}  # long generations


def select_prompts(items: List[Dict], per_dataset: int, with_twins: bool, heavy_per_dataset: int = -1) -> List[Dict]:
    """First `per_dataset` clean prompts of each source (sorted by id), plus their noisy twins.

    Sources whose scorer needs long generations use `heavy_per_dataset` instead (if >= 0).
    """
    if per_dataset <= 0:
        return items
    clean_by_ds: Dict[str, List[Dict]] = {}
    for it in items:
        if not it.get("is_perturbed"):
            clean_by_ds.setdefault(it["dataset"], []).append(it)
    chosen: List[Dict] = []
    chosen_ids = set()
    for ds in sorted(clean_by_ds):
        rows = sorted(clean_by_ds[ds], key=lambda r: r["prompt_id"])
        if with_twins:
            # prefer base prompts that have twins, so clean-vs-noisy pairs exist
            twin_bases = {it.get("clean_prompt_id") for it in items if it.get("is_perturbed")}
            rows = sorted(rows, key=lambda r: (r["prompt_id"] not in twin_bases, r["prompt_id"]))
        n = per_dataset
        if heavy_per_dataset >= 0 and rows and rows[0].get("scorer") in HEAVY_SCORERS:
            n = heavy_per_dataset
        for r in rows[:n]:
            chosen.append(r)
            chosen_ids.add(r["prompt_id"])
    if with_twins:
        chosen += [it for it in items if it.get("is_perturbed") and it.get("clean_prompt_id") in chosen_ids]
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/test_group.jsonl")
    ap.add_argument("--per-dataset", type=int, default=12, help="clean prompts per source (0 = all)")
    ap.add_argument("--heavy-per-dataset", type=int, default=-1,
                    help="clean prompts per source for math/code/chat sources (default: same as --per-dataset)")
    ap.add_argument("--with-twins", action="store_true", help="also trace the noisy twins of chosen prompts")
    ap.add_argument("--skip-medium", action="store_true")
    ap.add_argument("--skip-large", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="skip medium-tier verification of small answers")
    ap.add_argument("--db", default=None, help="SQLite path (default traces/camir_traces.sqlite)")
    args = ap.parse_args()

    load_env()
    console.rule("[bold cyan]CAMIR Phase 2: Resumable Multi-Tier Trace Collector")
    console.print(f"Hardware: {get_hardware_info()} | thermal: {get_thermal_state()}")

    items = load_jsonl(REPO / args.input if not os.path.isabs(args.input) else Path(args.input))
    prompts = select_prompts(items, args.per_dataset, args.with_twins, args.heavy_per_dataset)
    by_ds: Dict[str, int] = {}
    for p in prompts:
        by_ds[p["dataset"]] = by_ds.get(p["dataset"], 0) + 1
    console.print(f"Selected {len(prompts)} prompts from {args.input}: {by_ds}")

    small = LocalMLXTier()
    medium = None if args.skip_medium else MediumMLXTier()
    hosted = None
    if not args.skip_large:
        from camir.tiers.hosted_api import HostedAPITier

        h = HostedAPITier(tier_name="large")
        if h.has_api_key:
            hosted = h
        else:
            console.print("[yellow]Large tier: no hosted API key in .env -> large tier NOT collected.[/yellow]")
    console.print(f"Tiers: small={small.model_id} | medium={medium.model_id if medium else 'skipped'} | "
                  f"large={hosted.model_id if hosted else 'skipped'}")

    store = TraceStore(args.db) if args.db else TraceStore()
    collector = TraceCollector(
        store, small_tier=small, medium_tier=medium, hosted_tier=hosted,
        verifier_tier=None if args.no_verify else medium,
    )

    t0 = time.perf_counter()
    for i, item in enumerate(prompts, 1):
        rows = collector.collect_prompt_traces(item, verify_small=not args.no_verify)
        summary = " | ".join(f"{r.tier}:{r.output_tokens}tok/{r.t_total_s:.1f}s" for r in rows)
        print(f"[{i:>4}/{len(prompts)}] {item['prompt_id'][:44]:<44} {summary}", flush=True)

    console.print(
        f"\n[bold green]Done[/bold green] in {time.perf_counter() - t0:.0f}s. New rows: {collector.new_rows}, "
        f"cache hits (skipped): {collector.cache_hits}, total traces in DB: {store.count_traces()}, "
        f"verifications: {len(store.get_all_verifications())}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
