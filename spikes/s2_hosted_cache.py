"""Spike S2: hosted large tier + idempotent cache + spending cap.

Pass 1 sends N prompts to the hosted API (stopping if the spend cap would be exceeded) and caches
each row under (prompt_id, tier, config_hash). Pass 2 repeats the same prompts: every row must come
from the cache, with $0 extra spend. Also records whether the provider returned log-probs.

    python spikes/s2_hosted_cache.py            # live (needs FIREWORKS_API_KEY + HOSTED_MODEL_ID in .env)
    python spikes/s2_hosted_cache.py --mock     # mechanics only, no key; clearly labelled MOCK
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from camir.traces.collector import TraceCollector  # noqa: E402
from camir.traces.store import TraceStore  # noqa: E402
from camir.utils.checkpoint import CheckpointManager, TeeCapture  # noqa: E402
from camir.utils.env import load_env  # noqa: E402

console = Console(force_terminal=True, width=120)

PROMPTS = [
    {"prompt_id": "s2_p01", "dataset": "arc_easy", "scorer": "multiple_choice",
     "prompt": "Question: Which gas do plants absorb from the air?\nChoices:\n(A) Oxygen\n(B) Carbon dioxide\n(C) Nitrogen\n(D) Helium\nAnswer:"},
    {"prompt_id": "s2_p02", "dataset": "gsm8k", "scorer": "math",
     "prompt": "Question: A box has 12 pens. Sam buys 3 boxes and gives away 5 pens. How many pens does he have?\nAnswer:"},
    {"prompt_id": "s2_p03", "dataset": "mmlu", "scorer": "multiple_choice",
     "prompt": "Question: What is the derivative of x^2?\nChoices:\n(A) x\n(B) 2x\n(C) x^2\n(D) 2\nAnswer:"},
    {"prompt_id": "s2_p04", "dataset": "arc_easy", "scorer": "multiple_choice",
     "prompt": "Question: What is the boiling point of water at sea level?\nChoices:\n(A) 50 C\n(B) 90 C\n(C) 100 C\n(D) 150 C\nAnswer:"},
    {"prompt_id": "s2_p05", "dataset": "humaneval", "scorer": "code",
     "prompt": "def add(a: int, b: int) -> int:\n    \"\"\"Return the sum of a and b.\"\"\"\n"},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--cap", type=float, default=0.05, help="spend cap in USD for pass 1")
    args = ap.parse_args()
    load_env()
    ckpt = CheckpointManager(phase=1)
    tag = "spike2_mock" if args.mock else "spike2"
    with TeeCapture(ckpt.get_console_log_path(tag)):
        console.rule(f"[bold cyan]Spike S2: hosted tier, idempotent cache, spend cap{' (MOCK)' if args.mock else ''}")
        if args.mock:
            from camir.tiers.mock import MockTier

            tier = MockTier("large")
        else:
            from camir.tiers.hosted_api import HostedAPITier

            tier = HostedAPITier(tier_name="large")
            if not tier.has_api_key:
                console.print("[red]No hosted API key in .env. Fill FIREWORKS_API_KEY and HOSTED_MODEL_ID, "
                              "or run with --mock to check the cache mechanics only.[/red]")
                return 1
        console.print(f"Model: {tier.model_id} | mode: {'MOCK' if args.mock else 'LIVE'} | cap ${args.cap}")

        db = REPO / "traces" / f"{tag}_traces.sqlite"
        store = TraceStore(db)
        coll = TraceCollector(store, hosted_tier=tier)

        results = {}
        for pas in (1, 2):
            table = Table(title=f"Pass {pas}")
            for c in ("prompt", "source", "latency ms", "tokens in/out", "cost $", "log-probs?", "output"):
                table.add_column(c)
            spend, new_before = 0.0, coll.new_rows
            for item in PROMPTS:
                if pas == 1 and spend >= args.cap:
                    console.print("[yellow]Spend cap reached; stopping pass 1.[/yellow]")
                    break
                t0 = time.perf_counter()
                new_before_row = coll.new_rows
                row = coll.collect_one(item, "large")
                wall_ms = (time.perf_counter() - t0) * 1000
                fresh = coll.new_rows > new_before_row
                spend += row.cost_usd if fresh else 0.0
                table.add_row(item["prompt_id"], "API call" if fresh else "cache HIT", f"{wall_ms:.1f}",
                              f"{row.prompt_tokens}/{row.output_tokens}",
                              f"{row.cost_usd if fresh else 0.0:.6f}",
                              "yes" if row.mean_logprob is not None else "no", repr(row.output_text[:30]))
            console.print(table)
            results[pas] = (spend, coll.new_rows - new_before)
            console.print(f"Pass {pas}: spend ${spend:.6f}, new rows {coll.new_rows - new_before}")

        passed = results[2] == (0.0, 0)
        rows = store.get_all_traces()
        summary = "\n".join([
            f"Mode: {'MOCK (mechanics only; no real price/latency)' if args.mock else 'LIVE hosted API'}",
            f"Model: {tier.model_id}",
            f"Pass 1 spend: ${results[1][0]:.6f} (cap ${args.cap}); new rows: {results[1][1]}",
            f"Pass 2 spend: ${results[2][0]:.6f}; new rows: {results[2][1]} (must be 0)",
            f"Log-probs returned by provider: {any(r.mean_logprob is not None for r in rows)}",
            f"Empty outputs: {sum(1 for r in rows if not r.output_text.strip())}/{len(rows)}",
            f"Result: {'PASSED' if passed else 'FAILED'}",
        ])
        ckpt.save_output(f"{tag}_summary", summary, metadata={"mock": args.mock})
        console.print("\n" + summary)
        return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
