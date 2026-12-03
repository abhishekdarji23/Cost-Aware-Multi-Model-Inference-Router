"""Spike S6: verifier access (Phase 2).

Question 1: can the hosted model return log-probs for text WE supply (the small model's answer)?
    Tested with the completions endpoint, echo=True: if the provider returns log-probs for the
    echoed prompt tokens, a supplied answer can be scored. (A chat call only returns log-probs for
    newly generated tokens, so it cannot answer this question.)
Question 2: can the local 7B score a 1.5B-style answer in one prefill pass, and does the score
    separate right from wrong answers? Measured on hand-made right/wrong pairs here; the full
    answer (AUROC on real small-tier answers) is in results/phase_2/verification.md.

    python spikes/s6_verifier_access.py [--skip-hosted]
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from camir.utils.checkpoint import CheckpointManager, TeeCapture  # noqa: E402
from camir.utils.env import load_env  # noqa: E402

console = Console(force_terminal=True, width=120)

CASES = [
    ("Question: What is the main source of energy for Earth?\nChoices:\n(A) The Moon\n(B) The Sun\n(C) Wind\n(D) Geothermal heat\nAnswer:",
     "B", "A"),
    ("Question: Janet has 16 apples. She gives 4 to Bob and eats 2. How many are left?\nAnswer:",
     "16 - 4 = 12, then 12 - 2 = 10.\n#### 10", "16 - 4 = 12, then 12 + 2 = 14.\n#### 14"),
    ("Question: Which planet is closest to the Sun?\nChoices:\n(A) Venus\n(B) Earth\n(C) Mercury\n(D) Mars\nAnswer:",
     "C", "D"),
    ("Question: A pack has 6 eggs. How many eggs are in 7 packs?\nAnswer:",
     "6 * 7 = 42\n#### 42", "6 + 7 = 13\n#### 13"),
]


def hosted_echo_test():
    from camir.tiers.hosted_api import HostedAPITier

    tier = HostedAPITier(tier_name="large")
    if not tier.has_api_key:
        return {"tested": False, "detail": "no API key in .env"}
    text = CASES[0][0] + " " + CASES[0][1]
    try:
        t0 = time.perf_counter()
        r = tier.client.completions.create(model=tier.model_id, prompt=text, max_tokens=1, echo=True,
                                           logprobs=1, temperature=0.0)
        ms = (time.perf_counter() - t0) * 1000
        lp = getattr(r.choices[0], "logprobs", None)
        toks = getattr(lp, "token_logprobs", None) or []
        scored = sum(1 for x in toks if x is not None)
        ok = scored > 1  # more than the single generated token -> echoed prompt is scored
        return {"tested": True, "supported": ok, "latency_ms": ms,
                "detail": f"echo returned {scored} scored tokens" if ok else "no log-probs for supplied text"}
    except Exception as e:
        return {"tested": True, "supported": False, "detail": f"{type(e).__name__}: {str(e)[:120]}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-hosted", action="store_true")
    args = ap.parse_args()
    load_env()
    ckpt = CheckpointManager(phase=2)
    with TeeCapture(ckpt.get_console_log_path("spike6")):
        console.rule("[bold cyan]Spike S6: verifier access")
        hosted = {"tested": False, "detail": "skipped (--skip-hosted)"} if args.skip_hosted else hosted_echo_test()
        console.print(f"1. Hosted verifier (echo log-probs): {hosted}")

        from camir.tiers.mlx_local import MediumMLXTier

        med = MediumMLXTier()
        t = Table(title="2. Local 7B prefill verifier: mean log-prob of supplied answer")
        for c in ("case", "right answer", "wrong answer", "margin (nats)", "prefill ms (right)", "J est."):
            t.add_column(c)
        margins, times = [], []
        for i, (q, good, bad) in enumerate(CASES, 1):
            g, gs, ge, _ = med.score_prefill(q, good)
            b, _, _, _ = med.score_prefill(q, bad)
            gm, bm = sum(g) / len(g), sum(b) / len(b)
            margins.append(gm - bm)
            times.append(gs)
            t.add_row(str(i), f"{gm:.3f}", f"{bm:.3f}", f"{gm - bm:+.3f}", f"{gs * 1000:.0f}", f"{ge:.2f}")
        console.print(t)
        wins = sum(m > 0 for m in margins)
        summary = "\n".join([
            "1. Hosted verifier: " + (f"supported={hosted.get('supported')} ({hosted['detail']})"
                                      if hosted["tested"] else f"not tested ({hosted['detail']})"),
            f"2. Local 7B prefill verifier: right answer scored higher in {wins}/{len(CASES)} hand cases; "
            f"mean margin {sum(margins) / len(margins):+.3f} nats; mean prefill time {1000 * sum(times) / len(times):.0f} ms.",
            "   Full evidence on real small-tier answers: results/phase_2/verification.md (AUROC per source).",
        ])
        ckpt.save_output("spike6_summary", summary)
        console.print("\n" + summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
