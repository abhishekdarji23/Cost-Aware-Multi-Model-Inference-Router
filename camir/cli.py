"""CAMIR command line (Phase 1-2 package skeleton).

Implemented now:
  camir smoke   [--mock]        20-prompt smoke pipeline (Phase 1 exit gate)
  camir collect [args...]       resumable trace collection (Phase 2)
  camir replay                  E1 table + baseline frontier from cached traces (Phase 2)

Reserved (Coding Plan v3, section 8). They exit with a clear message, never with fake output:
  camir calibrate               Phase 3 (conformal threshold fitting)
  camir shadow                  Phase 4 (shadow mode next to real traffic)
  camir serve                   Phase 4 (OpenAI-compatible proxy)
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parent.parent
PLANNED = {
    "calibrate": "Phase 3 (conformal calibration, C3)",
    "shadow": "Phase 4 (shadow mode, packaging)",
    "serve": "Phase 4 (OpenAI-compatible proxy, packaging)",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="camir", description="CAMIR: Cost-Aware Multi-Model Inference Router")
    p.add_argument("--version", action="version", version="camir 0.1.0")
    sub = p.add_subparsers(dest="command")
    s = sub.add_parser("smoke", help="run the 20-prompt smoke pipeline")
    s.add_argument("--mock", action="store_true", help="mock tiers: no model weights, no API key")
    s.add_argument("--skip-medium", action="store_true")
    s.add_argument("--skip-large", action="store_true")
    sub.add_parser("collect", help="resumable trace collection (args passed to scripts/collect_traces.py)")
    sub.add_parser("replay", help="Phase 2 replay: E1 table and baseline frontier")
    for name, when in PLANNED.items():
        sub.add_parser(name, help=f"not implemented yet: {when}")
    return p


def _run(script: str, extra: List[str]) -> int:
    return subprocess.run([sys.executable, str(REPO / script), *extra], cwd=REPO).returncode


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command in PLANNED:
        print(f"camir {args.command}: not implemented yet — planned for {PLANNED[args.command]}.")
        return 2
    if args.command == "smoke":
        flags = [f for f, on in (("--mock", args.mock), ("--skip-medium", args.skip_medium),
                                 ("--skip-large", args.skip_large)) if on]
        return _run("scripts/run_smoke.py", flags + extra)
    if args.command == "collect":
        return _run("scripts/collect_traces.py", extra)
    if args.command == "replay":
        return _run("scripts/run_phase2.py", extra)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
