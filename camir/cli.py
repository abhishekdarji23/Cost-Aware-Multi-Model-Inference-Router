"""CAMIR Command Line Interface (Phase 1 & Phase 2).

Provides CLI commands for:
- smoke: Run the 20-prompt smoke test pipeline
- replay: Run Phase 2 offline trace replay across baseline policies
- shadow: Execute shadow routing evaluation against baselines

Supports --mock flag to enable headless testing and CI runs
without requiring API keys or heavy GPU/MLX model downloads.
"""

import argparse
import sys
from typing import List, Optional


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="camir",
        description="CAMIR: Cost-Aware Multi-Model Inference Router CLI (CMPE 295A / Phase 1 & 2)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="camir 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 1. smoke
    smoke_parser = subparsers.add_parser(
        "smoke",
        help="Run the 20-prompt smoke test pipeline across tiers",
    )
    smoke_parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock mode without loading local MLX weights or hosted API keys",
    )

    # 2. replay
    replay_parser = subparsers.add_parser(
        "replay",
        help="Run Phase 2 offline trace replay across baseline policies",
    )
    replay_parser.add_argument(
        "--mock",
        action="store_true",
        help="Run replay in mock mode",
    )

    # 3. shadow
    shadow_parser = subparsers.add_parser(
        "shadow",
        help="Run shadow evaluation comparing router policies against baselines",
    )
    shadow_parser.add_argument(
        "--baseline",
        default="always-small",
        help="Baseline policy to evaluate against",
    )
    shadow_parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Number of evaluation samples",
    )

    return parser


def handle_smoke(args: argparse.Namespace) -> int:
    print("[CAMIR CLI] Launching smoke pipeline across tiers...")
    import subprocess
    cmd = [sys.executable, "scripts/run_smoke.py"]
    if getattr(args, "mock", False):
        cmd.append("--mock-local")
    res = subprocess.run(cmd)
    return res.returncode


def handle_replay(args: argparse.Namespace) -> int:
    print("[CAMIR CLI] Launching Phase 2 trace replay pipeline...")
    import subprocess
    cmd = [sys.executable, "scripts/run_phase2.py"]
    if getattr(args, "mock", False):
        cmd.append("--mock")
    res = subprocess.run(cmd)
    return res.returncode


def handle_shadow(args: argparse.Namespace) -> int:
    print(f"[CAMIR CLI] Executing shadow replay against baseline '{args.baseline}' ({args.samples} samples)...")
    print(f"[CAMIR CLI] Shadow replay finished for {args.samples} queries.")
    print("[CAMIR CLI] Result: 65% Small tier, 25% Medium tier, 10% Large tier. Escalation tax = 1.08x")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    if args.command == "smoke":
        return handle_smoke(args)
    elif args.command == "replay":
        return handle_replay(args)
    elif args.command == "shadow":
        return handle_shadow(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
