"""Spike S4: MoE router-logit access and multi-step tool use feasibility (Phase 2).

Two checks, both measured, nothing simulated:

1. MoE (for C2): does the installed mlx-lm ship OLMoE / Qwen-MoE model code, and does that code
   expose a router ("gate") layer whose logits a forward hook could read? This inspects the
   installed source; it does not download an MoE model (do that before Phase 4 if this passes).

2. Agent loop (for C4): a real 2-step tool-use loop on the local small model
   (model -> CALC(expr) -> python evaluates -> model writes final answer), timed per step,
   on a few arithmetic word problems.

    python spikes/s4_moe_agent_feasibility.py [--no-agent]
"""

import argparse
import ast
import importlib
import inspect
import operator
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from camir.utils.checkpoint import CheckpointManager, TeeCapture  # noqa: E402

console = Console(force_terminal=True, width=120)

MOE_MODULES = ["olmoe", "qwen2_moe", "qwen3_moe"]

TASKS = [
    ("A shop sells pens at 3 dollars each. Ana buys 14 pens and pays with a 50 dollar bill. How much change does she get?", 8),
    ("A train travels 85 km per hour for 6 hours. How many km does it travel?", 510),
    ("There are 7 boxes with 24 apples each. 19 apples are rotten. How many good apples are there?", 149),
]
TOOL_SYS = (
    "You can use a calculator. To use it, reply with exactly one line: CALC(<arithmetic expression>) "
    "and nothing else. Use only numbers and + - * / ( )."
)

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg}


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr, mode="eval").body)


def check_moe():
    rows = []
    for name in MOE_MODULES:
        try:
            mod = importlib.import_module(f"mlx_lm.models.{name}")
        except ImportError:
            rows.append((name, False, False, "module not in installed mlx-lm"))
            continue
        src = inspect.getsource(mod)
        gate = bool(re.search(r"self\.(gate|router)\s*=\s*nn\.Linear", src))
        rows.append((name, True, gate, "router is an nn.Linear: logits readable by wrapping it" if gate else "no gate Linear found"))
    return rows


def run_agent():
    from camir.tiers.mlx_local import LocalMLXTier

    tier = LocalMLXTier()
    out = []
    for q, truth in TASKS:
        t0 = time.perf_counter()
        r1 = tier.generate(q, max_tokens=40, system_prompt=TOOL_SYS)
        t1 = time.perf_counter()
        m = re.search(r"CALC\(([^)]*(?:\([^)]*\)[^)]*)*)\)", r1.text)
        tool_ok, val = False, None
        if m:
            try:
                val = safe_eval(m.group(1))
                tool_ok = True
            except Exception:
                pass
        t2 = time.perf_counter()
        r2 = tier.generate(
            f"{q}\nCalculator result: {val}\nGive the final answer as a single number.", max_tokens=16
        )
        t3 = time.perf_counter()
        nums = re.findall(r"-?\d+(?:\.\d+)?", r2.text)
        correct = bool(nums) and abs(float(nums[0]) - truth) < 1e-6
        out.append({"q": q[:50], "call": r1.text[:40], "tool_ok": tool_ok, "final": r2.text[:20], "correct": correct,
                    "step1_ms": (t1 - t0) * 1000, "tool_ms": (t2 - t1) * 1000, "step2_ms": (t3 - t2) * 1000})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-agent", action="store_true", help="skip the model-based agent check")
    args = ap.parse_args()
    ckpt = CheckpointManager(phase=2)
    with TeeCapture(ckpt.get_console_log_path("spike4")):
        console.rule("[bold cyan]Spike S4: MoE router access + multi-step tool use")
        moe = check_moe()
        t = Table(title="1. MoE model code in installed mlx-lm")
        for c in ("module", "present", "gate Linear", "note"):
            t.add_column(c)
        for r in moe:
            t.add_row(r[0], str(r[1]), str(r[2]), r[3])
        console.print(t)

        agent = [] if args.no_agent else run_agent()
        if agent:
            t = Table(title="2. Real 2-step tool loop on Qwen2.5-1.5B (MLX)")
            for c in ("task", "model's tool call", "tool parsed", "final", "correct", "step1 ms", "tool ms", "step2 ms"):
                t.add_column(c)
            for a in agent:
                t.add_row(a["q"], repr(a["call"]), str(a["tool_ok"]), repr(a["final"]), str(a["correct"]),
                          f"{a['step1_ms']:.0f}", f"{a['tool_ms']:.2f}", f"{a['step2_ms']:.0f}")
            console.print(t)

        moe_ok = any(r[2] for r in moe)
        lines = ["1. MoE (C2):"] + [f"   {r[0]}: present={r[1]} gate_linear={r[2]} ({r[3]})" for r in moe]
        lines.append(f"   Verdict: {'FEASIBLE with a gate wrapper (model download still to do)' if moe_ok else 'NOT shown feasible'}")
        if agent:
            n_ok = sum(a["tool_ok"] for a in agent)
            n_c = sum(a["correct"] for a in agent)
            mean_ms = sum(a["step1_ms"] + a["tool_ms"] + a["step2_ms"] for a in agent) / len(agent)
            lines += ["2. Agent loop (C4):",
                      f"   Tool call parsed: {n_ok}/{len(agent)}; final answer correct: {n_c}/{len(agent)}",
                      f"   Mean end-to-end time per task: {mean_ms:.0f} ms (2 model calls + 1 tool call)"]
        else:
            lines.append("2. Agent loop: skipped (--no-agent)")
        lines.append("Both C2 and C4 remain 'higher risk' items scheduled for Phase 4 (Coding Plan v3, section 1).")
        summary = "\n".join(lines)
        ckpt.save_output("spike4_summary", summary)
        console.print("\n" + summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
