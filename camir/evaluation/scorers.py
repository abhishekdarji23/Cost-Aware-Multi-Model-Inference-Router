"""Ground-truth scorers for the Phase 1-2 benchmark sources.

score_prediction() returns:
    True / False  -> the answer is right / wrong;
    None          -> the prompt cannot be scored here (open-ended chat with no ground truth,
                     an IFEval instruction type without a checker, or a code test that needs a
                     library missing from this environment). None rows are excluded from
                     accuracy and counted separately, never silently counted as correct.

Scorer types:
    multiple_choice  ARC-Easy, MMLU, MMLU-Pro    letter match
    math             GSM8K                       final number match
    math_latex       MATH-500                    \\boxed{} match
    code             HumanEval, BigCodeBench     unit tests in a subprocess with a timeout
    ifeval           IFEval                      scripted instruction checkers
    pairwise_judge   WildChat                    no ground truth -> None (judged in Phase 3)
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional, Tuple

# ==============================================================================
# 1. Multiple choice
# ==============================================================================

_LETTER = r"([A-J])"


def extract_mc_prediction(text: str) -> Optional[str]:
    """Extract the chosen option letter (A-J)."""
    clean = text.strip()
    if not clean:
        return None
    # "B", "B)", "(B)", "B.", "B: ..." at the very start (a letter followed by a non-letter)
    m = re.match(r"^\(?" + _LETTER + r"\)?(?![A-Za-z])", clean)
    if m:
        return m.group(1)
    patterns = [
        r"answer\s*(?:is|:)?\s*(?:option\s*)?\(?" + _LETTER + r"\)?(?![A-Za-z])",
        r"option\s*\(?" + _LETTER + r"\)?(?![A-Za-z])",
        r"\(" + _LETTER + r"\)",
    ]
    for pat in patterns:
        m = re.search(pat, clean, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return None


def score_multiple_choice(prediction: str, reference: str) -> bool:
    pred = extract_mc_prediction(prediction)
    return pred is not None and pred == reference.strip().upper()


# ==============================================================================
# 2. GSM8K final number
# ==============================================================================

_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def extract_math_numerical_answer(text: str) -> Optional[float]:
    clean = text.strip()
    if not clean:
        return None
    if "####" in clean:
        m = re.search(_NUM, clean.split("####")[-1])
        if m:
            return _to_float(m.group(0))
    m = re.search(r"\\boxed\{([^}]*)\}", clean)
    if m:
        n = re.search(_NUM, m.group(1))
        if n:
            return _to_float(n.group(0))
    m = re.findall(r"answer\s*(?:is|:)\s*(" + _NUM + ")", clean, re.IGNORECASE)
    if m:
        return _to_float(m[-1])
    nums = re.findall(_NUM, clean)
    return _to_float(nums[-1]) if nums else None


def score_math_answer(prediction: str, reference: str) -> bool:
    p, r = extract_math_numerical_answer(prediction), extract_math_numerical_answer(reference)
    return p is not None and r is not None and abs(p - r) < 1e-4


# ==============================================================================
# 3. MATH-500 (\boxed{})
# ==============================================================================

def extract_boxed_answer(text: str) -> Optional[str]:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    start = i + len("\\boxed{")
    depth, j = 1, start
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[start : j - 1].strip() if depth == 0 else None


def _normalize_math_expr(expr: str) -> str:
    expr = re.sub(r"\\text\{([^}]*)\}", r"\1", expr)
    expr = re.sub(r"\\[,!;]|\\left|\\right|\$|\s+", "", expr)
    expr = expr.replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")
    return expr.lower()


def score_math_latex(prediction: str, reference: str) -> bool:
    p, r = extract_boxed_answer(prediction), extract_boxed_answer(reference)
    if p is None or r is None:
        return False
    if _normalize_math_expr(p) == _normalize_math_expr(r):
        return True
    pv, rv = _to_float(_normalize_math_expr(p)), _to_float(_normalize_math_expr(r))
    return pv is not None and rv is not None and abs(pv - rv) < 1e-6


# ==============================================================================
# 4. Code (HumanEval, BigCodeBench)
# ==============================================================================

def extract_code(text: str) -> str:
    """Code inside the first ```python block (or any ``` block); else the raw text."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", text, re.DOTALL)
    return m.group(1) if m else text


def run_python(program: str, timeout_s: float) -> Tuple[bool, str]:
    """Run a program in a fresh interpreter in a temp dir. Returns (exit_ok, last stderr line)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0"}
        try:
            res = subprocess.run(
                [sys.executable, path], cwd=d, capture_output=True, text=True, timeout=timeout_s, env=env
            )
        except subprocess.TimeoutExpired:
            return False, f"Timeout (> {timeout_s}s)"
    err = (res.stderr.strip().splitlines() or [""])[-1]
    return res.returncode == 0, err


def build_humaneval_program(prompt: str, completion: str, test: str, entry_point: str) -> str:
    code = extract_code(completion)
    if re.search(rf"def\s+{re.escape(entry_point)}\s*\(", code):
        # Full function returned: keep the prompt's imports/helpers, then the model's function.
        head = prompt[: prompt.find(f"def {entry_point}")] if f"def {entry_point}" in prompt else ""
        body = head + "\n" + code
    else:
        body = prompt + code  # body-only continuation of the prompt
    return f"{body}\n\n{test}\n\ncheck({entry_point})\n"


def build_bigcodebench_program(completion: str, test: str) -> str:
    code = extract_code(completion)
    return (
        f"{code}\n\n{test}\n\n"
        "import unittest, sys\n"
        "_r = unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestCases))\n"
        "sys.exit(0 if _r.wasSuccessful() else 1)\n"
    )


def score_code(
    dataset: str, prompt: str, prediction: str, metadata: Dict[str, Any], timeout_s: float = 10.0
) -> Optional[bool]:
    test = metadata.get("test", "")
    entry = metadata.get("entry_point", "")
    if not test:
        return None
    if dataset == "bigcodebench":
        program = build_bigcodebench_program(prediction, test)
    else:
        program = build_humaneval_program(prompt, prediction, test, entry)
    ok, err = run_python(program, timeout_s)
    if not ok and ("ModuleNotFoundError" in err or "No module named" in err):
        return None  # environment cannot run this test; not the model's fault
    return ok


# Kept for backward compatibility with older callers.
def score_python_code(completion: str, test_code: str, entry_point: Optional[str] = None, timeout_s: float = 5.0):
    program = f"{extract_code(completion)}\n\n{test_code}\n" + (f"\ncheck({entry_point})\n" if entry_point else "")
    return run_python(program, timeout_s)


# ==============================================================================
# 5. IFEval
# ==============================================================================

def _words(t: str):
    return re.findall(r"\b\w+\b", t)


def _cmp(value: int, relation: Optional[str], target: int) -> bool:
    if relation in ("less than",):
        return value < target
    if relation in ("at most",):
        return value <= target
    return value >= target  # "at least" (IFEval default)


def check_ifeval_instruction(text: str, instr_id: str, kw: Dict[str, Any]) -> Optional[bool]:
    """One IFEval instruction. None = no checker for this instruction type."""
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    low = text.lower()
    if instr_id == "keywords:existence":
        return all(k.lower() in low for k in kw.get("keywords", []))
    if instr_id == "keywords:forbidden_words":
        return not any(re.search(rf"\b{re.escape(w.lower())}\b", low) for w in kw.get("forbidden_words", []))
    if instr_id == "keywords:frequency":
        n = len(re.findall(rf"\b{re.escape(kw.get('keyword', '').lower())}\b", low))
        return _cmp(n, kw.get("relation"), int(kw.get("frequency", 1)))
    if instr_id == "keywords:letter_frequency":
        return _cmp(low.count(kw.get("letter", "").lower()), kw.get("let_relation"), int(kw.get("let_frequency", 1)))
    if instr_id == "length_constraints:number_words":
        return _cmp(len(_words(text)), kw.get("relation"), int(kw.get("num_words", 0)))
    if instr_id == "length_constraints:number_sentences":
        n = len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])
        return _cmp(n, kw.get("relation"), int(kw.get("num_sentences", 1)))
    if instr_id == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\s*\*\*\*\s*", text.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if instr_id == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*[\*\-]\s", text, re.MULTILINE))
        return n == int(kw.get("num_bullets", 1))
    if instr_id == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"\*[^\n\*]+\*", text)) >= int(kw.get("num_highlights", 1))
    if instr_id == "detectable_format:title":
        return bool(re.search(r"<<[^\n]+>>", text))
    if instr_id == "detectable_format:json_format":
        body = extract_code(text).strip() if "```" in text else text.strip()
        try:
            json.loads(body)
            return True
        except ValueError:
            return False
    if instr_id == "detectable_format:multiple_sections":
        splitter = kw.get("section_spliter", "Section")
        return len(re.findall(rf"{re.escape(splitter)}\s*\d+", text)) >= int(kw.get("num_sections", 1))
    if instr_id == "detectable_format:constrained_response":
        return any(o in text for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if instr_id == "change_case:english_lowercase":
        return text == text.lower()
    if instr_id == "change_case:english_capital":
        return text == text.upper()
    if instr_id == "change_case:capital_word_frequency":
        n = len([w for w in _words(text) if w.isupper() and len(w) > 1])
        return _cmp(n, kw.get("capital_relation"), int(kw.get("capital_frequency", 1)))
    if instr_id == "punctuation:no_comma":
        return "," not in text
    if instr_id == "startend:end_checker":
        return text.strip().lower().endswith(str(kw.get("end_phrase", "")).strip().lower())
    if instr_id == "startend:quotation":
        t = text.strip()
        return len(t) > 1 and t[0] == '"' and t[-1] == '"'
    if instr_id == "detectable_content:postscript":
        return str(kw.get("postscript_marker", "P.S.")).lower() in low
    if instr_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\]]+\]", text)) >= int(kw.get("num_placeholders", 1))
    if instr_id == "combination:repeat_prompt":
        return text.strip().lower().startswith(str(kw.get("prompt_to_repeat", "")).strip().lower())
    if instr_id == "combination:two_responses":
        return len([p for p in text.split("******") if p.strip()]) == 2
    return None


def score_ifeval(prediction: str, metadata: Dict[str, Any]) -> Optional[bool]:
    """All instructions must pass (IFEval strict). None if any instruction has no checker."""
    ids = metadata.get("instruction_id_list", [])
    kwargs = metadata.get("kwargs", [{}] * len(ids))
    if not ids:
        return None
    results = [check_ifeval_instruction(prediction, i, k) for i, k in zip(ids, kwargs)]
    if any(r is None for r in results):
        return None
    return all(results)


# Backward-compatible name used by older tests
def score_instruction_following(prediction: str, rule_type: str, rule_arg: Any) -> Optional[bool]:
    return check_ifeval_instruction(prediction, rule_type, rule_arg if isinstance(rule_arg, dict) else {})


# ==============================================================================
# Dispatcher
# ==============================================================================

_SCORER_BY_DATASET = {
    "arc_easy": "multiple_choice",
    "mmlu": "multiple_choice",
    "mmlu_pro": "multiple_choice",
    "gsm8k": "math",
    "math_500": "math_latex",
    "humaneval": "code",
    "bigcodebench": "code",
    "ifeval": "ifeval",
    "wildchat": "pairwise_judge",
}


def score_prediction(
    dataset: str,
    prediction: str,
    reference: str,
    metadata: Optional[Dict[str, Any]] = None,
    scorer_type: Optional[str] = None,
    prompt: str = "",
) -> Optional[bool]:
    meta = metadata or {}
    stype = (scorer_type or _SCORER_BY_DATASET.get(dataset.lower(), "")).lower()
    if stype == "multiple_choice":
        return score_multiple_choice(prediction, reference)
    if stype == "math":
        return score_math_answer(prediction, reference)
    if stype == "math_latex":
        return score_math_latex(prediction, reference)
    if stype == "code":
        return score_code(dataset.lower(), prompt, prediction, meta)
    if stype == "ifeval":
        return score_ifeval(prediction, meta)
    if stype == "pairwise_judge":
        return None  # no ground truth; blinded pairwise judging is Phase 3 (E13)
    return None
