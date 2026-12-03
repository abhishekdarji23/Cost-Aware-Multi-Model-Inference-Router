"""Scorers: right answers pass, wrong answers fail, unscorable rows return None."""

from camir.evaluation.scorers import (
    check_ifeval_instruction,
    extract_boxed_answer,
    extract_math_numerical_answer,
    extract_mc_prediction,
    score_ifeval,
    score_math_latex,
    score_prediction,
)

HE_PROMPT = 'def add(a, b):\n    """Return a + b."""\n'
HE_META = {"entry_point": "add", "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"}


def test_mc_extraction():
    assert extract_mc_prediction("B") == "B"
    assert extract_mc_prediction("(C) because ...") == "C"
    assert extract_mc_prediction("D) solid") == "D"
    assert extract_mc_prediction("The answer is A.") == "A"
    assert extract_mc_prediction("Apples are red") is None  # must not read 'A' from a word
    assert score_prediction("mmlu", "B", "B") is True
    assert score_prediction("arc_easy", "C", "B") is False


def test_gsm8k():
    assert extract_math_numerical_answer("... so 12 - 2 = 10\n#### 10") == 10
    assert extract_math_numerical_answer("The answer is 1,250.") == 1250
    assert score_prediction("gsm8k", "Step 1: 3*4=12\n#### 12", "12") is True
    assert score_prediction("gsm8k", "#### 13", "12") is False


def test_math_latex():
    assert extract_boxed_answer(r"so \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert score_math_latex(r"\boxed{\dfrac{1}{2}}", r"\boxed{\frac{1}{2}}") is True
    assert score_math_latex(r"\boxed{3}", r"\boxed{4}") is False


def test_humaneval_runs_the_tests():
    assert score_prediction("humaneval", "    return a + b\n", "", HE_META, prompt=HE_PROMPT) is True
    assert score_prediction("humaneval", "```python\ndef add(a, b):\n    return a + b\n```", "", HE_META, prompt=HE_PROMPT) is True
    # code that parses but is wrong must FAIL (the old scorer passed it)
    assert score_prediction("humaneval", "    return a - b\n", "", HE_META, prompt=HE_PROMPT) is False
    assert score_prediction("humaneval", "    while True: pass\n", "", {**HE_META}, prompt=HE_PROMPT) is False


def test_bigcodebench_runs_unittest():
    test = ("import unittest\nclass TestCases(unittest.TestCase):\n"
            "    def test_a(self):\n        self.assertEqual(task_func(2), 4)\n")
    meta = {"entry_point": "task_func", "test": test}
    assert score_prediction("bigcodebench", "```python\ndef task_func(x):\n    return x * 2\n```", "", meta) is True
    assert score_prediction("bigcodebench", "def task_func(x):\n    return x + 3\n", "", meta) is False
    missing = "import not_a_real_module_xyz\ndef task_func(x):\n    return 2 * x\n"
    assert score_prediction("bigcodebench", missing, "", meta) is None  # environment, not the model


def test_ifeval():
    assert check_ifeval_instruction("hello world", "keywords:existence", {"keywords": ["world"]}) is True
    assert check_ifeval_instruction("a b c", "length_constraints:number_words", {"relation": "less than", "num_words": 3}) is False
    assert check_ifeval_instruction("no commas here", "punctuation:no_comma", {}) is True
    assert check_ifeval_instruction("x", "language:response_language", {"language": "fr"}) is None
    meta = {"instruction_id_list": ["keywords:existence", "change_case:english_lowercase"],
            "kwargs": [{"keywords": ["cat"]}, {}]}
    assert score_ifeval("a cat sat", meta) is True
    assert score_ifeval("A cat sat", meta) is False


def test_open_ended_is_not_scored():
    assert score_prediction("wildchat", "anything", "") is None
