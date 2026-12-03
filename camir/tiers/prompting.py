"""Prompt template and per-task generation limits (a locked Phase 2 decision).

Every tier gets the same system prompt and the same max-token budget for a given scorer type,
so differences between tiers come from the model, not from the prompt. The template name and
token budget both go into config_hash.
"""

from typing import Dict

PROMPT_TEMPLATE_VERSION = "chat_v2"

SYSTEM_PROMPTS: Dict[str, str] = {
    "multiple_choice": (
        "You are answering a multiple-choice question. Reply with the letter of the correct "
        "choice first (for example 'B'), optionally followed by one short sentence."
    ),
    "math": (
        "Solve the problem step by step, briefly. End with a final line of the form "
        "'#### <number>'."
    ),
    "math_latex": "Solve the problem step by step, briefly. Put the final answer in \\boxed{}.",
    "code": (
        "Complete the Python function. Reply with the complete function (signature included) "
        "in a single ```python code block, with any imports it needs. No explanation."
    ),
    "ifeval": "Follow every instruction in the request exactly.",
    "pairwise_judge": "You are a helpful assistant.",
}

MAX_TOKENS: Dict[str, int] = {
    "multiple_choice": 16,
    "math": 320,
    "math_latex": 512,
    "code": 384,
    "ifeval": 384,
    "pairwise_judge": 256,
}

DEFAULT_SCORER = "pairwise_judge"


def scorer_for(item: Dict) -> str:
    return item.get("scorer") or DEFAULT_SCORER


def system_prompt_for(item: Dict) -> str:
    return SYSTEM_PROMPTS.get(scorer_for(item), SYSTEM_PROMPTS[DEFAULT_SCORER])


def max_tokens_for(item: Dict) -> int:
    return MAX_TOKENS.get(scorer_for(item), MAX_TOKENS[DEFAULT_SCORER])
