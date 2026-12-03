"""Deterministic mock tiers for --mock mode and the test suite (no keys, no model weights).

Mock rows carry model_id 'mock/<tier>' and hardware_profile 'mock' so they can never be mistaken
for real measurements. They are never written to the main trace database.
"""

import hashlib
from typing import Optional

from camir.accounting.timing import compute_timing_breakdown
from camir.tiers.base import BaseTier
from camir.traces.schema import TierResult, TokenLogprob

_QUALITY = {"small": 0.55, "medium": 0.75, "large": 0.9}  # chance the mock picks the "right" letter
_SPEED_S = {"small": 0.02, "medium": 0.08, "large": 0.05}


class MockTier(BaseTier):
    quantization = "mock"
    backend_name = "mock"
    hardware_profile = "mock"

    def __init__(self, tier_name: str = "small"):
        self._tier_name = tier_name

    @property
    def tier_name(self) -> str:
        return self._tier_name

    @property
    def model_id(self) -> str:
        return f"mock/{self._tier_name}"

    @property
    def is_mock(self) -> bool:
        return True

    def generate(self, prompt, max_tokens=512, temperature=0.0, seed=42, system_prompt: Optional[str] = None) -> TierResult:
        h = int(hashlib.sha256(f"{self._tier_name}|{prompt}".encode()).hexdigest(), 16)
        letter = "ABCD"[h % 4]
        conf = -0.05 if (h >> 8) % 100 < 100 * _QUALITY[self._tier_name] else -1.2
        text = f"{letter} (mock answer)"
        n_out = min(max_tokens, 4)
        t = _SPEED_S[self._tier_name]
        return TierResult(
            text=text,
            logprobs=[TokenLogprob(token_id=i, token_str=text[i], logprob=conf, top2_margin=abs(conf) * 3) for i in range(n_out)],
            prompt_tokens=len(prompt.split()),
            output_tokens=n_out,
            timing=compute_timing_breakdown(0.0, t * 0.3, t * 0.3, t * 0.7, n_out, True, "n/a"),
            model_id=self.model_id,
            energy_j=None,
            energy_method="none",
            hardware_profile="mock",
        )


def MockHostedTier(tier_name: str = "large") -> MockTier:  # noqa: N802
    return MockTier(tier_name)


def _mock_score_prefill(self, prompt, answer, system_prompt=None):
    """Mock verifier: deterministic per-token scores, no model."""
    h = int(hashlib.sha256(f"verify|{prompt}|{answer}".encode()).hexdigest(), 16)
    n = max(1, len(answer.split()))
    return [-0.1 - (h % 7) / 10.0] * n, 0.001, None, "none"


MockTier.score_prefill = _mock_score_prefill
