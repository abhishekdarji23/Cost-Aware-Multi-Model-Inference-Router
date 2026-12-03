"""Local tiers on Apple Silicon. Both delegate execution to the MLX-LM backend.

- small:  Qwen2.5-1.5B-Instruct, 4-bit
- medium: Qwen2.5-7B-Instruct, 4-bit (also the fallback verifier for P5, see Spike S6)
"""

from typing import List, Optional, Tuple

from camir.backends.mlx_backend import MLXBackend
from camir.tiers.base import BaseTier
from camir.traces.schema import TierResult

SMALL_MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
MEDIUM_MODEL_ID = "mlx-community/Qwen2.5-7B-Instruct-4bit"


class LocalMLXTier(BaseTier):
    quantization = "4bit"
    backend_name = "mlx"

    def __init__(self, model_id: str = SMALL_MODEL_ID, tier_name: str = "small"):
        self._tier_name = tier_name
        self._model_id = model_id
        self.backend = MLXBackend(model_id=model_id)

    @property
    def tier_name(self) -> str:
        return self._tier_name

    @property
    def model_id(self) -> str:
        return self._model_id

    def load_model(self) -> None:
        self.backend.load_model(self._model_id)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int = 42,
        system_prompt: Optional[str] = None,
    ) -> TierResult:
        return self.backend.generate(prompt, max_tokens, temperature, seed, system_prompt)

    def score_prefill(
        self, prompt: str, answer: str, system_prompt: Optional[str] = None
    ) -> Tuple[List[float], float, Optional[float], str]:
        return self.backend.score_prefill(prompt, answer, system_prompt)


class MediumMLXTier(LocalMLXTier):
    def __init__(self, model_id: str = MEDIUM_MODEL_ID, tier_name: str = "medium"):
        super().__init__(model_id=model_id, tier_name=tier_name)
