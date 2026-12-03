"""MLX-LM backend for Apple Silicon.

Two operations:
- generate():      greedy step-by-step decoding with per-token log-prob and top-1/top-2 margin,
                   TTFT measured at the first sampled token, load time kept separate.
- score_prefill(): teacher-forced scoring of a supplied answer in one forward pass (no decoding).
                   This is the verifier primitive needed for P5 (Phase 3).

The chat template of the instruct model is always applied, with the system prompt given.
"""

import time
from typing import List, Optional, Tuple

from camir.accounting.energy import EnergyTracker
from camir.accounting.timing import compute_timing_breakdown
from camir.backends.base import BaseBackend
from camir.traces.schema import TierResult, TokenLogprob
from camir.utils.hardware import get_thermal_state


class MLXBackend(BaseBackend):
    def __init__(self, model_id: Optional[str] = None):
        self._model_id = model_id
        self._model = None
        self._tokenizer = None
        self._is_warmed_up = False
        self._load_time_s = 0.0

    @property
    def name(self) -> str:
        return "mlx"

    @property
    def load_time_s(self) -> float:
        return self._load_time_s

    def is_available(self) -> bool:
        try:
            import mlx.core  # noqa: F401
            import mlx_lm  # noqa: F401

            return True
        except ImportError:
            return False

    def load_model(self, model_id: Optional[str] = None) -> None:
        model_id = model_id or self._model_id
        if not model_id:
            raise ValueError("MLXBackend needs a model_id")
        if self._model is not None and self._model_id == model_id:
            return
        import mlx_lm

        self._model_id = model_id
        t0 = time.perf_counter()
        self._model, self._tokenizer = mlx_lm.load(model_id)
        self._load_time_s = time.perf_counter() - t0
        self._is_warmed_up = False

    def warmup(self) -> None:
        """One throwaway generation so Metal kernels are compiled before anything is timed."""
        if self._is_warmed_up:
            return
        self.load_model()
        list(self._iter_tokens(self._encode_chat("Say hi.", None), max_tokens=4))
        self._is_warmed_up = True

    # ------------------------------------------------------------------ helpers
    def _chat_text(self, prompt: str, system_prompt: Optional[str]) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _encode_chat(self, prompt: str, system_prompt: Optional[str]) -> List[int]:
        return list(self._tokenizer.encode(self._chat_text(prompt, system_prompt)))

    def _eos_ids(self) -> set:
        ids = set(getattr(self._tokenizer, "eos_token_ids", None) or [])
        if getattr(self._tokenizer, "eos_token_id", None) is not None:
            ids.add(self._tokenizer.eos_token_id)
        return ids

    def _iter_tokens(self, prompt_ids: List[int], max_tokens: int):
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=0.0)  # greedy: deterministic runs
        # Cast logits to float32 so log-probs are not quantised to bf16 steps (2^-5 nats).
        to_fp32 = lambda tokens, logits: logits.astype(mx.float32)  # noqa: E731
        yield from generate_step(
            prompt=mx.array(prompt_ids),
            model=self._model,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=[to_fp32],
        )

    # ------------------------------------------------------------------ generation
    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int = 42,
        system_prompt: Optional[str] = None,
    ) -> TierResult:
        import mlx.core as mx

        if temperature != 0.0:
            raise ValueError("CAMIR traces use greedy decoding (temperature=0.0) only")
        self.load_model()
        self.warmup()
        mx.random.seed(seed)

        prompt_ids = self._encode_chat(prompt, system_prompt)
        eos_ids = self._eos_ids()
        tokens: List[int] = []
        lps: List[TokenLogprob] = []
        first_token_time: Optional[float] = None
        finish_reason = "length"

        with EnergyTracker(profile="apple_silicon") as energy:
            t_start = time.perf_counter()
            for token, step_lp in self._iter_tokens(prompt_ids, max_tokens):
                tok_id = int(token.item() if hasattr(token, "item") else token)
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                if tok_id in eos_ids:
                    finish_reason = "stop"
                    break
                top2 = mx.topk(step_lp, 2)
                chosen = step_lp[tok_id]
                mx.eval(top2, chosen)
                t1, t2 = sorted((float(top2[0].item()), float(top2[1].item())), reverse=True)
                tokens.append(tok_id)
                lps.append(
                    TokenLogprob(
                        token_id=tok_id,
                        token_str=self._tokenizer.decode([tok_id]),
                        logprob=round(float(chosen.item()), 5),
                        top2_margin=round(t1 - t2, 5),
                    )
                )
            t_end = time.perf_counter()

        if first_token_time is None:
            first_token_time = t_end
        timing = compute_timing_breakdown(
            t_load_s=self._load_time_s,
            t_prefill_s=first_token_time - t_start,
            t_ttft_s=first_token_time - t_start,
            t_decode_s=t_end - first_token_time,
            output_tokens=len(tokens),
            cache_disabled=True,  # no prompt cache is passed to generate_step
            thermal_state=get_thermal_state(),
        )
        return TierResult(
            text=self._tokenizer.decode(tokens).strip(),
            token_ids=tokens,
            logprobs=lps,
            prompt_tokens=len(prompt_ids),
            output_tokens=len(tokens),
            timing=timing,
            model_id=self._model_id,
            finish_reason=finish_reason,
            energy_j=energy.energy_j,
            energy_method=energy.energy_method,
            hardware_profile="apple_silicon",
        )

    # ------------------------------------------------------------------ verification
    def score_prefill(
        self, prompt: str, answer: str, system_prompt: Optional[str] = None
    ) -> Tuple[List[float], float, Optional[float], str]:
        """Log-prob of each answer token given the prompt, from one forward pass.

        Returns (token_logprobs, seconds, joules, energy_method).
        """
        import mlx.core as mx

        self.load_model()
        self.warmup()
        prompt_ids = self._encode_chat(prompt, system_prompt)
        answer_ids = list(self._tokenizer.encode(answer)) or [0]
        ids = prompt_ids + answer_ids
        n_p = len(prompt_ids)

        with EnergyTracker(profile="apple_silicon") as energy:
            t0 = time.perf_counter()
            logits = self._model(mx.array([ids]))[0, n_p - 1 : len(ids) - 1, :].astype(mx.float32)
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            picked = mx.take_along_axis(logp, mx.array(answer_ids)[:, None], axis=-1)[:, 0]
            mx.eval(picked)
            elapsed = time.perf_counter() - t0
        return [float(x) for x in picked.tolist()], elapsed, energy.energy_j, energy.energy_method
