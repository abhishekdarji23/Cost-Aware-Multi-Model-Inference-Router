"""Phase 2 baseline routing policies, replayed over cached traces.

A policy sees one prompt (its text and the cached per-tier outcomes) and returns the ordered list
of tiers it *calls*. The last tier's answer is served. Earlier calls are wasted work (a rejected
small attempt in a cascade) and are paid for in dollars, seconds and joules separately.

Baselines, in Coding Plan v3 order:
  always-small / always-medium / always-large, random mix, oracle,
  log-prob cascade, complexity-tier router (rule-based, LiteLLM-style; re-implemented, not
  LiteLLM code), feature router (logistic regression on prompt features, cross-fitted).

Policies that need the "top" tier use the largest tier that has traces (large if collected,
otherwise medium), so the same code runs with or without the hosted tier.
"""

import math
import random
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence

import numpy as np

TIER_ORDER = ("small", "medium", "large")


def top_tier(available: Sequence[str]) -> str:
    return [t for t in TIER_ORDER if t in available][-1]


class BasePolicy(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def calls(self, item: Dict, outcomes: Dict[str, Dict], available: Sequence[str]) -> List[str]:
        """Ordered tiers called for this prompt; the last one is served."""


class AlwaysTierPolicy(BasePolicy):
    def __init__(self, tier: str):
        self.tier = tier

    @property
    def name(self) -> str:
        return f"always-{self.tier}"

    def calls(self, item, outcomes, available):
        return [self.tier]


def AlwaysSmallPolicy():  # noqa: N802 - kept for readability in scripts/tests
    return AlwaysTierPolicy("small")


def AlwaysMediumPolicy():  # noqa: N802
    return AlwaysTierPolicy("medium")


def AlwaysLargePolicy():  # noqa: N802
    return AlwaysTierPolicy("large")


class RandomMixPolicy(BasePolicy):
    """Each prompt goes to a tier drawn at random (fixed seed) with the given weights."""

    def __init__(self, weights: Optional[Dict[str, float]] = None, seed: int = 42):
        self.weights = weights
        self.seed = seed
        self._rng = random.Random(seed)

    @property
    def name(self) -> str:
        return "random-mix"

    def reset(self):
        self._rng = random.Random(self.seed)

    def calls(self, item, outcomes, available):
        w = self.weights or {t: 1.0 for t in available}
        tiers = [t for t in available if w.get(t, 0) > 0]
        return [self._rng.choices(tiers, weights=[w[t] for t in tiers])[0]]


class OraclePolicy(BasePolicy):
    """Cheapest tier whose answer is correct (needs ground truth: an upper bound, not a router)."""

    @property
    def name(self) -> str:
        return "oracle"

    def calls(self, item, outcomes, available):
        for t in [t for t in TIER_ORDER if t in available]:
            if outcomes[t]["correct"] is True:
                return [t]
        return [[t for t in TIER_ORDER if t in available][0]]


class LogprobCascadePolicy(BasePolicy):
    """Run small; accept its answer if signal >= tau, else escalate to the top tier.

    signal is one of: mean_logprob, min_logprob, mean_top2_margin, answer_token_logprob
    (answer_token_logprob falls back to mean_logprob for non-multiple-choice prompts).
    """

    def __init__(self, tau: float, signal: str = "mean_logprob", target: Optional[str] = None):
        self.tau = tau
        self.signal = signal
        self.target = target

    @property
    def name(self) -> str:
        return f"logprob-cascade({self.signal}>={self.tau:g})"

    def score(self, small: Dict) -> float:
        v = small.get(self.signal)
        if v is None and self.signal == "answer_token_logprob":
            v = small.get("mean_logprob")
        return -math.inf if v is None else float(v)

    def calls(self, item, outcomes, available):
        target = self.target or top_tier(available)
        if self.score(outcomes["small"]) >= self.tau:
            return ["small"]
        return ["small", target]


# ---------------------------------------------------------------------------- complexity router
_CODE_RE = re.compile(r"\b(def|class|import|return|function|python|code|implement)\b|```", re.I)
_MATH_RE = re.compile(r"\d+\s*[\+\-\*/=]\s*\d+|\\frac|\bsolve\b|\bcalculate\b|\bhow many\b|\bhow much\b", re.I)
_REASON_RE = re.compile(r"\b(explain|prove|why|step by step|analy[sz]e|compare|derive)\b", re.I)


def complexity_score(prompt: str) -> int:
    """0-4: long prompt, code, math, reasoning keywords (one point each; length counts up to 2)."""
    n_words = len(prompt.split())
    s = (n_words > 120) + (n_words > 300)
    s += bool(_CODE_RE.search(prompt)) + bool(_MATH_RE.search(prompt)) + bool(_REASON_RE.search(prompt))
    return int(s)


class ComplexityRouterPolicy(BasePolicy):
    """Rule-based complexity tiers: SIMPLE -> small, MEDIUM -> medium, COMPLEX -> top tier.

    Modelled on the idea of complexity-tier routing in gateways such as LiteLLM. This is our own
    re-implementation of the idea with hand-set rules; it is not LiteLLM's code.
    """

    def __init__(self, simple_max: int = 0, medium_max: int = 1):
        self.simple_max = simple_max
        self.medium_max = medium_max

    @property
    def name(self) -> str:
        return "complexity-router (LiteLLM-style, re-impl.)"

    def calls(self, item, outcomes, available):
        s = complexity_score(item["prompt"])
        if s <= self.simple_max:
            return ["small"]
        if s <= self.medium_max and "medium" in available:
            return ["medium"]
        return [top_tier(available)]


# ---------------------------------------------------------------------------- feature router
def prompt_features(prompt: str) -> np.ndarray:
    words = prompt.split()
    return np.array(
        [
            1.0,
            math.log1p(len(words)),
            math.log1p(sum(c.isdigit() for c in prompt)),
            float(bool(_CODE_RE.search(prompt))),
            float(bool(_MATH_RE.search(prompt))),
            float(bool(_REASON_RE.search(prompt))),
            float("Choices:" in prompt),
            math.log1p(prompt.count("\n")),
        ]
    )


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 500, lr: float = 0.5) -> np.ndarray:
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    Xs = np.hstack([X[:, :1], (X[:, 1:] - mu) / sd])
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xs @ w))
        grad = Xs.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]] / len(y)
        w -= lr * grad
    return np.r_[w, mu, sd]


def predict_logistic(params: np.ndarray, X: np.ndarray) -> np.ndarray:
    k = X.shape[1]
    w, mu, sd = params[:k], params[k : 2 * k - 1], params[2 * k - 1 :]
    Xs = np.hstack([X[:, :1], (X[:, 1:] - mu) / sd])
    return 1 / (1 + np.exp(-Xs @ w))


class FeatureRouterPolicy(BasePolicy):
    """Predict P(small is correct) from prompt features; send to small if >= threshold.

    p_small must be supplied per prompt_id (see replay.engine.crossfit_feature_router), so the
    prediction for a prompt never comes from a model that saw that prompt's group.
    """

    def __init__(self, p_small: Dict[str, float], threshold: float = 0.5):
        self.p_small = p_small
        self.threshold = threshold

    @property
    def name(self) -> str:
        return f"feature-router(p>={self.threshold:g})"

    def calls(self, item, outcomes, available):
        p = self.p_small.get(item["prompt_id"], 0.0)
        return ["small"] if p >= self.threshold else [top_tier(available)]
