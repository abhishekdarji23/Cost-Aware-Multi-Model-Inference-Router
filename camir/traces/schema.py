"""Data contracts (Pydantic) for CAMIR execution traces.

Three record types:
- TierResult:        in-memory result of one generation call by a tier adapter.
- TraceRow:          persistent record of (prompt, tier, config) -> output + signals + accounting.
- VerificationRow:   persistent record of a verifier scoring another tier's answer in one
                     prefill pass (no decoding). Needed later for P5 (Phase 3).

Accounting rule: dollars, seconds and joules live in separate fields and are never added.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

VALID_TIERS = ("small", "medium", "large")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TokenLogprob(BaseModel):
    """Log-probability of one generated token and the top-1 minus top-2 margin at that step."""

    token_id: int
    token_str: str
    logprob: float
    top2_margin: Optional[float] = None


class TimingBreakdown(BaseModel):
    """Latency of one call. Model load time is kept separate from inference time."""

    t_load_s: float = 0.0
    t_prefill_s: float = 0.0
    t_ttft_s: float = 0.0
    t_decode_s: float = 0.0
    t_total_s: float = 0.0
    tpot_s: float = 0.0
    ttft_measured: bool = True
    cache_disabled: bool = True
    thermal_state: str = "unknown"


class TierResult(BaseModel):
    """In-memory generation result returned by every tier adapter."""

    text: str
    token_ids: List[int] = Field(default_factory=list)
    logprobs: List[TokenLogprob] = Field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    timing: TimingBreakdown
    model_id: str
    finish_reason: str = "stop"
    energy_j: Optional[float] = None
    energy_method: str = "estimated"
    hardware_profile: str = "apple_silicon"
    raw_response_metadata: Dict[str, Any] = Field(default_factory=dict)


class TraceRow(BaseModel):
    """Persistent record of a single prompt executed by a single tier under one config."""

    trace_id: str
    prompt_id: str
    group_id: Optional[str] = None
    dataset: str
    tier: str
    model_id: str
    config_hash: str
    prompt_text: str
    output_text: str
    finish_reason: str = "stop"
    prompt_tokens: int
    output_tokens: int

    # Confidence signals (None when the backend does not return log-probs)
    mean_logprob: Optional[float] = None
    min_logprob: Optional[float] = None
    mean_top2_margin: Optional[float] = None
    answer_token_logprob: Optional[float] = None  # MC prompts only: log-prob of the choice letter
    token_logprobs_json: Optional[str] = None  # per-token log-probs, kept for Phase 3 early-abort replay

    # Dollars
    cost_usd: float = 0.0
    # Seconds
    t_load_s: float = 0.0
    t_prefill_s: float = 0.0
    t_ttft_s: float = 0.0
    t_decode_s: float = 0.0
    t_total_s: float = 0.0
    tpot_s: float = 0.0
    ttft_measured: bool = True
    # Joules
    energy_j: Optional[float] = None
    energy_method: str = "estimated"

    cache_disabled: bool = True
    thermal_state: str = "unknown"
    hardware_profile: str = "apple_silicon"
    created_at: str = Field(default_factory=_now)

    @field_validator("tier")
    @classmethod
    def validate_tier(cls, v: str) -> str:
        if v.lower() not in VALID_TIERS:
            raise ValueError(f"Invalid tier '{v}'. Must be one of {VALID_TIERS}")
        return v.lower()

    @field_validator("energy_method")
    @classmethod
    def validate_energy_method(cls, v: str) -> str:
        if v not in ("estimated", "measured", "none"):
            raise ValueError("energy_method must be 'estimated', 'measured' or 'none'")
        return v


class VerificationRow(BaseModel):
    """A verifier tier scores a candidate tier's answer with one prefill (teacher-forced) pass."""

    verification_id: str
    prompt_id: str
    candidate_tier: str
    candidate_config_hash: str
    verifier_tier: str
    verifier_model_id: str
    verifier_config_hash: str
    answer_tokens: int
    mean_logprob: float
    min_logprob: float
    cost_usd: float = 0.0
    t_prefill_s: float = 0.0
    energy_j: Optional[float] = None
    energy_method: str = "estimated"
    thermal_state: str = "unknown"
    hardware_profile: str = "apple_silicon"
    created_at: str = Field(default_factory=_now)
