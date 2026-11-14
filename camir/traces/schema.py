"""Data contracts and Pydantic schemas for CAMIR execution traces."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class TokenLogprob(BaseModel):
    """Token-level log-probability and margin tracking."""
    token_id: int
    token_str: str
    logprob: float
    top2_margin: Optional[float] = None


class TimingBreakdown(BaseModel):
    """Detailed latency metrics adhering to CAMIR timing rules."""
    t_load_s: float = 0.0
    t_prefill_s: float = 0.0
    t_ttft_s: float = 0.0
    t_decode_s: float = 0.0
    t_total_s: float = 0.0
    tpot_s: float = 0.0
    cache_disabled: bool = True
    thermal_state: str = "nominal"


class TierResult(BaseModel):
    """In-memory generation result returned by a Tier adapter."""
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
    """Immutable persistent record of a single prompt execution by a specific tier."""
    trace_id: str
    prompt_id: str
    dataset: str
    tier: str
    model_id: str
    config_hash: str
    prompt_text: str
    output_text: str
    prompt_tokens: int
    output_tokens: int
    answer_token_logprob: Optional[float] = None
    cost_usd: float = 0.0
    t_prefill_s: float = 0.0
    t_ttft_s: float = 0.0
    t_decode_s: float = 0.0
    t_total_s: float = 0.0
    tpot_s: float = 0.0
    energy_j: Optional[float] = None
    energy_method: str = "estimated"
    cache_disabled: bool = True
    thermal_state: str = "nominal"
    hardware_profile: str = "apple_silicon"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @field_validator("tier")
    @classmethod
    def validate_tier(cls, v: str) -> str:
        valid_tiers = {"small", "medium", "large"}
        if v.lower() not in valid_tiers:
            raise ValueError(f"Invalid tier '{v}'. Must be one of {valid_tiers}")
        return v.lower()

