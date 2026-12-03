"""Timing utilities.

Rules (Coding Plan v3, Phase 2 timing rules):
- always time.perf_counter();
- model load time is recorded separately and never included in request latency;
- warm-up calls are discarded;
- TTFT = time from request start to first generated token; TPOT = decode time / (tokens - 1).
"""

import time
from typing import Optional

from camir.traces.schema import TimingBreakdown


class HighResTimer:
    def __init__(self):
        self._start: Optional[float] = None
        self._end: Optional[float] = None

    def start(self):
        self._start = time.perf_counter()
        self._end = None

    def stop(self) -> float:
        self._end = time.perf_counter()
        return 0.0 if self._start is None else self._end - self._start

    @property
    def elapsed(self) -> float:
        if self._start is None:
            return 0.0
        return (self._end if self._end is not None else time.perf_counter()) - self._start


def compute_timing_breakdown(
    t_load_s: float,
    t_prefill_s: float,
    t_ttft_s: float,
    t_decode_s: float,
    output_tokens: int,
    cache_disabled: bool = True,
    thermal_state: str = "unknown",
    ttft_measured: bool = True,
) -> TimingBreakdown:
    """t_total = prefill + decode (load excluded). TPOT averages the inter-token gaps."""
    t_total_s = t_prefill_s + t_decode_s
    tpot_s = t_decode_s / (output_tokens - 1) if output_tokens > 1 else 0.0
    return TimingBreakdown(
        t_load_s=max(0.0, t_load_s),
        t_prefill_s=max(0.0, t_prefill_s),
        t_ttft_s=max(0.0, t_ttft_s),
        t_decode_s=max(0.0, t_decode_s),
        t_total_s=max(0.0, t_total_s),
        tpot_s=max(0.0, tpot_s),
        ttft_measured=ttft_measured,
        cache_disabled=cache_disabled,
        thermal_state=thermal_state,
    )
