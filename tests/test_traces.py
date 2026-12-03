"""Trace contract, config hash and store/cache behaviour."""

import pytest
from pydantic import ValidationError

from camir.tiers.mock import MockTier
from camir.traces.collector import TraceCollector, answer_letter_logprob, tier_config_hash
from camir.traces.schema import TokenLogprob, TraceRow
from camir.traces.store import TraceStore
from camir.utils.hashing import compute_config_hash


def _row(**kw):
    base = dict(trace_id="t1", prompt_id="p1", dataset="arc_easy", tier="small", model_id="m",
                config_hash="h", prompt_text="q", output_text="B", prompt_tokens=5, output_tokens=1)
    base.update(kw)
    return TraceRow(**base)


def test_trace_row_validation():
    assert _row(tier="SMALL").tier == "small"
    with pytest.raises(ValidationError):
        _row(tier="huge")
    with pytest.raises(ValidationError):
        _row(energy_method="guessed")


def test_config_hash_covers_every_field():
    base = {"model_id": "m", "quantization": "4bit", "backend": "mlx", "max_tokens": 16, "temperature": 0.0,
            "seed": 42, "prompt_template": "chat_v2", "hardware_profile": "apple_silicon",
            "library_versions": {"mlx": "1"}}
    h = compute_config_hash(base)
    assert compute_config_hash(dict(base)) == h  # deterministic
    for k, v in [("model_id", "m2"), ("quantization", "8bit"), ("backend", "llama.cpp"), ("max_tokens", 32),
                 ("temperature", 0.7), ("seed", 1), ("prompt_template", "other"),
                 ("hardware_profile", "nvidia"), ("library_versions", {"mlx": "2"})]:
        assert compute_config_hash({**base, k: v}) != h, k


def test_store_roundtrip_and_uniqueness(tmp_path):
    s = TraceStore(tmp_path / "t.sqlite")
    r = _row(mean_logprob=-0.2, ttft_measured=False)
    assert s.save_trace(r) is True
    assert s.save_trace(_row(trace_id="t2")) is False  # same (prompt, tier, config) -> rejected
    back = s.get_trace("p1", "small", "h")
    assert back.mean_logprob == -0.2 and back.ttft_measured is False and back.cache_disabled is True
    assert s.export_to_parquet(tmp_path / "t.parquet") == 1


def test_collector_is_resumable_and_records_signals(tmp_path):
    s = TraceStore(tmp_path / "t.sqlite")
    small, med = MockTier("small"), MockTier("medium")
    c = TraceCollector(s, small_tier=small, medium_tier=med, verifier_tier=med)
    item = {"prompt_id": "p1", "dataset": "arc_easy", "scorer": "multiple_choice", "prompt": "Q?\nChoices:\n(A) x\nAnswer:"}
    rows = c.collect_prompt_traces(item, verify_small=True)
    assert [r.tier for r in rows] == ["small", "medium"]
    assert all(r.mean_logprob is not None and r.token_logprobs_json for r in rows)
    assert rows[0].answer_token_logprob is not None  # MC prompt -> letter log-prob stored
    assert len(s.get_all_verifications()) == 1
    assert c.new_rows == 2
    c.collect_prompt_traces(item, verify_small=True)  # second run: all from cache
    assert c.new_rows == 2 and c.cache_hits == 2
    assert s.count_traces() == 2 and len(s.get_all_verifications()) == 1


def test_config_hash_depends_on_token_budget():
    t = MockTier("small")
    assert tier_config_hash(t, 16) != tier_config_hash(t, 320)


def test_answer_letter_logprob():
    lps = [TokenLogprob(token_id=1, token_str="The", logprob=-1.0), TokenLogprob(token_id=2, token_str=" B", logprob=-0.3)]
    assert answer_letter_logprob(lps) == -0.3
    assert answer_letter_logprob([TokenLogprob(token_id=1, token_str="Because", logprob=-1.0)]) is None
