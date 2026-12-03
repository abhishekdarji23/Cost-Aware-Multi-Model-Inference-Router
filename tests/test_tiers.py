"""Tier adapters: contract, hosted-key handling, prompt rules. No model weights loaded."""

import pytest

from camir.tiers.base import BaseTier
from camir.tiers.hosted_api import HostedAPITier
from camir.tiers.mlx_local import LocalMLXTier, MediumMLXTier
from camir.tiers.mock import MockTier
from camir.tiers.prompting import MAX_TOKENS, SYSTEM_PROMPTS, max_tokens_for, system_prompt_for


def test_mock_tier_contract():
    t = MockTier("large")
    assert isinstance(t, BaseTier) and t.model_id == "mock/large"
    r = t.generate("hello", max_tokens=8)
    assert r.output_tokens <= 8 and r.hardware_profile == "mock" and r.energy_method == "none"
    assert t.generate("hello").text == r.text  # deterministic


def test_local_tiers_are_lazy():
    s, m = LocalMLXTier(), MediumMLXTier()
    assert s.tier_name == "small" and "1.5B" in s.model_id
    assert m.tier_name == "medium" and "7B" in m.model_id
    assert s.backend._model is None  # nothing loaded at construction


def test_hosted_tier_without_key(monkeypatch):
    for k in ("FIREWORKS_API_KEY", "OPENAI_API_KEY", "TOGETHER_API_KEY"):
        monkeypatch.setenv(k, "")
    t = HostedAPITier(tier_name="large")
    assert t.has_api_key is False
    with pytest.raises(ValueError):
        t.generate("hi")


def test_hosted_model_from_env(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key")
    monkeypatch.setenv("HOSTED_MODEL_ID", "accounts/fireworks/models/some-model")
    t = HostedAPITier(tier_name="large")
    assert t.has_api_key and t.model_id == "accounts/fireworks/models/some-model"
    assert "fireworks" in t.base_url


def test_prompt_rules_cover_every_scorer():
    assert set(SYSTEM_PROMPTS) == set(MAX_TOKENS)
    assert max_tokens_for({"scorer": "multiple_choice"}) == 16
    assert "letter" in system_prompt_for({"scorer": "multiple_choice"})
    assert max_tokens_for({}) == MAX_TOKENS["pairwise_judge"]
