"""Anthropic provider request shape, checked against a fake client (no network)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.chunks import Chunk
from src.prompts import build_user_prompt
from src.providers.anthropic_provider import AnthropicProvider
from src.providers.base import source_labels
from src.retrieval import Retrieved
from src.usage import cost_usd


class FakeMessages:
    def __init__(self, **usage_extra):
        self.calls = []
        self.counted = []
        self.usage_extra = usage_extra

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Passwords must be at least 15 characters [1].")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10, **self.usage_extra),
        )

    def count_tokens(self, **kwargs):
        self.counted.append(kwargs)
        return SimpleNamespace(input_tokens=1234)


def _provider(usage_extra=None, **kwargs):
    p = AnthropicProvider(model="claude-haiku-5-5", cite_mode="prompt", use_cache=False, **kwargs)
    fake = FakeMessages(**(usage_extra or {}))
    p._client = SimpleNamespace(messages=fake)
    return p, fake


def _retrieved():
    chunk = Chunk("doc:0000", "Passwords SHALL be at least 15 characters.", "doc.pdf", "pdf", "prose", 0, {"page": 1})
    return [Retrieved(chunk=chunk, text=chunk.text, score=0.9)]


def test_no_temperature_is_sent_by_default(tmp_path, monkeypatch):
    # Current Claude models reject `temperature` with a 400.
    monkeypatch.chdir(tmp_path)  # usage log lands in the temp folder
    p, fake = _provider()
    p.answer("How long must passwords be?", _retrieved())
    sent = fake.calls[0]
    assert "temperature" not in sent
    assert "temperature" not in (sent.get("extra_body") or {})


def test_temperature_is_sent_when_asked_for(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p, fake = _provider(temperature=0.0)
    p.answer("How long must passwords be?", _retrieved())
    assert fake.calls[0]["extra_body"] == {"temperature": 0.0}


def test_current_claude_models_are_priced():
    # 1M output tokens on a 100K-token prompt: the short rate card
    assert cost_usd("claude-haiku-5-5", 100_000, 1_000_000) == pytest.approx(0.51)
    assert cost_usd("claude-sonnet-5-5", 1_000_000, 1_000_000) == pytest.approx(12.0)


def test_cached_sources_are_a_separate_block(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p, fake = _provider(cache_sources=True)
    hits = _retrieved()
    p.answer("How long must passwords be?", hits)
    blocks = fake.calls[0]["messages"][0]["content"]
    assert len(blocks) == 2
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in blocks[1]
    assert blocks[0]["text"] + blocks[1]["text"] == build_user_prompt(
        "How long must passwords be?", [h.text for h in hits], source_labels(hits))


def test_default_request_shape_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p, fake = _provider()
    p.answer("How long must passwords be?", _retrieved())
    blocks = fake.calls[0]["messages"][0]["content"]
    assert len(blocks) == 1 and "cache_control" not in blocks[0]


def test_cache_sources_needs_numbered_citations():
    with pytest.raises(ValueError):
        AnthropicProvider(model="claude-haiku-5-5", cite_mode="native", cache_sources=True)


def test_cache_tokens_are_recorded_and_priced(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p, _ = _provider(usage_extra={"cache_read_input_tokens": 400_000, "cache_creation_input_tokens": 0},
                     cache_sources=True)
    ans = p.answer("How long must passwords be?", _retrieved())
    assert ans.usage.cache_read_tokens == 400_000
    assert ans.usage.cost_usd == pytest.approx(cost_usd("claude-haiku-5-5", 100, 10, 0, 400_000))


def test_count_tokens_uses_same_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p, fake = _provider(cache_sources=True)
    assert p.count_tokens("How long must passwords be?", _retrieved()) == 1234
    p.answer("How long must passwords be?", _retrieved())
    sent = {k: v for k, v in fake.calls[0].items() if k != "max_tokens"}
    assert fake.counted[0] == sent
