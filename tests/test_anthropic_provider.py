"""Anthropic provider request shape, checked against a fake client (no network)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.chunks import Chunk
from src.providers.anthropic_provider import AnthropicProvider
from src.retrieval import Retrieved
from src.usage import cost_usd


class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Passwords must be at least 15 characters [1].")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        )


def _provider(**kwargs):
    p = AnthropicProvider(model="claude-haiku-5-5", cite_mode="prompt", use_cache=False, **kwargs)
    fake = FakeMessages()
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
    assert cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert cost_usd("claude-sonnet-5-5", 1_000_000, 1_000_000) == pytest.approx(12.0)
