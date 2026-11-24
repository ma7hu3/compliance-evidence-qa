"""Ollama request shape, checked against a fake HTTP call (no Ollama needed)."""

from __future__ import annotations

import io
import json

from src.providers import ollama_provider
from src.providers.ollama_provider import OllamaProvider


def test_output_limit_leaves_room_for_thinking_before_the_answer(monkeypatch):
    # qwen3 thinks before it answers and the thinking counts toward num_predict.
    # At 1024 it once used the whole budget thinking and returned an empty answer.
    sent = {}

    def fake_urlopen(req, timeout):
        sent.update(json.loads(req.data))
        return io.BytesIO(json.dumps({"message": {"content": "ok"}}).encode())

    monkeypatch.setattr(ollama_provider.urllib.request, "urlopen", fake_urlopen)
    OllamaProvider(model="qwen3:8b", use_cache=False)._chat("question")

    assert sent["options"]["num_predict"] >= 4096
