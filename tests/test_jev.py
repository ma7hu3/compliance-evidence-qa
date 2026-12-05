"""Jev request building and the disk cache, with fake clients (no network)."""

from __future__ import annotations

import pytest
from typesafe_sdk import SystemOneResponse

import src.jev
from src.chunks import Chunk
from src.jev import build_requests, jev_scores


def _chunk(text: str) -> Chunk:
    return Chunk(f"f_pdf:{text[:8]}", text, "f.pdf", "pdf", "prose", 0, {"page": 1})


class FakeClient:
    """Answers each Noul with the next probability in `probs`, as a real SDK response."""

    def __init__(self, probs):
        self.probs = probs
        self.calls = 0

    def system_one(self, state, questions, *, model=None, **kw):
        self.calls += 1
        answers = {qid: {"type": "noul", "noul": p} for qid, p in zip(questions, self.probs)}
        return SystemOneResponse.model_validate(
            {"model": model, "usage": {"input_tokens": 1000, "output_tokens": 2}, "answers": answers})


class FailingClient:
    def system_one(self, *a, **kw):
        raise RuntimeError("HTTP 500")


def test_payload_shape():
    [req] = build_requests("How long?", [_chunk("a"), _chunk("b")])
    assert req["model"] == "jev-1.14.0"
    assert req["state"] == {"question": "How long?"}
    assert list(req["questions"]) == ["p0", "p1"]
    assert "Passage (f.pdf, p. 1):\na" in req["questions"]["p0"]["instructions"]
    assert req["questions"]["p0"]["criteria"]["true"] == src.jev.CRITERIA_TRUE


def test_large_pool_splits_in_two():
    reqs = build_requests("q", [_chunk("x" * 5_000) for _ in range(50)])
    assert len(reqs) == 2 and sum(len(r["questions"]) for r in reqs) == 50


def test_cached_response_is_replayed(tmp_path, monkeypatch):
    monkeypatch.setattr(src.jev, "CACHE_DIR", tmp_path)
    fake = FakeClient(probs=[0.9, 0.1])
    assert jev_scores("q", [_chunk("a"), _chunk("b")], client=fake) == [0.9, 0.1]
    assert jev_scores("q", [_chunk("a"), _chunk("b")], client=FailingClient()) == [0.9, 0.1]
    assert fake.calls == 1


def test_api_error_raises_and_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(src.jev, "CACHE_DIR", tmp_path)
    with pytest.raises(RuntimeError):
        jev_scores("q", [_chunk("a")], client=FailingClient())
    assert not list(tmp_path.iterdir())


def test_cost_counts_input_tokens_only(tmp_path, monkeypatch):
    monkeypatch.setattr(src.jev, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(src.jev, "stats", {"requests": 0, "cache_hits": 0, "cost_usd": 0.0})
    jev_scores("q", [_chunk("a")], client=FakeClient([0.5]))
    assert src.jev.stats["cost_usd"] == pytest.approx(1000 * 0.042 / 1e6)


def test_incomplete_response_raises_and_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(src.jev, "CACHE_DIR", tmp_path)
    # Two passages, one answer back: the response must not be cached.
    with pytest.raises(RuntimeError):
        jev_scores("q", [_chunk("a"), _chunk("b")], client=FakeClient(probs=[0.9]))
    assert not list(tmp_path.iterdir())
