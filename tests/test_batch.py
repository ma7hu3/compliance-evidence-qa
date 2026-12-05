"""answer_batch passes the retrieval setup through (no model, no index)."""

from __future__ import annotations

from src.batch import answer_batch
from src.providers.base import Answer
from src.usage import ZERO


class FakeIndex:
    def __init__(self):
        self.kwargs = None

    def search_many(self, questions, **kwargs):
        self.kwargs = kwargs
        return [[] for _ in questions]


class FakeProvider:
    name, model, cite_mode = "fake", "fake", "prompt"

    def answer(self, question, hits):
        return Answer("The provided sources do not answer this question.", [], True, ZERO, "prompt")


def test_answer_batch_passes_setup_to_retrieval():
    idx = FakeIndex()
    answer_batch(idx, ["q1", "q2"], FakeProvider(), retriever="hybrid", rerank="jev")
    assert (idx.kwargs["retriever"], idx.kwargs["rerank"]) == ("hybrid", "jev")


def test_answer_batch_default_setup_is_unchanged():
    idx = FakeIndex()
    answer_batch(idx, ["q1"], FakeProvider())
    assert (idx.kwargs["retriever"], idx.kwargs["rerank"]) == (None, None)
