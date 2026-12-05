"""Retrieval: embedding model per index, checked with fake models (no downloads)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

import src.rerankers
import src.retrieval
from src.chunks import Chunk
from src.retrieval import DocumentIndex, _text_key, embed_query, embed_texts, rerank_order, rrf


class FakeModel:
    """Deterministic unit vectors from a hash of the text."""

    def __init__(self, dim: int):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            return self._vec(texts)
        return np.stack([self._vec(t) for t in texts])

    def get_embedding_dimension(self) -> int:
        return self.dim


def _chunk(text: str) -> Chunk:
    return Chunk(f"f_pdf:{text[:12]}", text, "f.pdf", "pdf", "prose", 0, {"page": 1})


@pytest.fixture
def fake_models(monkeypatch, tmp_path):
    monkeypatch.setattr(src.retrieval, "_MODELS", {"fake-768": FakeModel(768), "fake-384": FakeModel(384)})
    monkeypatch.setattr(src.retrieval, "CHUNK_CACHE_DIR", tmp_path)


def test_768_dim_model_builds_index(fake_models):
    idx = DocumentIndex([_chunk("a"), _chunk("b")], embed_model="fake-768")
    assert idx.vectors.shape == (2, 768)
    assert len(idx.search("a", k=2)) == 2


def test_cache_rejects_wrong_size_vector(fake_models, tmp_path):
    np.save(tmp_path / f"{_text_key('a', 'fake-768')}.npy", np.ones(384, dtype=np.float32))
    v = embed_texts(["a"], model="fake-768")
    assert v.shape == (1, 768)
    assert np.isclose(np.linalg.norm(v[0]), 1.0)


def test_same_text_different_models_different_keys():
    assert _text_key("a", "fake-384") != _text_key("a", "fake-768")


def test_rrf_both_lists_beats_one():
    fused = [i for i, _ in rrf([[1, 2], [3, 1]])]
    assert fused[0] == 1


def test_rrf_ties_are_deterministic():
    assert rrf([[5], [7]]) == rrf([[5], [7]])
    assert [i for i, _ in rrf([[5], [7]])] == [5, 7]


def test_rerank_order_by_score_then_first_stage_rank():
    assert rerank_order([0.2, 0.9, 0.9, 0.1]) == [1, 2, 0, 3]


def test_bm25_finds_exact_control_id(fake_models):
    idx = DocumentIndex([_chunk("audit logs"), _chunk("AC-2(3) disable accounts"), _chunk("session lock")],
                        embed_model="fake-384")
    assert idx.search("AC-2(3)", retriever="bm25", k=1)[0].chunk.text.startswith("AC-2(3)")


def test_default_search_is_todays_path(fake_models):
    idx = DocumentIndex([_chunk(t) for t in "abcdefghij"], embed_model="fake-384")
    default = [h.chunk for h in idx.search("c")]
    assert default == [h.chunk for h in idx.search("c", retriever="dense", rerank=None)]
    assert default == [h.chunk for h in idx._rank(embed_query("c", model="fake-384"), 8, 10, 1.0, "chunk")]


def test_small_corpus_with_reranker(fake_models, monkeypatch):
    monkeypatch.setattr(src.rerankers, "score", lambda name, q, chunks: [float(i) for i in range(len(chunks))])
    idx = DocumentIndex([_chunk("a"), _chunk("b"), _chunk("c")], embed_model="fake-384")
    hits = idx.search("a", retriever="hybrid", rerank="bge", k=8)
    assert len(hits) == 3 and len({h.chunk.chunk_id for h in hits}) == 3
    assert hits[0].score == 2.0


def test_search_many_matches_search_for_hybrid(fake_models):
    idx = DocumentIndex([_chunk(t) for t in "abcde"], embed_model="fake-384")
    assert [[h.chunk for h in hs] for hs in idx.search_many(["a", "d"], retriever="hybrid")] ==            [[h.chunk for h in idx.search(q, retriever="hybrid")] for q in ("a", "d")]
