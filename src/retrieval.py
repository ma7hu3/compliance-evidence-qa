"""
Retrieval
Embedding model: BAAI/bge-small-en-v1.5 (MIT, 512-token limit) by default.
- CPU by default; EMBED_MODEL and EMBED_DEVICE override
- An index can name its own model; the vector size comes from the model

Embeds chunks once, scores a question by cosine similarity, re-ranks with MMR.
Other first stages: BM25, and a hybrid that fuses the two by reciprocal rank.
Any first stage can be followed by a reranker (src/rerankers.py) over its top 50.

Long chunks are split into windows for embedding only, because bge truncates at
512 tokens and some spreadsheet rows run longer. 
A window hit returns its parent chunk, so search sees
every clause and the model still receives whole context.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.chunks import Chunk, split_text

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_DEVICE = "cpu"

def model_name() -> str:
    """Read at call time so a .env loaded by the entry point is still picked up."""
    return os.environ.get("EMBED_MODEL", DEFAULT_MODEL_NAME)

def device() -> str:
    return os.environ.get("EMBED_DEVICE", DEFAULT_DEVICE)

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

WINDOW_CHARS = 1200  
WINDOW_OVERLAP = 100 

TOP_K = 8
FETCH_K = 10 
MMR_LAMBDA = 1.0 
GRANULARITY = "chunk"  
NEIGHBOUR_SPAN = 1

RETRIEVERS = ("dense", "bm25", "hybrid")
RERANKERS = ("bge", "jev")
DEFAULT_RETRIEVER = "dense"
DEFAULT_RERANK: str | None = None
RRF_C = 60
FUSION_DEPTH = 50  # each list's top N goes into the fusion
RERANK_POOL = 50  # first-stage passages a reranker sees

CACHE_DIR = Path("cache")
CHUNK_CACHE_DIR = CACHE_DIR / "windows"
BATCH_SIZE = 64

_MODELS: dict[str, SentenceTransformer] = {}

@dataclass(frozen=True)
class Retrieved:

    chunk: Chunk
    text: str
    score: float

    def citation(self) -> str:
        return self.chunk.citation()


def get_model(name: str | None = None) -> SentenceTransformer:
    """Load an embedding model once per name; None means model_name()."""
    name = name or model_name()
    if name not in _MODELS:
        _MODELS[name] = SentenceTransformer(name, device=device())
    return _MODELS[name]


def embedding_dim(name: str | None = None) -> int:
    return get_model(name).get_embedding_dimension()

def _build_windows(chunks: list[Chunk]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Split chunk for embedding
    Returns the window texts, an array mapping each window to its chunk index,
    and each window's position within its own chunk.
    """
    texts: list[str] = []
    owner: list[int] = []
    position: list[int] = []
    for ci, chunk in enumerate(chunks):
        windows = split_text(chunk.text, WINDOW_CHARS, WINDOW_OVERLAP) or [chunk.text]
        for wi, w in enumerate(windows):
            texts.append(w)
            owner.append(ci)
            position.append(wi)
    return texts, np.array(owner, dtype=np.int32), np.array(position, dtype=np.int32)

def _text_key(text: str, model: str) -> str:
    """Cache key for one window. Keyed on the text and the model that embedded it"""
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(b"\x00")
    h.update(text.encode())
    return h.hexdigest()[:24]


def embed_texts(texts: list[str], use_cache: bool = True, model: str | None = None) -> np.ndarray:
    """Return L2-normalised embeddings, one row per text, cached per window.
    Keyed per window rather than per document-set. A subset is a total cache hit and
    adding one document to a corpus costs only that document.
    """
    model = model or model_name()
    dim = embedding_dim(model)
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)

    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    misses: list[int] = []

    if use_cache:
        for i, t in enumerate(texts):
            path = CHUNK_CACHE_DIR / f"{_text_key(t, model)}.npy"
            try:
                v = np.load(path)
            except (OSError, ValueError):
                misses.append(i)
                continue
            if v.shape == (dim,):
                vectors[i] = v
            else:
                misses.append(i)
    else:
        misses = list(range(len(texts)))

    if misses:
        fresh = (
            get_model(model).encode(
                [texts[i] for i in misses],
                batch_size=BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
        )
        for row, i in enumerate(misses):
            vectors[i] = fresh[row]

        if use_cache:
            CHUNK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            for row, i in enumerate(misses):
                # A failed cache write costs time later, never correctness now.
                try:
                    np.save(CHUNK_CACHE_DIR / f"{_text_key(texts[i], model)}.npy", fresh[row])
                except OSError:
                    logger.warning("Could not cache embedding for window %d", i)

    return vectors

def embed_query(question: str, model: str | None = None) -> np.ndarray:
    """Embed a question with bge query prefix"""
    return (get_model(model).encode(QUERY_PREFIX + question, normalize_embeddings=True, convert_to_numpy=True)
    .astype(np.float32)
    )

def embed_queries(questions: list[str], model: str | None = None) -> np.ndarray:
    """Embed many questions in one forward pass."""
    if not questions:
        return np.zeros((0, embedding_dim(model)), dtype=np.float32)
    return (get_model(model).encode([QUERY_PREFIX + q for q in questions],
                               normalize_embeddings=True, convert_to_numpy=True,
                               batch_size=32)
    .astype(np.float32)
    )

def bm25_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(rankings: list[list[int]], c: int = RRF_C) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score = sum of 1 / (c + rank), rank from 1.
    Ties go to the better best rank in any list, then to the lower item id."""
    score: dict[int, float] = {}
    best: dict[int, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + 1.0 / (c + rank)
            best[item] = min(best.get(item, rank), rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], best[kv[0]], kv[0]))


def rerank_order(scores: list[float]) -> list[int]:
    """Positions by score, highest first; ties keep first-stage order."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def mmr(
    query_vec:np.ndarray,
    cand_vecs:np.ndarray,
    k: int,
    lambda_mult: float,
) -> list[int]:
    """Maximal Marginal Relevance 
    Return top-k result to prevent redundancy in retrieval.
    Greedy: score every remaining candidate as relevance to the query
    minus similarity to already picked result
    Return positions into cand_vecs
    """

    n = cand_vecs.shape[0]
    if k <=0 or n == 0:
        return []

    sim_to_query = cand_vecs @ query_vec
    sim_between = cand_vecs @ cand_vecs.T

    selected = [int(np.argmax(sim_to_query))]
    while len(selected) < min(k, n):
        best_score, best_i = -np.inf, None
        for i in range(n):
            if i in selected:
                continue
            redundancy = max(sim_between[i][j] for j in  selected)
            score = lambda_mult* sim_to_query[i] - (1 - lambda_mult)* redundancy
            if score > best_score:
                best_score, best_i = score, i
        if best_i is None:
            break
        selected.append(best_i)
    return selected

class DocumentIndex:
    """Chunks, the embedding windows and search over them."""

    def __init__(self, chunks: list[Chunk], use_cache: bool = True, embed_model: str | None = None):
        self.chunks = chunks
        self.embed_model = embed_model or model_name()
        self.window_texts, self.window_owner, self.window_pos = _build_windows(chunks)
        self.vectors = embed_texts(self.window_texts, use_cache=use_cache, model=self.embed_model)
        self._bm25: BM25Okapi | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def n_windows(self) -> int:
        return len(self.window_texts)

    def _text_for(self, window_idx: int, granularity: str) -> str:
        """Pick how much text a matching window returns.
        "chunk" returns the whole parent, "window" just the match,
        "neighbours" the match plus the NEIGHBOUR_SPAN windows either side of
        it within the same chunk."""
        chunk_idx = int(self.window_owner[window_idx])
        if granularity == "chunk":
            return self.chunks[chunk_idx].text
        if granularity == "window":
            return self.window_texts[window_idx]
        if granularity == "neighbours":
            pos = int(self.window_pos[window_idx])
            same = np.where(self.window_owner == chunk_idx)[0]
            keep = [
                i for i in same if abs(int(self.window_pos[i]) - pos) <= NEIGHBOUR_SPAN
            ]
            return " ".join(self.window_texts[i] for i in sorted(keep))
        raise ValueError(f"Unknown granularity {granularity!r}")

    def ranking(
        self,
        question: str,
        retriever: str,
        n: int,
        query_vec: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """First-stage (chunk index, score), best first, at most one per chunk."""
        if not self.chunks:
            return []
        if retriever == "dense":
            if query_vec is None:
                query_vec = embed_query(question, self.embed_model)
            sims = self.vectors @ query_vec
            out: list[tuple[int, float]] = []
            seen: set[int] = set()
            for w in np.argsort(-sims, kind="stable"):
                c = int(self.window_owner[w])
                if c not in seen:
                    seen.add(c)
                    out.append((c, float(sims[w])))
                    if len(out) >= n:
                        break
            return out
        if retriever == "bm25":
            if self._bm25 is None:
                self._bm25 = BM25Okapi([bm25_tokens(c.text) for c in self.chunks])
            scores = self._bm25.get_scores(bm25_tokens(question))
            order = sorted(range(len(self.chunks)), key=lambda i: (-scores[i], i))[:n]
            return [(i, float(scores[i])) for i in order]
        if retriever == "hybrid":
            lists = [[c for c, _ in self.ranking(question, r, FUSION_DEPTH, query_vec)]
                     for r in ("dense", "bm25")]
            return rrf(lists)[:n]
        raise ValueError(f"Unknown retriever {retriever!r}")

    def _staged(
        self,
        question: str,
        k: int,
        retriever: str,
        rerank: str | None,
        query_vec: np.ndarray | None = None,
    ) -> list[Retrieved]:
        """A first stage, then optionally a reranker over its top RERANK_POOL."""
        pool = self.ranking(question, retriever, RERANK_POOL if rerank else k, query_vec)
        if rerank:
            from src import rerankers

            scores = rerankers.score(rerank, question, [self.chunks[c] for c, _ in pool])
            pool = [(pool[i][0], float(scores[i])) for i in rerank_order(scores)]
        return [Retrieved(self.chunks[c], self.chunks[c].text, s) for c, s in pool[:k]]

    @staticmethod
    def _setup(retriever: str | None, rerank: str | None) -> tuple[str, str | None]:
        retriever = retriever or DEFAULT_RETRIEVER
        rerank = rerank if rerank is not None else DEFAULT_RERANK
        if retriever not in RETRIEVERS:
            raise ValueError(f"Unknown retriever {retriever!r}")
        if rerank is not None and rerank not in RERANKERS:
            raise ValueError(f"Unknown reranker {rerank!r}")
        return retriever, rerank

    def search(
        self,
        question: str,
        k: int = TOP_K,
        fetch_k: int = FETCH_K,
        mmr_lambda: float = MMR_LAMBDA,
        granularity: str = GRANULARITY,
        retriever: str | None = None,
        rerank: str | None = None,
    ) -> list[Retrieved]:
        """Return up to k hits, at most one per chunk.
        Dense with no reranker is MMR over the top fetch_k windows, and the score is
        similarity to the question. Other setups return whole chunks, scored by
        the reranker, or else by the first stage.
        """
        retriever, rerank = self._setup(retriever, rerank)
        if self.n_windows == 0:
            return []
        if retriever == "dense" and not rerank:
            return self._rank(embed_query(question, self.embed_model), k, fetch_k, mmr_lambda, granularity)
        return self._staged(question, k, retriever, rerank)

    def search_many(
        self,
        questions: list[str],
        k: int = TOP_K,
        fetch_k: int = FETCH_K,
        mmr_lambda: float = MMR_LAMBDA,
        granularity: str = GRANULARITY,
        retriever: str | None = None,
        rerank: str | None = None,
    ) -> list[list[Retrieved]]:
        """Retrieve for many questions, embedding them all in one pass.

        Results are identical to calling search() per question; only the
        embedding is batched.
        """
        retriever, rerank = self._setup(retriever, rerank)
        if self.n_windows == 0:
            return [[] for _ in questions]
        if retriever == "bm25":
            return [self._staged(q, k, retriever, rerank) for q in questions]
        vecs = embed_queries(questions, self.embed_model)
        if retriever == "dense" and not rerank:
            return [self._rank(v, k, fetch_k, mmr_lambda, granularity) for v in vecs]
        return [self._staged(q, k, retriever, rerank, v) for q, v in zip(questions, vecs)]

    def _rank(
        self,
        query_vec: np.ndarray,
        k: int,
        fetch_k: int,
        mmr_lambda: float,
        granularity: str,
    ) -> list[Retrieved]:
        """Everything after the query embedding. Shared by search and search_many."""
        sims = self.vectors @ query_vec

        fetch_k = min(fetch_k, self.n_windows)
        top_idx = np.argsort(-sims)[:fetch_k]
        order = mmr(query_vec, self.vectors[top_idx], fetch_k, mmr_lambda)

        results: list[Retrieved] = []
        seen: set[int] = set()
        for i in order:
            w = int(top_idx[i])
            chunk_idx = int(self.window_owner[w])
            if chunk_idx in seen:
                continue
            seen.add(chunk_idx)
            results.append(
                Retrieved(
                    chunk=self.chunks[chunk_idx],
                    text=self._text_for(w, granularity),
                    score=float(sims[w]),
                )
            )
            if len(results) >= k:
                break
        return results

