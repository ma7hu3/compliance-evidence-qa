"""
Retrieval
Embedding model: BAAI/bge-small-en-v1.5 (MIT, 384 dims, 512-token limit).
- CPU by default; EMBED_MODEL and EMBED_DEVICE override
- MIT licence

Embeds chunks once, scores a question by cosine similarity, re-ranks with MMR.

Long chunks are split into windows for embedding only, because bge truncates at
512 tokens and some spreadsheet rows run longer. 
A window hit returns its parent chunk, so search sees
every clause and the model still receives whole context.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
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

TOP_K = 5  
FETCH_K = 10 
MMR_LAMBDA = 1.0 
GRANULARITY = "chunk"  
NEIGHBOUR_SPAN = 1

CACHE_DIR = Path("cache")
CHUNK_CACHE_DIR = CACHE_DIR / "windows"
BATCH_SIZE = 64
EMBED_DIM = 384

_MODEL: SentenceTransformer | None = None

@dataclass(frozen=True)
class Retrieved:

    chunk: Chunk
    text: str
    score: float

    def citation(self) -> str:
        return self.chunk.citation()


def get_model() -> SentenceTransformer:
    """Load the embedding model"""
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(model_name(), device=device())
    return _MODEL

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

def _text_key(text: str) -> str:
    """Cache key for one window. Keyed on the text and the model that embedded it"""
    h = hashlib.sha256()
    h.update(model_name().encode())
    h.update(b"\x00")
    h.update(text.encode())
    return h.hexdigest()[:24]


def embed_texts(texts: list[str], use_cache: bool = True) -> np.ndarray:
    """Return L2-normalised embeddings, one row per text, cached per window.
    Keyed per window rather than per document-set. A subset is a total cache hit and
    adding one document to a corpus costs only that document.
    """
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)

    vectors = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    misses: list[int] = []

    if use_cache:
        for i, t in enumerate(texts):
            path = CHUNK_CACHE_DIR / f"{_text_key(t)}.npy"
            try:
                v = np.load(path)
            except (OSError, ValueError):
                misses.append(i)
                continue
            if v.shape == (EMBED_DIM,):
                vectors[i] = v
            else:
                misses.append(i)
    else:
        misses = list(range(len(texts)))

    if misses:
        fresh = (
            get_model().encode(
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
                    np.save(CHUNK_CACHE_DIR / f"{_text_key(texts[i])}.npy", fresh[row])
                except OSError:
                    logger.warning("Could not cache embedding for window %d", i)

    return vectors

def embed_query(question: str) -> np.ndarray:
    """Embed a question with bge query prefix"""
    return (get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True, convert_to_numpy=True)
    .astype(np.float32)
    )

def embed_queries(questions: list[str]) -> np.ndarray:
    """Embed many questions in one forward pass."""
    if not questions:
        return np.zeros((0, get_model().get_embedding_dimension()), dtype=np.float32)
    return (get_model().encode([QUERY_PREFIX + q for q in questions],
                               normalize_embeddings=True, convert_to_numpy=True,
                               batch_size=32)
    .astype(np.float32)
    )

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

    def __init__(self, chunks: list[Chunk], use_cache: bool = True):
        self.chunks = chunks
        self.window_texts, self.window_owner, self.window_pos = _build_windows(chunks)
        self.vectors = embed_texts(self.window_texts, use_cache=use_cache)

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

    def search(
        self,
        question: str,
        k: int = TOP_K,
        fetch_k: int = FETCH_K,
        mmr_lambda: float = MMR_LAMBDA,
        granularity: str = GRANULARITY,
    ) -> list[Retrieved]:
        """Return up to k hits, MMR-reranked, at most one per chunk.
        The score returned is similarity to the question.
        """
        if self.n_windows == 0:
            return []
        return self._rank(embed_query(question), k, fetch_k, mmr_lambda, granularity)

    def search_many(
        self,
        questions: list[str],
        k: int = TOP_K,
        fetch_k: int = FETCH_K,
        mmr_lambda: float = MMR_LAMBDA,
        granularity: str = GRANULARITY,
    ) -> list[list[Retrieved]]:
        """Retrieve for many questions, embedding them all in one pass.

        Results are identical to calling search() per question; only the
        embedding is batched.
        """
        if self.n_windows == 0:
            return [[] for _ in questions]
        vecs = embed_queries(questions)
        return [self._rank(v, k, fetch_k, mmr_lambda, granularity) for v in vecs]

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

