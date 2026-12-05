"""Second-stage rerankers: score each (question, passage) pair, higher is better.

bge -- BAAI/bge-reranker-base, a local cross-encoder. RERANK_MODEL
       overrides it, e.g. with a copy saved under models/ for offline use.
       It runs on EMBED_DEVICE (CPU by default); RERANK_DEVICE=cuda moves only
       the reranker to a GPU, its slowest step, and leaves embeddings as they are.
jev -- TypeSafe's Jev, a paid API; see src/jev.py. Imported only when used.
"""

from __future__ import annotations

import os

from src.chunks import Chunk
from src.retrieval import device

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
MAX_LENGTH = 512

_CROSS: dict = {}
# Pairs longer than MAX_LENGTH lose their tail; counted and reported, not worked around.
stats = {"pairs": 0, "truncated_pairs": 0}


def rerank_model() -> str:
    """Read at call time, like EMBED_MODEL, so a .env loaded later still applies."""
    return os.environ.get("RERANK_MODEL", DEFAULT_RERANK_MODEL)


def score(name: str, question: str, chunks: list[Chunk]) -> list[float]:
    """One score per chunk, in chunk order."""
    if name == "bge":
        return bge_scores(question, chunks)
    if name == "jev":
        from src.jev import jev_scores

        return jev_scores(question, chunks)
    raise ValueError(f"Unknown reranker {name!r}")


def bge_scores(question: str, chunks: list[Chunk]) -> list[float]:
    if not chunks:
        return []
    from sentence_transformers import CrossEncoder

    name = rerank_model()
    if name not in _CROSS:
        _CROSS[name] = CrossEncoder(name, device=os.environ.get("RERANK_DEVICE") or device(),
                                    max_length=MAX_LENGTH)
    model = _CROSS[name]
    texts = [c.text for c in chunks]
    lengths = [len(ids) for ids in model.tokenizer([question] * len(texts), texts)["input_ids"]]
    stats["pairs"] += len(texts)
    stats["truncated_pairs"] += sum(n > MAX_LENGTH for n in lengths)
    scores = model.predict([(question, t) for t in texts], batch_size=16, show_progress_bar=False)
    return [float(s) for s in scores]
