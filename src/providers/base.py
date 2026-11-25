"""Shared types and helpers for the model backends: Citation, Answer, the
Provider protocol, the response cache and a call timer.

A Citation carries the real Chunk, so every answer traces back to a page, section or cell.
Answer.cite_mode records which mechanism ran.
quoted_text is filled in for Anthropic. A local model can only write [n] markers and leaves quoted_text as None.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

from src.chunks import Chunk
from src.prompts import PROMPT_VERSION
from src.retrieval import Retrieved
from src.usage import Usage

logger = logging.getLogger(__name__)

CACHE_DIR = Path("cache") / "responses"


@dataclass(frozen=True)
class Citation:
    """One source the answer actually used.

    quoted_text is the span of what the provider says was used. Anthropic's Citations API returns it.
    A local model cannot know, hence it stays None.
    """

    chunk: Chunk
    quoted_text: str | None = None

    def citation(self) -> str:
        return f"{self.chunk.source_file} - {self.chunk.citation()}"


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]
    abstained: bool
    usage: Usage
    cite_mode: str


class Provider(Protocol):
    """prompt in, answer + citations out."""

    name: str
    model: str
    cite_mode: str

    def answer(self, question: str, retrieved: list[Retrieved]) -> Answer: ...


def source_labels(retrieved: list[Retrieved]) -> list[str]:
    """Human-readable label per source, shown to the model."""
    return [f"{r.chunk.source_file}, {r.chunk.citation()}" for r in retrieved]


def cache_key(
    provider: str,
    model: str,
    cite_mode: str,
    question: str,
    retrieved: list[Retrieved],
) -> str:
    """Fingerprint the whole request.

    Chunk text + PROMPT_VERSION is included instead of just chunk ids to prevent serving a
    cached answer for text that no longer exists.
    """
    h = hashlib.sha256()
    for part in (provider, model, cite_mode, PROMPT_VERSION, question):
        h.update(part.encode())
        h.update(b"\x00")
    for r in retrieved:
        h.update(r.chunk.chunk_id.encode())
        h.update(r.text.encode())
        h.update(b"\x00")
    return h.hexdigest()[:20]


def cache_load(key: str, retrieved: list[Retrieved]) -> Answer | None:
    """Rebuild a cached Answer and re-attach live Chunk objects.
    Only store source indices and not chunks. The chunk list is part of the
    cache key, so index i is always the same chunk it was when written.
    """
    path = CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        cites = [
            Citation(chunk=retrieved[c["i"]].chunk, quoted_text=c.get("quoted"))
            for c in d["citations"]
            if 0 <= c["i"] < len(retrieved)
        ]
        u = d["usage"]
        return Answer(
            text=d["text"],
            citations=cites,
            abstained=d["abstained"],
            cite_mode=d["cite_mode"],
            usage=Usage(
                provider=u["provider"],
                model=u["model"],
                input_tokens=u["input_tokens"],
                output_tokens=u["output_tokens"],
                cost_usd=0.0,      
                latency_s=0.0,
                source="cache",
            ),
        )
    except (OSError, ValueError, KeyError, IndexError):
        # A corrupt or stale cache entry should cost a call, not a crash.
        # TypeError is deliberately not caught: here it means this function no
        # longer matches the Answer/Usage constructors, and a silent cache that
        # never hits is far more expensive than a loud failure.
        logger.warning("Ignoring unreadable cache entry %s", key)
        return None


def cache_save(key: str, answer: Answer, retrieved: list[Retrieved]) -> None:
    index_of = {id(r.chunk): i for i, r in enumerate(retrieved)}
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "text": answer.text,
            "abstained": answer.abstained,
            "cite_mode": answer.cite_mode,
            "citations": [
                {"i": index_of.get(id(c.chunk), -1), "quoted": c.quoted_text}
                for c in answer.citations
            ],
            "usage": answer.usage.to_dict(),
        }
        (CACHE_DIR / f"{key}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    except (OSError, TypeError, ValueError):
        # Failing to write the cache costs money later, never correctness now,
        # so the run continues -- but it says so, because a cache that silently
        # never writes looks identical to one that never hits.
        logger.warning("Could not write cache entry %s", key, exc_info=True)


class Timer:
    """Wall-clock for one call, for the latency figures in the usage log."""

    def __enter__(self) -> Self:
        self.t0 = time.time()
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = time.time() - self.t0