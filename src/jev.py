"""Jev (TypeSafe) as a reranker: the probability that each passage states a
fact needed to answer the question.

All question wording lives here and is frozen: it was written from the
labelling rule ("states the fact, not the topic") before any request saw a
test question, and it is not tuned on results.

One request per question. `state` holds only the question; each passage is
one Noul whose instructions carry that passage, because only that Noul needs
it. Every request payload and its response are kept in cache/jev/, keyed by
the payload, so a run can be replayed without the API. A failed call raises;
it is never read as "not relevant".

Needs `typesafe-sdk` and TYPESAFE_API_KEY, only when it is used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

from src.chunks import Chunk

logger = logging.getLogger(__name__)

JEV_MODEL = "jev-1.14.0"
CACHE_DIR = Path("cache") / "jev"
# Estimated as characters / 4; a margin under the 64k-token request limit.
MAX_REQUEST_TOKENS = 56_000
INPUT_USD_PER_M = 0.042  # output tokens are free (docs.typesafe.ai models page, 2026-12-04)
TIMEOUT_S = 120

INSTRUCTIONS = "Does this passage state a fact needed to answer `question`?\n\nPassage ({source}, {locator}):\n{text}"
CRITERIA_TRUE = "The passage states a requirement, value, control, role or other fact that an answer to `question` needs."
CRITERIA_FALSE = (
    "The passage is on the same topic but does not state a fact the answer needs; "
    "for example, a scope or purpose paragraph, or a control that only names the topic."
)

stats = {"requests": 0, "cache_hits": 0, "cost_usd": 0.0}
_CLIENT = None


def _payload(question: str, chunks: list[Chunk], offset: int) -> dict:
    return {
        "model": JEV_MODEL,
        "state": {"question": question},
        "questions": {
            f"p{offset + i}": {
                "instructions": INSTRUCTIONS.format(source=c.source_file, locator=c.citation(), text=c.text),
                "criteria": {"true": CRITERIA_TRUE, "false": CRITERIA_FALSE},
            }
            for i, c in enumerate(chunks)
        },
    }


def build_requests(question: str, chunks: list[Chunk], offset: int = 0) -> list[dict]:
    """One payload, or contiguous halves while a payload is estimated too big."""
    payload = _payload(question, chunks, offset)
    if len(chunks) > 1 and len(json.dumps(payload)) / 4 > MAX_REQUEST_TOKENS:
        half = len(chunks) // 2
        return build_requests(question, chunks[:half], offset) + build_requests(question, chunks[half:], offset + half)
    return [payload]


def _cache_path(payload: dict) -> Path:
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]
    return CACHE_DIR / f"{key}.json"


def _client():
    global _CLIENT
    if _CLIENT is None:
        from typesafe_sdk import TypeSafeClient

        _CLIENT = TypeSafeClient(model=JEV_MODEL, timeout=TIMEOUT_S)  # reads TYPESAFE_API_KEY
    return _CLIENT


def _ask(payload: dict, client) -> dict:
    """The response as JSON: from the cache, or from the API (then cached)."""
    path = _cache_path(payload)
    if path.exists():
        stats["cache_hits"] += 1
        return json.loads(path.read_text(encoding="utf-8"))["response"]

    from typesafe_sdk import Noul

    questions = {qid: Noul(instructions=q["instructions"], criteria=q["criteria"])
                 for qid, q in payload["questions"].items()}
    resp = (client or _client()).system_one(state=payload["state"], questions=questions, model=payload["model"])
    response = resp.model_dump(mode="json")
    stats["requests"] += 1
    stats["cost_usd"] += (response["usage"].get("input_tokens") or 0) * INPUT_USD_PER_M / 1_000_000
    # Checked before caching: an incomplete response cached once would fail on every replay.
    missing = [qid for qid in payload["questions"]
               if not isinstance((response["answers"].get(qid) or {}).get("noul"), (int, float))]
    if missing:
        raise RuntimeError(f"Jev response has no probability for {len(missing)} passage(s): {missing[:5]}")
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"request": payload, "response": response}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # atomic: a crash mid-write never leaves a broken cache entry
    except OSError:
        logger.warning("Could not cache Jev response %s", path.name, exc_info=True)
    return response


def jev_scores(question: str, chunks: list[Chunk], client=None) -> list[float]:
    """P(true) for each chunk, in chunk order."""
    probs: dict[str, float] = {}
    for payload in build_requests(question, chunks):
        answers = _ask(payload, client)["answers"]
        for qid in payload["questions"]:
            probs[qid] = float(answers[qid]["noul"])  # a missing answer is a KeyError, not a 0
    return [probs[f"p{i}"] for i in range(len(chunks))]
