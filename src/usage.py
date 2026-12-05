"""Token and cost accounting.
Every model call is appended to logs/usage.jsonl; summarise() totals it.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LOG_PATH = Path("logs") / "usage.jsonl"

# USD per million tokens, (input, output). As of Anthropic's pricing page on 2026-09-15.

PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-opus-5": (5.0, 25.0),
    # Added 2026-11-21. Haiku 5.5's rate is for prompts up to 100K tokens.
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
}

# Added 2026-12-04 from the claude-api skill (pricing cached 2026-11-03).
# Haiku 5.5 has two rate cards, chosen by prompt length: a prompt over the
# threshold is billed entirely at the higher card. (threshold, input, output).
LONG_PROMPT: dict[str, tuple[int, float, float]] = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
}
# Multiples of the input rate. 5-minute cache writes cost 1.25x on every model;
# reads 0.1x, except where listed.
CACHE_WRITE = 1.25
CACHE_READ: dict[str, float] = {"claude-opus-5-5": 0.05, "claude-sonnet-5-5": 0.05}


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float:
    """Cost of one call. The prompt length that picks the rate card counts
    fresh, cache-written and cache-read input tokens alike."""
    if model not in PRICES:
        logger.warning(
            "No price for %r; logging this call as $0.00. "
            "Add it to PRICES in src/usage.py to restore cost tracking.",
            model,
        )
        return 0.0
    in_rate, out_rate = PRICES[model]
    prompt = input_tokens + cache_write_tokens + cache_read_tokens
    if model in LONG_PROMPT and prompt > LONG_PROMPT[model][0]:
        _, in_rate, out_rate = LONG_PROMPT[model]
    read = CACHE_READ.get(model, 0.1)
    return (
        input_tokens * in_rate
        + cache_write_tokens * in_rate * CACHE_WRITE
        + cache_read_tokens * in_rate * read
        + output_tokens * out_rate
    ) / 1_000_000


@dataclass(frozen=True)
class Usage:
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    source: str  # "api" | "cache" | "skipped"
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

ZERO = Usage("none", "none", 0, 0, 0.0, 0.0, "skipped")

def log(usage: Usage, question: str, n_sources: int, abstained: bool) -> None:
    """Append one line to logs/usage.jsonl."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = usage.to_dict() | {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "question": question[:200],
            "n_sources": n_sources,
            "abstained": abstained,
        }
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except (OSError, TypeError, ValueError):
        logger.exception("Failed to write usage log")


def summarise(path: Path = LOG_PATH, provider: str | None = None) -> dict:
    """Totals from the usage log, optionally for one provider only.

    Skipped runs are logged with provider "none", so they are counted only in
    the unfiltered view.
    """
    if not path.exists():
        return {"calls": 0}

    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if provider is not None:
        rows = [r for r in rows if r.get("provider") == provider]
    if not rows:
        return {"calls": 0}

    billed = [r for r in rows if r.get("source") == "api"]
    cached = [r for r in rows if r.get("source") == "cache"]
    skipped = [r for r in rows if r.get("source") == "skipped"]

    # Only runs that wanted an answer from a provider can hit or miss the cache.
    # Skipped runs never asked, so they are excluded from the denominator
    # entirely rather than counted as free (which would read as a hit).
    asked = len(billed) + len(cached)

    lat = sorted(r["latency_s"] for r in billed) or [0.0]
    return {
        "calls": len(rows),
        "billed_calls": len(billed),
        "skipped_calls": len(skipped),
        "cache_hit_rate": round(len(cached) / asked, 3) if asked else None,
        "input_tokens": sum(r["input_tokens"] for r in billed),
        "output_tokens": sum(r["output_tokens"] for r in billed),
        "total_usd": round(sum(r["cost_usd"] for r in billed), 4),
        "median_latency_s": round(lat[len(lat) // 2], 2),
        "abstention_rate": round(sum(bool(r.get("abstained")) for r in rows) / len(rows), 3),
    }