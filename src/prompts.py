"""
One prompt for all backends to do model comparison.
"""

from __future__ import annotations

import re

# Part of the response cache key: change prompt_version if prompt wording changes, so a
# prompt edit invalidates every answer produced by the old one.
PROMPT_VERSION = "v1"

# The exact sentence a model must emit when the sources do not answer the question
NOT_FOUND = "The provided sources do not answer this question."

# Rules 3 and 4 are the only ones that differ by citation mechanism, so they are
# swapped in rather than duplicating the whole prompt. Everything a model
# comparison is meant to hold constant stays in the template.
_SYSTEM_TEMPLATE = f"""You answer questions about compliance and security policy documents.

Rules:
1. Answer only from the sources given to you. You have no other knowledge of this organisation.
2. If the sources do not contain the answer, reply with exactly this sentence and nothing else: "{NOT_FOUND}"
   Do this even when you could guess, and even when the sources are about a closely related topic.
   A wrong answer is worse than no answer.
{{cite_rules}}
5. Quote specific values -- numbers, durations, role names -- exactly as they
   appear. Do not round, convert or paraphrase them.
6. Be brief. Two or three sentences is usually enough.
"""

_CITE_PROMPT = """3. Cite every claim with the source number it came from, in square brackets, at the end of the sentence it supports.
   Example: "Passwords must be at least 12 characters [2]."
4. Cite more than one source where more than one supports the claim: [1][3]"""

# Native mode sends each chunk as its own document block and the API reports
# which spans were used, so asking for [n] markers would add unparsed noise to
# the answer and confound the comparison with prompt mode.
_CITE_NATIVE = """3. Do not write source numbers or square brackets. Your use of each document is
   recorded automatically.
4. Quote the exact sentence you are relying on, so the quoted span is precise."""


def system_prompt(cite_mode: str = "prompt") -> str:
    """The system prompt for one citation mechanism."""
    if cite_mode not in ("native", "prompt"):
        raise ValueError(f"cite_mode must be 'native' or 'prompt', got {cite_mode!r}")
    return _SYSTEM_TEMPLATE.format(
        cite_rules=_CITE_PROMPT if cite_mode == "prompt" else _CITE_NATIVE
    )


# The [n] variant, for backends that have no native mechanism.
SYSTEM = system_prompt("prompt")


def format_sources(texts: list[str], labels: list[str]) -> str:
    """Number the retrieved chunks for the prompt.
    The model cites [1], [2] rather than a chunk id like 'Access_Control_Policy_pdf:0007'. 
    """
    parts = []
    for i, (text, label) in enumerate(zip(texts, labels), start=1):
        parts.append(f"[{i}] ({label})\n{text}")
    return "\n\n".join(parts)


def build_user_prompt(question: str, texts: list[str], labels: list[str]) -> str:
    return (
        f"Sources:\n\n{format_sources(texts, labels)}\n\n"
        f"Question: {question}"
    )


_CITE = re.compile(r"\[([\d\s,]+)\]")


def parse_citations(text: str, n_sources: int) -> list[int]:
    """Pull [1] / [2][3] / [1, 2] markers out of an answer.

    Returns 0-based indices into the source list in order of first appearance.
    Numbers outside the range are dropped.
    """
    seen: list[int] = []
    for group in _CITE.findall(text):
        for part in group.split(","):
            part = part.strip()
            if not part.isdigit():
                continue
            idx = int(part) - 1
            if 0 <= idx < n_sources and idx not in seen:
                seen.append(idx)
    return seen


def _normalise(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


def is_abstention(text: str) -> bool:
    """True when the model used the refusal sentence."""
    return _normalise(NOT_FOUND) in _normalise(text)


def strip_citations(text: str) -> str:
    """The answer without [n] markers, for display or for scoring text only."""
    return re.sub(r"\s*" + _CITE.pattern, "", text).strip()