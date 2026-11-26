"""Scoring for evaluation harness.
- Deterministic metric
- Relevance determined by verbatim snippets and not chunk ids
- Chunk is only relevant if it contains a gold snippet
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from math import comb, sqrt
from pathlib import Path

GOLDEN_SET = Path("eval") / "golden_set.json"

def norm(s:str) -> str:
    """For snippet matching if PDF extraction inserts line breaks mid-sentence"""
    return re.sub(r"\s+", " ", s or "").strip().lower()

@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    answerable: bool
    category: str = "lookup"
    expected_answer: str | None = None
    must_include: list[str] =  field(default_factory=list)
    gold_snippets: list[str] = field(default_factory=list)
    gold_files: list[str] = field(default_factory=list)

def load_golden_set(path: Path=GOLDEN_SET) -> list[GoldenItem]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [GoldenItem(**r) for r in raw]

def is_relevant(chunk_text: str, item:GoldenItem) -> bool:
    """True if the chunk contains any of the question's gold snippets"""
    t = norm(chunk_text)
    return any(norm(s) in t for s in item.gold_snippets)
_QUOTES = str.maketrans("", "", "\"“”")


def norm_answer(s: str) -> str:
    """Like norm(), but drops double quote marks, so an answer that quotes its
    source (not to "require ...") still contains the phrase "not to require"."""
    return norm(s).translate(_QUOTES)


def has_term(term, text: str) -> bool:
    """Prevent formatting failure like 8 vs eight. `text` is norm_answer() output."""
    alts = term if isinstance(term, list) else [term]

    return any(norm_answer(a) in text for a in alts)
def score_retrieval(item: GoldenItem, hit_texts: list[str]) -> dict:
    """How high did retrieved evidence rank?
    - choose k on hit@k and MRR and not precision@k
    """
    if not item.answerable:
        return {}

    flags= [is_relevant(t,item) for t in hit_texts]
    first = next((i for i, f in enumerate(flags) if f), None)
    return {
        "hit": any(flags),
        "mrr": 0.0 if first is None else 1.0/(first+1),
        "rank": None if first is None else first + 1,
        "precision_at_k": sum(flags) / len(flags) if flags else 0.0,
        "n_relevant_retrieved": sum(flags),
    }

def score_generation(item:GoldenItem, answer, hit_texts: list[str]) -> dict:
    """Did the model answer, abstain and cite correctly?"""
    text = norm_answer(answer.text)

    out = {
        "abstained": answer.abstained,
        "abstention_correct": answer.abstained == (not item.answerable),
        "n_citations": len(answer.citations),
    }

    if item.answerable:
        out["answer_correct"] = bool(item.must_include) and all(
            has_term(term, text) for term in item.must_include
        )
        out["missing_terms"] = [t for t in item.must_include if not has_term(t, text)]
        if item.must_include:
            out["parts_found"] = 1 - len(out["missing_terms"]) / len(item.must_include)
        out["ungrounded"] = not answer.abstained and not answer.citations

        cited = [c.chunk.text for c in answer.citations]
        if cited:
            good = [is_relevant(t, item) for t in cited]
            out["citation_precision"] = sum(good) / len(good)
            out["all_citations_valid"] = all(good)
            out["cited_files_correct"] = all(
                c.chunk.source_file in item.gold_files for c in answer.citations
            ) if item.gold_files else None
        # Headline: an answer a reviewer could paste and defend, every citation included.
        out["correct_and_cited"] = (
            not answer.abstained and out["answer_correct"]
            and out.get("all_citations_valid", False)
        )
    else:
        out["cited_when_abstaining"] = answer.abstained and len(answer.citations) > 0
        out["correct_and_cited"] = answer.abstained and not answer.citations

    return out


def wilson(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for a proportion; stays sensible at 0/n and n/n."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test on paired outcomes: only questions where the two runs
    disagree carry information. Two-sided p from Binomial(b + c, 0.5)."""
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    tail = sum(comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n
    return {"a_only": a_only, "b_only": b_only, "p": round(min(1.0, 2 * tail), 3)}


def _ci(vals: list) -> list[float] | None:
    vals = [v for v in vals if v is not None]
    return wilson(sum(bool(v) for v in vals), len(vals))

def _mean(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None

def aggregate(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    hit_ok = [r for r in ans if r["retrieval"].get("hit")]
    headline = [r["generation"].get("correct_and_cited") for r in rows]
    hits = [r["retrieval"].get("hit") for r in ans]
    correct = [r["generation"].get("answer_correct") for r in ans]
    refusals = [r["generation"]["abstention_correct"] for r in unans]

    return {
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "headline": {
            "correct_and_cited": _mean(headline),
            "ci95": _ci(headline),
            "n": sum(v is not None for v in headline),
        },
        "retrieval": {
            "hit_at_k": _mean(hits),
            "hit_at_k_ci95": _ci(hits),
            "mrr": _mean([r["retrieval"].get("mrr") for r in ans]),
            "precision_at_k": _mean([r["retrieval"].get("precision_at_k") for r in ans]),
        },
        "generation_end_to_end": {
            "answer_correct": _mean(correct),
            "answer_correct_ci95": _ci(correct),
            "parts_found": _mean([r["generation"].get("parts_found") for r in ans]),
            "citation_precision": _mean(
                [r["generation"].get("citation_precision") for r in ans]
            ),
            "ungrounded_answers": sum(
                bool(r["generation"].get("ungrounded")) for r in ans
            ),
        },
        # Isolated generation score to questions where retrieval actually found the
        # evidence.           
        "generation_given_retrieval_hit": {
            "n": len(hit_ok),
            "answer_correct": _mean([r["generation"].get("answer_correct") for r in hit_ok]),
            "citation_precision": _mean(
                [r["generation"].get("citation_precision") for r in hit_ok]
            ),
            "ungrounded_answers": sum(
                bool(r["generation"].get("ungrounded")) for r in hit_ok
            ),
        },
        "abstention": {
            "correct_refusals": _mean(refusals),
            "correct_refusals_ci95": _ci(refusals),
            "false_abstentions": sum(
                r["generation"]["abstained"] for r in ans
            ),
        },
        "cost": {
            "total_usd": round(sum(r["usage"]["cost_usd"] for r in rows), 5),
            "input_tokens": sum(r["usage"]["input_tokens"] for r in rows),
            "output_tokens": sum(r["usage"]["output_tokens"] for r in rows),
            "median_latency_s": sorted(r["usage"]["latency_s"] for r in rows)[
                len(rows) // 2
            ] if rows else None,
        },
    }

def by_category(rows: list[dict]) -> dict:
    cats: dict[str, list] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    return {c: aggregate(rs) for c, rs in sorted(cats.items())}
