"""Golden-set checker: every quote pins one passage, answer terms are grounded."""

from __future__ import annotations

from scripts.check_golden import problems
from src.chunks import Chunk
from src.evaluation import GoldenItem


def _chunk(i, text, source="f.pdf"):
    return Chunk(chunk_id=f"c{i}", text=text, source_file=source, doc_format="pdf",
                 chunk_type="prose", ordinal=i, locator={"page": i})


CHUNKS = [_chunk(1, "Passwords SHALL be at least 15 characters in length."),
          _chunk(2, "Lockout after 100 failed attempts. Shared tail text."),
          _chunk(3, "Shared tail text. Something else entirely.")]


def _item(**kw):
    base = dict(id="a-01", question="How long must a password be?", answerable=True,
                must_include=["15 char"], gold_files=["f.pdf"],
                evidence=[{"piece": "length", "quotes": ["at least 15 characters"]}])
    base.update(kw)
    return GoldenItem(**base)


def test_clean_item_has_no_problems():
    assert problems([_item()], CHUNKS) == []


def test_quote_in_two_passages_is_reported():
    out = problems([_item(evidence=[{"piece": "p", "quotes": ["at least 15 characters", "shared tail text"]}])], CHUNKS)
    assert any("matches 2 passages" in p for p in out)


def test_quote_in_no_passage_is_reported():
    out = problems([_item(evidence=[{"piece": "p", "quotes": ["at least 15 characters", "not in corpus"]}])], CHUNKS)
    assert any("matches 0 passages" in p for p in out)


def test_answer_term_in_question_is_reported():
    out = problems([_item(question="Must passwords be 15 characters?")], CHUNKS)
    assert len(out) == 1 and out[0].startswith("a-01:")


def test_required_term_missing_from_evidence_is_reported():
    out = problems([_item(must_include=["15 char", "100 failed"])], CHUNKS)
    assert len(out) == 1 and "100 failed" in out[0]


def test_answerable_item_without_evidence_is_reported():
    out = problems([_item(evidence=[], gold_files=[], must_include=[])], CHUNKS)
    assert len(out) == 1 and "no evidence" in out[0]


def test_wrong_gold_files_is_reported():
    out = problems([_item(gold_files=["other.pdf"])], CHUNKS)
    assert len(out) == 1 and "gold_files" in out[0]


def test_duplicate_id_is_reported():
    out = problems([_item(), _item()], CHUNKS)
    assert len(out) == 1 and "duplicate" in out[0]
