"""Answer scoring: required phrases are found however the answer punctuates them."""

from __future__ import annotations

from types import SimpleNamespace

from src.evaluation import GoldenItem, score_generation

ITEM = GoldenItem(
    id="auth-04",
    question="Should passwords be changed every 90 days?",
    answerable=True,
    must_include=[["not require", "not to require"]],
)


def _score(text):
    answer = SimpleNamespace(text=text, abstained=False, citations=[])
    return score_generation(ITEM, answer, [])


def test_quote_mark_inside_a_required_phrase_still_matches():
    out = _score('No. NIST advises not to "require that passwords be changed arbitrarily" [3].')
    assert out["answer_correct"] is True
    assert out["missing_terms"] == []


def test_curly_quote_mark_inside_a_required_phrase_still_matches():
    out = _score("No. NIST advises not to “require that passwords be changed arbitrarily” [3].")
    assert out["answer_correct"] is True


def test_answer_without_the_phrase_is_still_wrong():
    out = _score('Yes, "require" a change every 90 days.')
    assert out["answer_correct"] is False
