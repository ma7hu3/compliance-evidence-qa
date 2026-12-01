"""Review sheet for the hand check: a seeded random 25 of the new questions."""

from __future__ import annotations

from scripts.audit_sheet import mark_quote, pick


def test_selection_is_reproducible():
    ids = [f"q-{i:03d}" for i in range(100)]
    assert pick(ids) == pick(ids)
    assert len(pick(ids)) == 25 and len(set(pick(ids))) == 25


def test_quote_is_marked_inside_passage_ignoring_spacing_and_case():
    out = mark_quote("Passwords  SHALL be\nat least 15 characters long.", "shall be at least 15")
    assert out == "Passwords >>>SHALL be at least 15<<< characters long."
