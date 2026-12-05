"""Retrieval-only comparison: summaries, paired tests and the table, on hand-made rows."""

from __future__ import annotations

import pytest

from scripts.compare_retrieval import paired_vs, retrieval_table, summarise_setup


def _r(qid, hit=True, recall=1.0, recall50=None):
    return {"id": qid, "answerable": True, "top8": [],
            "retrieval": {"hit": hit, "context_recall": recall, "ndcg": 0.5, "mrr": 1.0 if hit else 0.0},
            "recall50": recall50, "seconds": 0.1}


def test_full_recall_counts_only_complete_rows():
    rows = [_r("a", hit=True, recall=1.0), _r("b", hit=True, recall=0.5), _r("c", hit=False, recall=0.0)]
    assert summarise_setup(rows)["full_recall"] == pytest.approx(1 / 3, abs=1e-3)


def test_unanswerable_rows_ignored_in_metrics():
    rows = [_r("a"), {"id": "u", "answerable": False, "top8": ["x"], "retrieval": {}, "recall50": None, "seconds": 0.1}]
    s = summarise_setup(rows)
    assert s["hit_at_8"] == 1.0 and s["n"] == 1


def test_paired_vs_uses_shared_answerable_ids():
    base = [_r("a", hit=True), _r("b", hit=False)]
    other = [_r("a", hit=True), _r("b", hit=True), _r("c", hit=True)]
    assert paired_vs(base, other, "hit") == {"a_only": 0, "b_only": 1, "p": 1.0}


def test_paired_vs_full_recall():
    base = [_r("a", recall=0.5), _r("b", recall=0.5)]
    other = [_r("a", recall=1.0), _r("b", recall=1.0)]
    assert paired_vs(base, other, "full_recall")["b_only"] == 2


def test_table_shows_dash_for_missing_recall50():
    table = retrieval_table({"R0": [_r("a", recall50=0.5)], "R4": [_r("a")]})
    r4 = next(line for line in table.splitlines() if line.startswith("| R4"))
    cells = [c.strip() for c in r4.strip("|").split("|")]
    assert cells[7] == "-"
    r0 = next(line for line in table.splitlines() if line.startswith("| R0"))
    assert [c.strip() for c in r0.strip("|").split("|")][-2:] == ["-", "-"]
