"""Answer scoring: required phrases are found however the answer punctuates them."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.evaluation import (
    GoldenItem,
    aggregate,
    load_golden_set,
    mcnemar,
    score_generation,
    score_retrieval,
    wilson,
)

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


SNIP = "at least 15 characters"
TWO_PART = GoldenItem(id="auth-02", question="q", answerable=True,
                      must_include=[["15 char"], ["8 char"]], gold_snippets=[SNIP])
NONE_ITEM = GoldenItem(id="none-01", question="q", answerable=False)


def _cite(text):
    return SimpleNamespace(chunk=SimpleNamespace(text=text, source_file="f.pdf"))


def _ans(text, cites=(), abstained=False):
    return SimpleNamespace(text=text, abstained=abstained, citations=list(cites))


def test_correct_answer_with_valid_citations_counts():
    out = score_generation(TWO_PART, _ans("15 characters, or 8 characters with MFA",
                                          [_cite("Passwords: at least 15 characters.")]), [])
    assert out["correct_and_cited"] is True
    assert out["parts_found"] == 1.0


def test_one_invalid_citation_fails_the_headline():
    out = score_generation(TWO_PART, _ans("15 characters, or 8 characters",
                                          [_cite(SNIP), _cite("unrelated page")]), [])
    assert out["answer_correct"] is True
    assert out["correct_and_cited"] is False


def test_correct_answer_without_citations_fails_the_headline():
    out = score_generation(TWO_PART, _ans("15 characters, or 8 characters"), [])
    assert out["correct_and_cited"] is False


def test_parts_found_counts_each_required_part():
    out = score_generation(TWO_PART, _ans("15 characters", [_cite(SNIP)]), [])
    assert out["parts_found"] == 0.5
    assert out["correct_and_cited"] is False


def test_refusal_on_unanswerable_counts_only_without_citations():
    refused = score_generation(NONE_ITEM, _ans("not found", abstained=True), [])
    refused_but_cited = score_generation(NONE_ITEM, _ans("not found", [_cite("x")], abstained=True), [])
    assert refused["correct_and_cited"] is True
    assert refused_but_cited["correct_and_cited"] is False


def test_answering_an_unanswerable_question_fails_the_headline():
    out = score_generation(NONE_ITEM, _ans("Yes, SOC 2 expires in May"), [])
    assert out["correct_and_cited"] is False


def test_wilson_interval_at_known_values():
    assert wilson(16, 20) == [0.584, 0.919]
    assert wilson(0, 0) is None


def test_mcnemar_exact_p_values():
    assert mcnemar([False] * 5, [True] * 5) == {"a_only": 0, "b_only": 5, "p": 0.062}
    assert mcnemar([True, True, True, False], [False, False, False, True])["p"] == 0.625
    assert mcnemar([], [])["p"] == 1.0


def test_aggregate_without_generation_scores_reports_no_headline():
    # scripts/sweep.py builds retrieval-only rows like this.
    row = {"answerable": True, "retrieval": {"hit": True, "mrr": 1.0, "precision_at_k": 1.0},
           "generation": {"abstained": False, "abstention_correct": True, "n_citations": 0},
           "usage": {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0}}
    out = aggregate([row])
    assert out["headline"]["correct_and_cited"] is None
    assert out["retrieval"]["hit_at_k_ci95"] == wilson(1, 1)


EV_ITEM = GoldenItem(id="x-01", question="q", answerable=True, must_include=["CFG-08", "AC-11"],
                     evidence=[{"piece": "CFG-08", "quotes": ["machine locks"]},
                               {"piece": "AC-11", "quotes": ["device lock", "lock the device"]}])


def test_evidence_quotes_become_gold_snippets():
    assert EV_ITEM.gold_snippets == ["machine locks", "device lock", "lock the device"]


def test_evidence_and_gold_snippets_together_are_rejected():
    with pytest.raises(ValueError):
        GoldenItem(id="a", question="q", answerable=True, gold_snippets=["x"],
                   evidence=[{"piece": "p", "quotes": ["y"]}])


def test_context_recall_counts_each_piece_once():
    out = score_retrieval(EV_ITEM, ["has device lock", "also lock the device", "other"])
    assert out["context_recall"] == 0.5


def test_optional_piece_is_not_required_for_recall():
    item = GoldenItem(id="c", question="q", answerable=True, must_include=["15"],
                      evidence=[{"piece": "rev4", "quotes": ["at least 15"]},
                                {"piece": "rev3", "quotes": ["at least 8"], "required": False}])
    assert score_retrieval(item, ["at least 15 characters"])["context_recall"] == 1.0


def test_ndcg_at_known_value():
    item = GoldenItem(id="n", question="q", answerable=True, evidence=[{"piece": "p", "quotes": ["gold"]}])
    assert round(score_retrieval(item, ["x", "gold here", "y"])["ndcg"], 3) == 0.631
    assert score_retrieval(item, ["gold here", "x"])["ndcg"] == 1.0


def test_legacy_item_has_no_new_retrieval_metrics():
    item = GoldenItem(id="l", question="q", answerable=True, gold_snippets=["gold"])
    out = score_retrieval(item, ["gold"])
    assert out["context_recall"] is None and out["ndcg"] is None


CONFLICT = GoldenItem(id="cf-01", question="q", answerable=True, must_include=[["15 char"]],
                      superseded_terms=[["8 char"]], evidence=[{"piece": "rev4", "quotes": ["at least 15"]}])


def test_old_rule_alone_is_stale():
    out = score_generation(CONFLICT, _ans("At least 8 characters."), [])
    assert out["stale"] is True and out["flagged"] is False


def test_both_rules_is_flagged_not_stale():
    out = score_generation(CONFLICT, _ans("15 characters now; the old version said 8 characters."), [])
    assert out["stale"] is False and out["flagged"] is True


def test_golden_set_file_loads_with_evidence(tmp_path):
    p = tmp_path / "g.json"
    p.write_text('[{"id": "a", "question": "q", "answerable": true, '
                 '"evidence": [{"piece": "p", "quotes": ["z"]}]}]', encoding="utf-8")
    assert load_golden_set(p)[0].gold_snippets == ["z"]


def test_passage_supporting_two_pieces_counts_once():
    item = GoldenItem(id="t", question="q", answerable=True,
                      evidence=[{"piece": "15", "quotes": ["both rules", "only fifteen"]},
                                {"piece": "8", "quotes": ["both rules"]}])
    assert item.gold_snippets == ["both rules", "only fifteen"]
    out = score_retrieval(item, ["has both rules", "x"])
    assert out["context_recall"] == 1.0 and round(out["ndcg"], 3) == 0.613



def test_reclassified_field_loads():
    assert GoldenItem(id="u", question="q", answerable=True, reclassified="note").reclassified == "note"
