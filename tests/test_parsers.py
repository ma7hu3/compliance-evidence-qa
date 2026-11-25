"""Parsers that turn model output into results: citations, refusals,
select-all verdicts, and the retrieval score."""

from __future__ import annotations

from src.batch import parse_option_verdicts
from src.evaluation import GoldenItem, score_retrieval
from src.prompts import NOT_FOUND, is_abstention, parse_citations


def test_citations_map_to_sources_in_order_and_drop_out_of_range():
    text = "Rule A [2]. Rule B [1, 3][2]. Rule C [9]."
    assert parse_citations(text, n_sources=3) == [1, 0, 2]


def test_refusal_is_recognised_whatever_its_case_and_punctuation():
    assert is_abstention(NOT_FOUND)
    assert is_abstention("the provided sources do not answer this question")
    assert not is_abstention("The sources say passwords must be 15 characters [1].")


def test_option_verdicts_land_on_their_own_option_numbers():
    # A wrong number here writes a Yes onto the wrong row of the customer's workbook.
    text = (
        "1: Yes - stored encrypted [1]\n"
        "2: No - not in scope\n"
        "3: Not specified\n"
        "7: Yes - there is no option 7"
    )
    assert parse_option_verdicts(text, n_options=3) == {
        1: "Yes - stored encrypted [1]",
        2: "No - not in scope",
        3: "Not specified",
    }


def test_first_verdict_for_an_option_wins():
    assert parse_option_verdicts("1: No\n1: Yes", n_options=1) == {1: "No"}


def test_retrieval_score_uses_the_rank_of_the_first_relevant_passage():
    item = GoldenItem(id="t-01", question="q", answerable=True,
                      gold_snippets=["at least 15 characters"])
    hits = ["unrelated", "Passwords SHALL be at least 15\ncharacters.", "also unrelated"]
    out = score_retrieval(item, hits)
    assert out["hit"] is True
    assert out["rank"] == 2
    assert out["mrr"] == 0.5
    assert out["precision_at_k"] == 1 / 3


def test_unanswerable_questions_have_no_retrieval_score():
    item = GoldenItem(id="none-01", question="q", answerable=False)
    assert score_retrieval(item, ["anything"]) == {}
