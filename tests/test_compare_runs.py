"""Re-scoring stored run files against the current golden set."""

from __future__ import annotations

from scripts.compare_runs import comparison_table, paired_table, rescore, setup_label
from src.evaluation import GoldenItem

GOLD = [GoldenItem(id="a-01", question="How long?", answerable=True,
                   must_include=["15 char"], gold_snippets=["at least 15 characters"])]


def _row(question="How long?", citations=("f.pdf - p. 1",), abstained=False):
    return {"id": "a-01", "category": "lookup", "question": question, "answerable": True,
            "answer": "15 characters [1]", "citations": list(citations),
            "generation": {"abstained": abstained},
            "usage": {"cost_usd": 0.01, "input_tokens": 1, "output_tokens": 1, "latency_s": 1.0},
            "retrieved": [{"source": "f.pdf", "locator": "p. 1", "text": "at least 15 characters"},
                          {"source": "f.pdf", "locator": "p. 2", "text": "other"}]}


def _run(*rows):
    return {"run": {"provider": "p", "model": "m", "k": 8}, "results": list(rows)}


def test_rescore_recomputes_from_stored_text():
    rows, skipped = rescore(_run(_row()), GOLD)
    assert skipped == 0
    assert rows[0]["generation"]["correct_and_cited"] is True
    assert rows[0]["retrieval"]["hit"] is True


def test_rescore_skips_rows_whose_question_changed():
    rows, skipped = rescore(_run(_row(question="old wording")), GOLD)
    assert (rows, skipped) == ([], 1)


def test_rescore_takes_answerability_from_the_current_golden_set():
    reclassified = [GoldenItem(id="a-01", question="How long?", answerable=False)]
    rows, _ = rescore(_run(_row(abstained=True, citations=())), reclassified)
    assert rows[0]["answerable"] is False
    assert rows[0]["generation"]["correct_and_cited"] is True


def test_citation_matching_no_retrieved_passage_is_invalid():
    rows, _ = rescore(_run(_row(citations=["f.pdf - p. 99"])), GOLD)
    assert rows[0]["generation"]["correct_and_cited"] is False


def test_shared_locator_is_valid_when_any_passage_is_relevant():
    row = _row()
    row["retrieved"].insert(0, {"source": "f.pdf", "locator": "p. 1", "text": "unrelated"})
    rows, _ = rescore(_run(row), GOLD)
    assert rows[0]["generation"]["correct_and_cited"] is True


def test_empty_run_renders_dashes_not_errors():
    table = comparison_table([("empty", {"provider": "p", "model": "m"}, [])])
    assert "| empty |" in table and "| - |" in table


def test_runs_with_no_shared_questions_have_p_one():
    rows, _ = rescore(_run(_row()), GOLD)
    other = [dict(rows[0], id="z-99")]
    assert "1.0" in paired_table([("a", {}, rows), ("b", {}, other)])


def test_comparison_table_has_recall_and_ndcg_columns():
    assert "| context recall | nDCG |" in comparison_table([("e", {}, [])])


def test_old_run_files_label_as_dense():
    assert setup_label({"model": "m", "k": 8}) == "dense"


def test_setup_labels():
    assert setup_label({"retriever": "hybrid", "rerank": "jev"}) == "hybrid+jev"
    assert setup_label({"whole_corpus": True}) == "whole corpus"
    assert setup_label({"retriever": "dense", "embedder": "BAAI/bge-base-en-v1.5"}) == "dense (bge-base)"
    assert setup_label({"retriever": "dense", "embedder": "BAAI/bge-small-en-v1.5"}) == "dense"


def test_whole_corpus_rows_have_no_retrieval_metrics():
    run = _run(_row())
    run["run"]["whole_corpus"] = True
    rows, _ = rescore(run, GOLD)
    assert rows[0]["retrieval"] == {}
    assert rows[0]["generation"]["correct_and_cited"] is True
