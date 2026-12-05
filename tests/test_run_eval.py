"""run_eval argument rules (no model calls)."""

from __future__ import annotations

import pytest

from scripts.run_eval import parse_args


def test_setup_flags_parse():
    a = parse_args(["data/samples", "--retriever", "hybrid", "--rerank", "jev"])
    assert (a.retriever, a.rerank, a.whole_corpus) == ("hybrid", "jev", False)


def test_default_setup_is_todays_retrieval():
    a = parse_args(["data/samples"])
    assert (a.retriever, a.rerank) == ("dense", None)


@pytest.mark.parametrize("extra", [
    ["--cite-mode", "native"],
    ["--retriever", "bm25"],
    ["--rerank", "bge"],
])
def test_whole_corpus_rejects_conflicting_flags(extra):
    with pytest.raises(SystemExit):
        parse_args(["data/samples", "--provider", "anthropic", "--whole-corpus", *extra])


def test_whole_corpus_needs_anthropic():
    with pytest.raises(SystemExit):
        parse_args(["data/samples", "--provider", "ollama", "--whole-corpus"])


def test_estimate_needs_whole_corpus():
    with pytest.raises(SystemExit):
        parse_args(["data/samples", "--provider", "anthropic", "--estimate"])
