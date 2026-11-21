"""PDF loader tests against the NIST SP 800-63B-4 sample in data/samples."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.ingestion.pdf_loader import _running_lines, load_pdf

NIST = Path(__file__).resolve().parents[1] / "data" / "samples" / "NIST.SP.800-63B-4.pdf"
RUNNING_HEADER = "NIST SP 800-63B-4 Digital Identity Guidelines"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@pytest.fixture(scope="module")
def chunks():
    if not NIST.exists():
        pytest.skip("sample PDF not present")
    return load_pdf(NIST)


def _prose_on(chunks, page):
    return " ".join(c.text for c in chunks if c.chunk_type == "prose" and c.locator["page"] == page)


def test_keyword_callouts_stay_in_the_sentence(chunks):
    # p. 25 says verifiers "SHALL NOT require subscribers to change passwords periodically".
    # The boxed SHALL NOT used to be cut out of the sentence, inverting the rule.
    assert "SHALL NOT require subscribers to change passwords periodically" in _norm(_prose_on(chunks, 25))


def test_keyword_callouts_are_not_table_chunks(chunks):
    tables = [c.text for c in chunks if c.chunk_type == "table"]
    assert tables, "real tables should still be loaded"
    tiny = [t for t in tables if len(t.replace("|", " ").split()) < 5]
    assert tiny == []


def test_header_only_pages_have_no_prose_chunk(chunks):
    # pp. 70-72 are one big table; the leftover prose is only the running header.
    for page in (70, 71, 72, 74, 108):
        assert _prose_on(chunks, page) == "", f"p. {page} produced a header-only prose chunk"
        assert any(c.chunk_type == "table" and c.locator["page"] == page for c in chunks)


def test_pages_with_real_text_keep_their_prose(chunks):
    # p. 84 answers the periodic-change question; p. 1 is the cover page.
    assert "evidence of authenticator compromise" in _norm(_prose_on(chunks, 84))
    assert RUNNING_HEADER.split()[0] in _prose_on(chunks, 1)


def test_short_documents_have_no_running_lines():
    # In a 1-3 page PDF a line on "half the pages" may just be body text.
    assert _running_lines(["Policy text\nPasswords must be long"]) == set()
    assert _running_lines(["Header\nOne", "Header\nTwo", "Header\nThree"]) == set()
    assert _running_lines(["Header\nA", "Header\nB", "Header\nC", "Other\nD"]) == {"Header"}


def test_ordinals_are_sequential(chunks):
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
