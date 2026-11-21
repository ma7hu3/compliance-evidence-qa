"""DOCX loader tests on small documents built in a temp folder."""

from __future__ import annotations

from docx import Document

from src.ingestion.docx_loader import load_docx


def _build(tmp_path, blocks):
    """blocks: ("p", text) | ("h1", text) | ("table", rows)"""
    doc = Document()
    for kind, value in blocks:
        if kind == "p":
            doc.add_paragraph(value)
        elif kind == "h1":
            doc.add_heading(value, level=1)
        elif kind == "table":
            table = doc.add_table(rows=len(value), cols=len(value[0]))
            for r, row in enumerate(value):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = cell
    path = tmp_path / "policy.docx"
    doc.save(path)
    return load_docx(path)


BODY = "The organization shall maintain an inventory of all data it manages."


def test_title_block_before_first_heading_is_not_a_chunk(tmp_path):
    chunks = _build(tmp_path, [
        ("p", "Data Inventory Management Policy"),
        ("p", "(Last Updated February 2026)"),
        ("h1", "Purpose"),
        ("p", BODY),
    ])
    assert [c.text for c in chunks] == [BODY]
    assert chunks[0].citation() == "Purpose, para 1"


def test_label_paragraph_is_joined_to_the_paragraph_it_introduces(tmp_path):
    chunks = _build(tmp_path, [
        ("h1", "Safeguards"),
        ("p", "Storage of Data Base Usernames and Passwords"),
        ("p", BODY),
    ])
    assert len(chunks) == 1
    assert chunks[0].text == "Storage of Data Base Usernames and Passwords\n" + BODY
    # Paragraph numbering still counts the label, so other citations do not move.
    assert chunks[0].citation() == "Safeguards, para 2"


def test_short_unpunctuated_lines_are_never_lost(tmp_path):
    chunks = _build(tmp_path, [
        ("h1", "Requirements"),
        ("p", "Minimum length of 12 characters"),
        ("p", "Rotate keys yearly"),
        ("p", BODY),
        ("p", "Use MFA for remote access"),
        ("h1", "Monitoring"),
        ("p", "Lock accounts after 5 failures"),
    ])
    text = "\n".join(c.text for c in chunks)
    lines = ("Minimum length of 12 characters", "Rotate keys yearly", BODY,
             "Use MFA for remote access", "Lock accounts after 5 failures")
    for line in lines:
        assert line in text


def test_label_before_a_table_is_kept(tmp_path):
    chunks = _build(tmp_path, [
        ("h1", "Controls"),
        ("p", "Approved algorithms"),
        ("table", [["Algorithm", "Use"], ["AES-256", "Data at rest"]]),
    ])
    assert "Approved algorithms" in "\n".join(c.text for c in chunks)


def test_sentences_are_still_their_own_chunks(tmp_path):
    chunks = _build(tmp_path, [
        ("h1", "Scope"),
        ("p", BODY),
        ("p", "This policy applies to all business units."),
    ])
    assert [c.text for c in chunks] == [BODY, "This policy applies to all business units."]
    assert [c.citation() for c in chunks] == ["Scope, para 1", "Scope, para 2"]
