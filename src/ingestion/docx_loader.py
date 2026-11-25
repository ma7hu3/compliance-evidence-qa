"""
DOCX Ingestion
Library choice: python-docx (MIT).
Common error:
document.paragraph and document.tables gives 2 separate lists that loses the
chronological order of the document.
This will be an issue for citations, hence I decided to follow the underlying XML
body instead and dispatch on element type to preserve the true reading order.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.chunks import Chunk, make_chunk_id, serialise_table, split_text

MAX_CHARS = 1000  # same as the PDF loader
OVERLAP = 120
MAX_HEADING_CHARS = 100  # a longer "heading" is body text styled as a heading
_HEADING = re.compile(r"^Heading (\d+)$")  # Match heading style against string
# A short line with no closing punctuation ("General", "(Last Updated April 2025)")
# is a label, not a passage. On its own it matches any question naming the document.
MAX_LABEL_WORDS = 10
_SENTENCE_CLOSE = re.compile(r"[.:;?!]$")


def _is_label(text: str) -> bool:
    return len(text.split()) <= MAX_LABEL_WORDS and not _SENTENCE_CLOSE.search(text)


def _iter_blocks(document: Document):
    """Yield Paragraph and Table objects in true order."""
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield Table(child, document)


def _heading_level(paragraph: Paragraph) -> int | None:
    """Return 1-9 for a heading paragraph, 0 for Title, None for body text."""
    style = (paragraph.style.name or "") if paragraph.style else ""
    if style == "Title":
        return 0
    match = _HEADING.match(style)
    return int(match.group(1)) if match else None


def load_docx(path: str | Path) -> list[Chunk]:
    """Ingest a DOCX into chunks and cite the heading path each chunk sits under"""
    path = Path(path)
    source_file = path.name
    document = Document(str(path))

    chunks: list[Chunk] = []
    ordinal = 0
    heading_stack: list[str] = []
    para_index = 0
    table_index = 0
    # Labels wait here to be joined to the paragraph they introduce.
    pending: list[tuple[str, int, str]] = []  # (section, paragraph, text)

    def emit_prose(text: str, section: str, paragraph: int) -> None:
        nonlocal ordinal
        for window in split_text(text, MAX_CHARS, OVERLAP):
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(source_file, ordinal),
                    text=window,
                    source_file=source_file,
                    doc_format="docx",
                    chunk_type="prose",
                    ordinal=ordinal,
                    locator={"section": section, "paragraph": paragraph},
                )
            )
            ordinal += 1

    def flush_pending() -> None:
        """Labels with no paragraph to join stay as their own chunks."""
        for section, paragraph, text in pending:
            emit_prose(text, section, paragraph)
        pending.clear()

    for block in _iter_blocks(document):
        if isinstance(block, Paragraph):
            level = _heading_level(block)
            text = block.text.strip()

            if level is not None and len (text) <= MAX_HEADING_CHARS:
                if text:
                    if heading_stack:
                        flush_pending()
                    else:
                        pending.clear()  # title block before the first heading
                    if level <= 0:
                        heading_stack = [text]
                    else:
                        heading_stack = heading_stack[: level - 1] + [text]
                    para_index = 0
                    table_index = 0
                continue

            if not text:
                continue

            para_index += 1
            section = " > ".join(heading_stack)
            if _is_label(text):
                pending.append((section, para_index, text))
                continue
            labels = [label for _, _, label in pending]
            pending.clear()
            emit_prose("\n".join(labels + [text]), section, para_index)

        elif isinstance(block, Table):
            flush_pending()
            table_index += 1
            rows = [[cell.text for cell in row.cells] for row in block.rows]
            text = serialise_table(rows)
            if not text.strip():
                continue
            section = " > ".join(heading_stack)
            lines = text.split("\n")
            header, body = lines[0], lines[1:]
            buffer = [header]
            for line in body or []:
                if len("\n".join(buffer + [line])) > MAX_CHARS and len(buffer) > 1:
                    chunks.append(
                        Chunk(
                            chunk_id=make_chunk_id(source_file, ordinal),
                            text="\n".join(buffer),
                            source_file=source_file,
                            doc_format="docx",
                            chunk_type="table",
                            ordinal=ordinal,
                            locator={"section": section, "table": table_index},
                        )
                    )
                    ordinal += 1
                    buffer = [header, line]
                else:
                    buffer.append(line)
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(source_file, ordinal),
                    text="\n".join(buffer),
                    source_file=source_file,
                    doc_format="docx",
                    chunk_type="table",
                    ordinal=ordinal,
                    locator={"section": section, "table": table_index},
                )
            )
            ordinal += 1

    flush_pending()
    return chunks
