"""
PDF Ingestion
Library choice: pdfplumber (MIT).
- Expose table and text separately
- Gives word level bounding boxes

pdfplumber was chosen over PyMuPDF because of licensing (MIT vs AGPL) 
and because its word-level bounding boxes let the loader keep table text out of the prose.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pdfplumber

from src.chunks import Chunk, make_chunk_id, serialise_table, split_text

MAX_CHARS = 1000
OVERLAP = 120
# pdfplumber also reports boxed keywords ("SHALL", "MAY") and figure labels as
# tables. Real tables carry far more text, so anything smaller is left in the prose.
MIN_TABLE_WORDS = 5
# A page whose prose is only the running header, page number and a line like
# "Continued on next page" (the rest is a table) gets no prose chunk.
MIN_PROSE_WORDS = 15
MIN_PAGES_FOR_RUNNING_LINES = 4


def _table_words(rows: list[list]) -> int:
    return sum(len((cell or "").split()) for row in rows for cell in row)


def _running_lines(page_texts: list[str]) -> set[str]:
    """Lines printed on at least half the pages: running headers and footers.
    Too few pages to tell a header from body text means none are reported."""
    if len(page_texts) < MIN_PAGES_FOR_RUNNING_LINES:
        return set()
    counts = Counter(line.strip() for text in page_texts for line in set(text.splitlines()))
    return {line for line, n in counts.items() if line and n >= len(page_texts) / 2}


def _content_words(text: str, running: set[str]) -> int:
    """Words on a page once running headers, footers and page numbers are removed."""
    lines = [line.strip() for line in text.splitlines()]
    return sum(len(line.split()) for line in lines if line not in running and not line.isdigit())

def _inside_any(obj: dict, bboxes: list[tuple]) -> bool:
    """Check if pdfplumber object is located inside one of the table bounding boxes"""
    x0 = obj.get("x0")
    x1 = obj.get("x1")
    top = obj.get("top")
    bottom = obj.get("bottom")
    if None in (x0, x1, top, bottom):
        return False
    for bx0, btop, bx1, bbottom in bboxes:
        if x0 >= bx0 - 1 and x1 <= bx1 + 1 and top >= btop - 1 and bottom <= bbottom + 1:
            return True
    return False


def load_pdf(path: str | Path) -> list[Chunk]:
    """Ingest a PDF into chunks, one citation per page."""
    path = Path(path)
    source_file = path.name
    chunks: list[Chunk] = []
    ordinal = 0

    # Read every page first: spotting running headers needs the whole document.
    pages: list[tuple[int, list[list], str]] = []
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            tables = []
            for table in page.find_tables():
                rows = table.extract()
                if _table_words(rows) >= MIN_TABLE_WORDS:
                    tables.append((table.bbox, rows))
            bboxes = [bbox for bbox, _ in tables]

            # Prose, with anything inside a table bounding box removed.
            if bboxes:
                page_for_text = page.filter(lambda obj: not _inside_any(obj, bboxes))
            else:
                page_for_text = page
            text = page_for_text.extract_text() or ""
            pages.append((page_number, [rows for _, rows in tables], text))

    running = _running_lines([text for _, _, text in pages])

    for page_number, page_tables, prose in pages:
        for rows in page_tables:
            text = serialise_table(rows)
            if not text.strip():
                continue
            # Split table on rows rather than characters so a row is never cut
            # Repeat the header on each piece so every chunk remains self-describing.
            lines = text.split("\n")
            header, body = lines[0], lines[1:]
            buffer = [header]
            for line in body or [""]:
                candidate = "\n".join(buffer + [line])
                if len(candidate) > MAX_CHARS and len(buffer) > 1:
                    chunks.append(
                        Chunk(
                            chunk_id=make_chunk_id(source_file, ordinal),
                            text="\n".join(buffer),
                            source_file=source_file,
                            doc_format="pdf",
                            chunk_type="table",
                            ordinal=ordinal,
                            locator={"page": page_number},
                        )
                    )
                    ordinal += 1
                    buffer = [header, line]
                else:
                    buffer.append(line)
            # The loop runs at least once, so the buffer always holds the header plus a line.
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(source_file, ordinal),
                    text="\n".join(buffer),
                    source_file=source_file,
                    doc_format="pdf",
                    chunk_type="table",
                    ordinal=ordinal,
                    locator={"page": page_number},
                )
            )
            ordinal += 1

        if _content_words(prose, running) < MIN_PROSE_WORDS:
            continue
        for window in split_text(prose, MAX_CHARS, OVERLAP):
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(source_file, ordinal),
                    text=window,
                    source_file=source_file,
                    doc_format="pdf",
                    chunk_type="prose",
                    ordinal=ordinal,
                    locator={"page": page_number},
                )
            )
            ordinal += 1

    return chunks
