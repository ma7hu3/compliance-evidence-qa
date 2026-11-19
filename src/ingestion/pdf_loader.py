"""
PDF Ingestion
Library choice: pdfplumber (MIT).
- Expose table and text separately
- Gives word level bounding boxes

pdfplumber was chosen over PyMuPDF because of licensing (MIT vs AGPL) 
and the need for word-level bounding boxes for stretch goal.
"""

from __future__ import annotations

from pathlib import Path

import pdfplumber

from src.chunks import Chunk, make_chunk_id, serialise_table, split_text

MAX_CHARS = 1000
OVERLAP = 120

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

    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):

            tables = page.find_tables()
            bboxes = [t.bbox for t in tables]

            for table in tables:
                rows = table.extract()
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
                if len(buffer) > 1 or (len(buffer) == 1 and buffer[0].strip()):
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

            # Prose, with anything inside a table bounding box removed.
            if bboxes:
                page_for_text = page.filter(lambda obj: not _inside_any(obj, bboxes))
            else:
                page_for_text = page

            text = page_for_text.extract_text() or ""
            for window in split_text(text, MAX_CHARS, OVERLAP):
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
