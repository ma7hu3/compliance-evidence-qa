"""
Defines Chunk plus the helpers (ID generation, text splitting, table
serialization) every document loader uses to build them.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

DocFormat = Literal["pdf", "docx", "xlsx"]
ChunkType = Literal["prose", "table", "row"]

@dataclass(frozen=True) # make instances immutable so chunk text is not rewritten
class Chunk:
    chunk_id: str
    text: str
    source_file: str
    doc_format: DocFormat
    chunk_type: ChunkType
    ordinal: int
    locator: dict[str, Any]

    def citation(self) -> str:
        """Render the human-readable citation for this chunk"""
        loc = self.locator

        if self.doc_format == "pdf":
            page = loc.get("page")
            return f"p. {page}" if page is not None else "unknown page"

        if self.doc_format == "docx":
            section = loc.get("section") or "(no section)"
            para = loc.get("paragraph")
            if para is not None:
                return f"{section}, para {para}"
            table = loc.get("table")
            if table is not None:
                return f"{section}, table {table}"
            return section

        if self.doc_format == "xlsx":
            sheet = loc.get("sheet", "?")
            cells = loc.get("cell_range", "?")
            return f"{sheet}!{cells}"

        return "unknown location"

    def to_dict(self) -> dict[str, Any]:
        """Plain dict to write chunks to disk for evaluation harness"""
        return asdict(self)
    
def make_chunk_id(source_file: str, ordinal: int) -> str:
    """Stable and readable chunk ID"""
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", source_file).strip("_")
    return f"{stem}:{ordinal:04d}"


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

def _hard_split(text: str, max_chars: int) -> list[str]:
    """Handles single 'sentences' that are longer than a whole window."""
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def split_text(text: str, max_chars: int = 1000, overlap: int = 120) -> list[str]:
    """Split text into windows at sentence boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    piece_size = max(1, max_chars - overlap - 1)    
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if len(sentence) > max_chars:
            pieces.extend(_hard_split(sentence, piece_size))
        else:
            pieces.append(sentence)

    windows: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= max_chars:
            current = f"{current} {piece}"
        else:
            windows.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            if tail and len(tail) + 1 + len(piece) <= max_chars:
                current = f"{tail} {piece}".strip()
            else:
                current = piece

    if current:
        windows.append(current)
    return windows


def serialise_table(rows: list[list[Any]]) -> str:
    """Turn a table into text for model to read."""
    cleaned = [
        [("" if cell is None else str(cell).strip().replace("\n", " ")) for cell in row]
        for row in rows
        if row is not None
    ]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    return "\n".join(" | ".join(row) for row in cleaned)
