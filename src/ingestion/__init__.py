""" Calls load_document() and receives list[Chunk] regardless of format."""

from __future__ import annotations

from pathlib import Path

from src.chunks import Chunk
from src.ingestion.docx_loader import load_docx
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.xlsx_loader import load_xlsx

LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".xlsx": load_xlsx,
}


def load_document(path: str | Path) -> list[Chunk]:
    """Dispatch to the right loader by file extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(LOADERS))}"
        )
    if not path.exists():
        raise FileNotFoundError(f"No such document: {path}")

    try:
        return loader(path)
    except Exception as e:
        """Raise a ValueError with a message indicating that the file could 
        not be read as the specified format, and include the original exception message
        """
        raise ValueError(
            f"Could not read {path.name} as a {suffix} file. It may be corrupt, "
            f"empty, or not actually {suffix}. ({type(e).__name__}: {e})"
        ) from e