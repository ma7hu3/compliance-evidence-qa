"""
XLSX Ingestion
Library choice: openpyxl (MIT).
- data_only=True returns cell values, not formula strings
- read_only left off so dimensions and merged cells read accurately

Each row becomes one chunk, serialised as 'Header: value | Header: value',
so the model never has to guess which column a value belongs to. Cells whose
formula has no cached value are detected and warned.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from src.chunks import Chunk, make_chunk_id

HEADER_SEARCH_ROWS = 10
MIN_HEADER_CELLS = 2


def _row_values(row: tuple) -> list[Any]:
    return [cell.value for cell in row]


def _find_header_row(rows: list[list[Any]]) -> int:
    """Find the row holding the column headers: the first of the top
    HEADER_SEARCH_ROWS rows with at least MIN_HEADER_CELLS non-empty cells, all
    strings, followed by a row with at least one populated cell. Falls back to
    the first row. Returns a 0-based index into `rows`.
    """
    for i, row in enumerate(rows[:HEADER_SEARCH_ROWS]):
        populated = [v for v in row if v is not None and str(v).strip()]
        if len(populated) < MIN_HEADER_CELLS:
            continue
        if not all(isinstance(v, str) for v in populated):
            continue
        if i + 1 < len(rows):
            next_populated = [v for v in rows[i + 1] if v is not None and str(v).strip()]
            if len(next_populated) >= 1:
                return i
    return 0


def load_xlsx(path: str | Path, check_stale_formulas: bool = True) -> list[Chunk]:
    """Ingest an XLSX into chunks, one per data row, cited by sheet and cell range.
    """
    path = Path(path)
    source_file = path.name
    workbook = load_workbook(str(path), data_only=True)
    formula_book = load_workbook(str(path), data_only=False) if check_stale_formulas else None # Re-reads the workbook without data_only to find cells 
    # holding a formula with no cached value. 

    chunks: list[Chunk] = []
    ordinal = 0
    skipped_sheets: list[str] = []
    
    for sheet in workbook.worksheets:
        # Hidden sheets are usually lookup tables or scratch working
        # Excluded to reduce noise to retrieval
        if sheet.sheet_state != "visible":
            skipped_sheets.append(sheet.title)
            continue

        rows = [_row_values(r) for r in sheet.iter_rows()]
        if not rows:
            continue

        header_idx = _find_header_row(rows)
        headers = [
            (str(v).strip() if v is not None and str(v).strip() else f"Column {get_column_letter(i + 1)}")
            for i, v in enumerate(rows[header_idx])
        ]

        formula_sheet = formula_book[sheet.title] if formula_book is not None else None
        stale_cells = 0

        for offset, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
            pairs = []
            for col_idx, value in enumerate(row):
                if value is None or not str(value).strip():
                    if formula_sheet is not None:
                        raw = formula_sheet.cell(row=offset, column=col_idx + 1).value
                        if isinstance(raw, str) and raw.startswith("="):
                            stale_cells += 1
                    continue
                header = headers[col_idx] if col_idx < len(headers) else f"Column {get_column_letter(col_idx + 1)}"
                pairs.append(f"{header}: {str(value).strip()}")

            if not pairs:
                continue

            last_col = get_column_letter(max(len(headers), len(row)))
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(source_file, ordinal),
                    text=" | ".join(pairs),
                    source_file=source_file,
                    doc_format="xlsx",
                    chunk_type="row",
                    ordinal=ordinal,
                    locator={
                        "sheet": sheet.title,
                        "cell_range": f"A{offset}:{last_col}{offset}",
                        "row": offset,
                    },
                )
            )
            ordinal += 1

        if stale_cells:
            warnings.warn(
                f"{source_file} sheet '{sheet.title}': {stale_cells} formula cells have no "
                f"cached value and were skipped. Any question about those "
                f"columns will be unanswerable. Open and re-save the file in Excel, or "
                f"ask for a values-only export.",
                stacklevel=2,
            )
    if skipped_sheets:
        warnings.warn(
            f"{source_file}: skipped {len(skipped_sheets)} hidden sheet(s) "
            f"({', '.join(skipped_sheets)}). Content on hidden sheets is not "
            f"indexed and cannot be cited.",
            stacklevel=2,
        )
    return chunks
