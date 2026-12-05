"""Batch question answering.

1. The index is built once only to save cost on parsing and embedding the corpus.
2. Query embeddings are batched. One encode() call over N questions instead of
   N calls.
3. Model calls run concurrently. Generation is I/O-bound waiting on an HTTP
   response, so a thread pool is the whole fix.

A questionnaire is read with its structure intact so the
answers can be written back into the customer's own file
"""

from __future__ import annotations

import csv
import logging
import math
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from src.providers.base import Answer, Provider
from src.retrieval import FETCH_K, MMR_LAMBDA, TOP_K, DocumentIndex, Retrieved

logger = logging.getLogger(__name__)

QUESTION_HEADERS = ("question", "questions", "query", "prompt", "item")
OPTION_HEADERS = ("answer selections", "answer types", "options", "answer options",
                  "selections", "answer")
RESPONSE_HEADERS = ("response", "responses", "answer")
COMMENT_HEADERS = ("comments", "comment", "remarks", "notes")

DEFAULT_WORKERS = 8

HEADER_SCAN_ROWS = 10

NOT_SPECIFIED = "Not specified"

_ANSWER_TYPE_VALUES = {"yes", "no", "n/a", "na", "not applicable", "true", "false"}
_SELECT_ALL = re.compile(r"select\s+all\s+that\s+apply", re.IGNORECASE)


@dataclass(frozen=True)
class OptionRef:

    row: int
    text: str


@dataclass(frozen=True)
class QuestionRef:

    text: str
    sheet: str
    row: int
    response_col: int
    comments_col: int
    header_row: int = 1
    options: tuple[OptionRef, ...] = ()

    @property
    def is_multi(self) -> bool:
        return len(self.options) > 1

    def prompt(self) -> str:
        """
        A select-all question carries its options and an output contract, so one
        call returns a verdict per option. 
        """
        if not self.is_multi:
            return self.text
        listed = "\n".join(f"{i}. {o.text}" for i, o in enumerate(self.options, 1))
        return (
            f"{self.text}\n\nOptions:\n{listed}\n\n"
            f"Answer every option on its own line, in exactly this format:\n"
            f"<number>: <Yes|No|{NOT_SPECIFIED}> - <one sentence, citing your source>\n"
            f"Use 'Yes' only when the sources say the option applies. Use 'No' only "
            f"when the sources say it does not apply. Use '{NOT_SPECIFIED}' when the "
            f"sources are silent about that option -- silence is not a No."
        )


@dataclass(frozen=True)
class BatchRow:

    n: int
    question: str
    answer: str
    abstained: bool
    citations: str
    n_citations: int
    source_files: str
    retrieved_files: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cached: bool
    option_verdicts: dict = field(default_factory=dict)

    @classmethod
    def build(cls, n: int, ref: QuestionRef, ans: Answer,
              retrieved: list[Retrieved]) -> BatchRow:
        u = ans.usage
        verdicts: dict[int, str] = {}
        if ref.is_multi and not ans.abstained:
            verdicts = parse_option_verdicts(ans.text, len(ref.options))
            if len(verdicts) < len(ref.options) / 2:
                # Too few lines parsed to trust the rest. Fall back to writing the
                # whole answer on the question row rather than inventing verdicts.
                logger.warning(
                    "Parsed %d of %d option verdicts for %r; falling back to a "
                    "single answer.", len(verdicts), len(ref.options), ref.text[:60]
                )
                verdicts = {}
        return cls(
            n=n,
            question=ref.text,
            answer=ans.text,
            abstained=ans.abstained,
            citations=" | ".join(c.citation() for c in ans.citations),
            n_citations=len(ans.citations),
            source_files=" | ".join(
                sorted({c.chunk.source_file for c in ans.citations})
            ),
            retrieved_files=" | ".join(
                sorted({r.chunk.source_file for r in retrieved})
            ),
            latency_s=round(u.latency_s, 3),
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cost_usd=u.cost_usd,
            cached=u.source == "cache",
            option_verdicts=verdicts,
        )


@dataclass
class BatchResult:
    rows: list[BatchRow]
    stats: dict = field(default_factory=dict)
    refs: list[QuestionRef] = field(default_factory=list)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    i = min(len(s) - 1, max(0, math.ceil(pct / 100 * len(s)) - 1))
    return round(s[i], 3)

_VERDICT = re.compile(
    r"^[ \t]*(\d+)[ \t]*[:.)\]][ \t]*"
    r"(yes|no|not[ \t]+specified|not[ \t]+stated|n/?a)\b"
    # Horizontal whitespace only. \s would swallow the newline and let one
    # verdict consume the next option's line.
    r"[ \t:;,.\-–—|]*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)


def parse_option_verdicts(text: str, n_options: int) -> dict[int, str]:
    """Pull one verdict per option out of a select-all answer.
    Return {1-based option number: verdict}. 
    """
    out: dict[int, str] = {}
    for m in _VERDICT.finditer(text):
        i = int(m.group(1))
        if not (1 <= i <= n_options) or i in out:
            continue
        raw = re.sub(r"\s+", " ", m.group(2)).strip().lower()
        verdict = {"yes": "Yes", "no": "No"}.get(raw, NOT_SPECIFIED)
        rest = m.group(3).strip()
        out[i] = f"{verdict} - {rest}" if rest else verdict
    return out


def _header_index(values: list, names: tuple[str, ...]) -> int | None:
    """1-based column index of the first header cell matching one of names."""
    for i, cell in enumerate(values, 1):
        if cell is not None and str(cell).strip().lower() in names:
            return i
    return None


def _classify(question: str, options: list[OptionRef]) -> tuple[OptionRef, ...]:
    """Decide whether a multi-row block is a select-all or a single question."""
    if not options:
        return ()
    if _SELECT_ALL.search(question):
        return tuple(options)
    # "Yes" / "No" on separate rows is the permitted answer set, not a checklist.
    if all(o.text.strip().lower() in _ANSWER_TYPE_VALUES for o in options):
        return ()
    return tuple(options) if len(options) > 1 else ()


# ------------------------------------------------------------------ input

def load_questions(path: str | Path) -> list[QuestionRef]:
    """Read every question in a CSV or XLSX, with the cell it came from.
    Scan each sheet independently to find the header row and response/comments columns.
    A question that spans several rows with one option per row is returned with those options attached.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        refs = _load_csv(path)
    elif suffix in (".xlsx", ".xlsm"):
        refs = _load_xlsx(path)
    else:
        raise ValueError(
            f"Questions must be .csv or .xlsx, got {suffix!r}. "
            f"Export the questionnaire and try again."
        )

    if not refs:
        raise ValueError(f"No questions found in {path.name}.")
    return refs


def _load_csv(path: Path) -> list[QuestionRef]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"{path.name} is empty.")

    qcol = _header_index(rows[0], QUESTION_HEADERS)
    header_row, body_from = (1, 1) if qcol else (0, 0)
    if qcol is None:
        qcol = 1  # headerless: assume the first column is the question

    width = max(len(r) for r in rows)
    resp, comm = width + 1, width + 2

    out = []
    for i, r in enumerate(rows[body_from:], start=body_from + 1):
        if qcol > len(r):
            continue
        text = str(r[qcol - 1]).strip() if r[qcol - 1] is not None else ""
        if text:
            out.append(QuestionRef(text, "", i, resp, comm, header_row))
    return out


def _load_xlsx(path: Path) -> list[QuestionRef]:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), data_only=True)
    out: list[QuestionRef] = []

    for ws in wb.worksheets:
        header_row = qcol = None
        opt_col = resp_col = comm_col = None

        for r in range(1, min(ws.max_row, HEADER_SCAN_ROWS) + 1):
            values = [c.value for c in ws[r]]
            found = _header_index(values, QUESTION_HEADERS)
            if found:
                header_row, qcol = r, found
                opt_col = _header_index(values, OPTION_HEADERS)
                resp_col = _header_index(values, RESPONSE_HEADERS)
                comm_col = _header_index(values, COMMENT_HEADERS)
                break

        if qcol is None:
            logger.info("Sheet %r has no question column; skipped.", ws.title)
            continue

        if opt_col == resp_col:
            resp_col = None

        last = ws.max_column
        if resp_col is None:
            last += 1
            resp_col = last
        if comm_col is None:
            last += 1
            comm_col = last

        anchors = [
            r for r in range(header_row + 1, ws.max_row + 1)
            if ws.cell(r, qcol).value and str(ws.cell(r, qcol).value).strip()
        ]

        for i, row in enumerate(anchors):
            end = anchors[i + 1] - 1 if i + 1 < len(anchors) else ws.max_row
            text = str(ws.cell(row, qcol).value).strip()

            options: list[OptionRef] = []
            if opt_col and end > row:
                for r in range(row, end + 1):
                    v = ws.cell(r, opt_col).value
                    if v is not None and str(v).strip():
                        options.append(OptionRef(r, str(v).strip()))

            out.append(QuestionRef(
                text=text,
                sheet=ws.title,
                row=row,
                response_col=resp_col,
                comments_col=comm_col,
                header_row=header_row,
                options=_classify(text, options),
            ))

    wb.close()
    return out

def answer_batch(
    index: DocumentIndex,
    questions: list[QuestionRef] | list[str],
    provider: Provider,
    workers: int = DEFAULT_WORKERS,
    k: int = TOP_K,
    fetch_k: int = FETCH_K,
    mmr_lambda: float = MMR_LAMBDA,
    on_progress: Callable[[int, int], None] | None = None,
    retriever: str | None = None,
    rerank: str | None = None,
) -> BatchResult:
    """Answer every question, retrieval batched and generation concurrent.
    retriever and rerank choose the retrieval setup; None means the default.
    """
    refs: list[QuestionRef] = [
        q if isinstance(q, QuestionRef) else QuestionRef(str(q), "", i + 1, 1, 2)
        for i, q in enumerate(questions)
    ]
    n = len(refs)

    t_retrieval = time.time()
    hits = index.search_many([r.text for r in refs], k=k, fetch_k=fetch_k,
                             mmr_lambda=mmr_lambda, retriever=retriever, rerank=rerank)
    retrieval_s = time.time() - t_retrieval

    rows: list[BatchRow | None] = [None] * n
    done = 0

    def work(i: int) -> tuple[int, Answer]:
        return i, provider.answer(refs[i].prompt(), hits[i])

    t_gen = time.time()
    # max_workers is capped at n so a 3-question batch does not spin up 8 threads.
    with ThreadPoolExecutor(max_workers=max(1, min(workers, n))) as pool:
        for i, ans in pool.map(work, range(n)):
            rows[i] = BatchRow.build(i + 1, refs[i], ans, hits[i])
            done += 1
            if on_progress:
                on_progress(done, n)
    generation_s = time.time() - t_gen

    final = [r for r in rows if r is not None]
    lat = [r.latency_s for r in final]
    wall = retrieval_s + generation_s
    multi = [r for r, ref in zip(final, refs) if ref.is_multi]

    return BatchResult(
        rows=final,
        refs=refs,
        stats={
            "n_questions": n,
            "workers": max(1, min(workers, n)),
            "provider": provider.name,
            "model": provider.model,
            "cite_mode": provider.cite_mode,
            # Split so the summary can say which half the time went to. Retrieval
            # is one batched embedding pass; generation is N concurrent calls.
            "retrieval_s": round(retrieval_s, 2),
            "generation_s": round(generation_s, 2),
            "wall_clock_s": round(wall, 2),
            "questions_per_second": round(n / wall, 2) if wall else 0.0,
            "seconds_per_question": round(wall / n, 3) if n else 0.0,
            # Per-call latency (how long a worker waited)
            "latency_p50_s": _percentile(lat, 50),
            "latency_p95_s": _percentile(lat, 95),
            "latency_p99_s": _percentile(lat, 99),
            "latency_max_s": round(max(lat), 3) if lat else 0.0,
            "serial_call_time_s": round(sum(lat), 2),
            "cache_hits": sum(1 for r in final if r.cached),
            "abstained": sum(1 for r in final if r.abstained),
            "uncited_answers": sum(
                1 for r in final if not r.abstained and r.n_citations == 0
            ),
            "select_all_questions": len(multi),
            # A select-all whose verdicts did not parse falls back to one answer
            # on the question row. Reported so the fallback is never silent.
            "select_all_unparsed": sum(
                1 for r in multi if not r.option_verdicts and not r.abstained
            ),
            "input_tokens": sum(r.input_tokens for r in final),
            "output_tokens": sum(r.output_tokens for r in final),
            "total_usd": round(sum(r.cost_usd for r in final), 5),
        },
    )


# ------------------------------------------------------------------ output

COLUMNS = [
    "n", "question", "answer", "abstained", "citations", "n_citations",
    "source_files", "retrieved_files", "latency_s", "input_tokens", "output_tokens",
    "cost_usd", "cached",
]


def _write(ws, row: int, col: int, value) -> None:
    """Set a cell, resolving to the anchor when it falls inside a merged range."""
    for rng in ws.merged_cells.ranges:
        if rng.min_row <= row <= rng.max_row and rng.min_col <= col <= rng.max_col:
            row, col = rng.min_row, rng.min_col
            break
    ws.cell(row, col).value = value


def fill_workbook(source: str | Path, result: BatchResult,
                  out_path: str | Path | None = None) -> Path:
    """Write the answers into a copy of the questionnaire that was uploaded.
    """
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    source = Path(source)
    if source.suffix.lower() not in (".xlsx", ".xlsm"):
        raise ValueError(
            f"Answers can only be written back into .xlsx, got {source.suffix!r}."
        )

    # Not read_only: that mode cannot address cells or save.
    wb = load_workbook(str(source))

    for ref, row in zip(result.refs, result.rows):
        if ref.sheet not in wb.sheetnames:
            continue
        ws = wb[ref.sheet]

        # Label any column we had to add, so the file explains itself.
        for col, label in ((ref.response_col, "Response"),
                           (ref.comments_col, "Comments")):
            if ws.cell(ref.header_row, col).value in (None, ""):
                cell = ws.cell(ref.header_row, col)
                cell.value = label
                cell.font = Font(bold=True)
            ws.column_dimensions[get_column_letter(col)].width = 60

        if ref.is_multi and row.option_verdicts:
            for i, opt in enumerate(ref.options, 1):
                _write(ws, opt.row, ref.response_col,
                       row.option_verdicts.get(i, NOT_SPECIFIED))
                _write(ws, opt.row, ref.comments_col, row.citations)
        else:
            _write(ws, ref.row, ref.response_col, row.answer)
            _write(ws, ref.row, ref.comments_col, row.citations)

    wrap_cols = {q.response_col for q in result.refs} | {q.comments_col for q in result.refs}
    for ws in wb.worksheets:
        for r in ws.iter_rows():
            for c in r:
                if c.column in wrap_cols:
                    c.alignment = Alignment(wrap_text=True, vertical="top")

    detail = wb.create_sheet(_free_name(wb, "Answer detail"))
    detail.append(COLUMNS)
    for c in detail[1]:
        c.font = Font(bold=True)
    for row in result.rows:
        detail.append([getattr(row, c) for c in COLUMNS])
    detail.freeze_panes = "A2"

    meta = wb.create_sheet(_free_name(wb, "Run"))
    meta.append(["metric", "value"])
    for key, value in result.stats.items():
        meta.append([key, value])
    meta.column_dimensions["A"].width = 24
    meta.column_dimensions["B"].width = 40

    out = Path(out_path) if out_path else source.with_name(
        f"{source.stem}_answered.xlsx"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out))
    return out


def _free_name(wb, base: str) -> str:
    if base not in wb.sheetnames:
        return base
    i = 2
    while f"{base} {i}" in wb.sheetnames:
        i += 1
    return f"{base} {i}"


def write_results(result: BatchResult, path: str | Path) -> Path:
    """Export answers to CSV or XLSX, one row per question, input order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for r in result.rows:
                w.writerow([getattr(r, c) for c in COLUMNS])
    elif suffix == ".xlsx":
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = "Answers"
        ws.append(COLUMNS)
        for r in result.rows:
            ws.append([getattr(r, c) for c in COLUMNS])
        ws.freeze_panes = "A2"
        for col, width in (("B", 60), ("C", 90), ("E", 50), ("G", 30)):
            ws.column_dimensions[col].width = width

        meta = wb.create_sheet("Run")
        meta.append(["metric", "value"])
        for key, value in result.stats.items():
            meta.append([key, value])
        meta.column_dimensions["A"].width = 24
        meta.column_dimensions["B"].width = 40

        wb.save(str(path))
    else:
        raise ValueError(f"Output must be .csv or .xlsx, got {suffix!r}")

    return path