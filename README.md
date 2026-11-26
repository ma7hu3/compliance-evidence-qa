# Document Q&A over Compliance Evidence

Ask questions against a folder of compliance policy documents (PDF, DOCX, XLSX)
and get an answer with a citation you can verify — page number for PDFs,
section for Word documents, sheet and cell range for spreadsheets.

The model layer is swappable: the same pipeline runs against a hosted Claude
model or a local open-weight model through Ollama, with no code change.

---

## Status

| Stage | State |
|---|---|
| Ingestion — PDF / DOCX / XLSX | done |
| Retrieval — embeddings, windowing, MMR re-ranking | done |
| Generation — grounded answers, citations, abstention | done |
| Streamlit UI — single question and batch questionnaire | done |
| Evaluation harness | done |
| Batch mode over a multi-sheet questionnaire | done |
| Local vs hosted model comparison | done |

---

## Prerequisites

| | version | check with |
|---|---|---|
| Git | any | `git --version` |
| Python | **3.11 to 3.14** | `python --version` |
| Ollama | any recent | `ollama --version` |

Requires **Python 3.11 to 3.14**. `src/providers/base.py` uses `typing.Self`,
and the pinned `numpy` has no prebuilt wheels for 3.15 yet. Python 3.12 is
recommended. If you use [uv](https://docs.astral.sh/uv/) (option B below), you
don't need to install Python yourself.

## Setup

Run these in a terminal — Windows PowerShell, macOS/Linux Terminal, or the
integrated terminal in VS Code.

**1. Clone**

```bash
git clone https://github.com/ma7hu3/compliance-evidence-qa.git
cd compliance-evidence-qa
```

**2–3. Virtual environment and dependencies**

Pick one option. Both produce the same `.venv` from `requirements.txt`.

*Option A: pip*

```bash
python -m venv .venv

.venv\Scripts\activate              # Windows PowerShell / cmd
source .venv/bin/activate           # macOS / Linux

pip install -r requirements.txt
```

If PowerShell says "running scripts is disabled on this system", allow local
scripts once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then
activate again.

*Option B: uv*

[uv](https://docs.astral.sh/uv/getting-started/installation/) downloads the
right Python itself and installs packages much faster:

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

With uv there is no need to activate the environment. Prefix the commands
below with `uv run`, for example `uv run streamlit run app.py` or
`uv run python -m scripts.try_retrieval ...`.

**4. Configure**

```bash
copy .env.example .env              # Windows
cp .env.example .env                # macOS / Linux
```

Only needed if you want to run the hosted provider:

```
ANTHROPIC_API_KEY=sk-ant-...
```

**5. Local models** (skip if using the hosted provider only)

Install [Ollama](https://ollama.com), make sure the server is running
(`ollama serve`, or the desktop app), and pull the models:

```bash
ollama pull llama3.1:8b
ollama pull qwen3:8b
```

`llama3.1:8b` is the default local model. `qwen3:8b` is optional: it is the
second local model in the local-vs-hosted comparison, selected with
`--model qwen3:8b` or `OLLAMA_MODEL=qwen3:8b` in `.env`.

**6. Embedding model** (optional, for offline use)

By default the pipeline resolves `BAAI/bge-small-en-v1.5` from huggingface.co on
first use and caches it. For an offline install, download the weights once:

```bash
python scripts/fetch_embedding_model.py
```

and add to `.env`:

```
EMBED_MODEL=models/bge-small-en-v1.5
```

**Run the app:**

```bash
streamlit run app.py
```

Tab 1 answers a single question with citations. Tab 2 takes a questionnaire
(CSV or XLSX) and returns the filled workbook.

### Try retrieval only

```bash
python -m scripts.try_retrieval data/samples "What must be done when a password is compromised?"
```

### Try the full pipeline

```bash
# free — runs against the local model
python -m scripts.try_answer data/samples "What must be done when a password is compromised?"

# hosted, with API-computed citations
python -m scripts.try_answer data/samples "..." --provider anthropic

# hosted, with self-reported citations, for a like-for-like comparison against local
python -m scripts.try_answer data/samples "..." --provider anthropic --cite-mode prompt
```

Both scripts accept a single file or a folder. A folder loads every supported
document under it.

### Evaluate and compare

```bash
# score one configuration against eval/golden_set.json; writes eval/runs/<timestamp>_<model>.json
python -m scripts.run_eval data/samples --provider anthropic --no-cache

# re-score any run files against the current golden set and compare them
python -m scripts.compare_runs eval/runs/A.json eval/runs/B.json
```

---

## Repository layout

```
app.py
requirements.txt
.env.example
src/
  chunks.py                    Chunk dataclass, citation rendering, text splitting
  ingestion/
    __init__.py                load_document() — dispatch by extension
    pdf_loader.py              pdfplumber; tables extracted separately from prose
    docx_loader.py             true reading order via the document body XML
    xlsx_loader.py             row chunks with sheet + cell-range locators
  retrieval.py                 embedding, windowing, MMR, DocumentIndex
  prompts.py                   the grounded prompt, refusal contract, citation parsing
  usage.py                     token/cost accounting and the usage log
  providers/
    __init__.py                get_provider() factory
    base.py                    Answer / Citation / Usage, Provider protocol, response cache
    anthropic_provider.py      hosted; native or prompt citations
    ollama_provider.py         local; prompt citations
  batch.py                     questionnaire parsing, parallel run, workbook write-back
  evaluation.py                golden-set scoring: headline metric, citations, abstention, intervals
scripts/
  fetch_embedding_model.py     download embedding weights for offline use
  try_retrieval.py             inspect what retrieval returns
  try_answer.py                end-to-end question → answer → citations → cost
  run_eval.py                  score one configuration against the golden set
  compare_runs.py              re-score run files and compare them with intervals and paired tests
  run_batch.py                 answer a questionnaire, write the filled workbook
  sweep.py                     retrieval parameter grid, no model in the loop
data/
  samples/                     sample policy documents
eval/
  golden_set.json              20 questions with expected answers and source quotes
  baseline.md                  results per model, and the worst failures explained
  runs/                        raw results of each run_eval.py run
  sweeps/                      raw results of each sweep.py run
tests/                         loader and provider tests (pytest)
cache/                         embedding and response caches (gitignored)
models/                        downloaded embedding weights (gitignored)
```

---

## How it works

```
document(s) → chunks with locators → embedding windows → MMR retrieval
                                                              ↓
                         answer + citations ← model ← top-k chunks
```

**Ingestion** produces `Chunk` objects that carry both text and a locator. The
locator is format-specific: `{"page": 4}`, `{"section": "Safeguards",
"paragraph": 11}`, `{"sheet": "Sheet1", "cell_range": "A18:E18"}` and
`Chunk.citation()` renders it for a human. Citations are built from metadata
captured at parse time.

**Retrieval** embeds with `BAAI/bge-small-en-v1.5` (MIT, 384 dims, runs on CPU).
Because that model truncates at 512 tokens and some spreadsheet rows are longer,
long chunks are split into overlapping windows for embedding only; a window
hit returns its whole parent chunk. Results are re-ranked with MMR to avoid returning five
near-copies of the same paragraph.

The retrieval defaults are `k=8, fetch_k=10, lambda=1.0, granularity=chunk`.
A 27-combination sweep (`scripts/sweep.py`, retrieval only) over
`eval/golden_set.json` finds `lambda=1.0` best at every `k`, so MMR is
implemented and measured but its diversity term is off by default. `k=8`
retrieves a source passage for 88% of the answerable questions, against 76% at
`k=5`, at the cost of three more passages in every prompt. Sweep results are in
`eval/sweeps/`; model results at both settings are in `eval/baseline.md`.

**Generation** sends the retrieved chunks and one shared prompt to whichever
provider was selected, then maps the model's citations back onto real `Chunk`
objects.

## Batch performance

Measured on llama3.1:8b via Ollama, 150 questions over a 456-chunk corpus.

| workers | questions/s | generation wall | speed-up | parallel efficiency | p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| 1  | 0.32 | 461.5s | 1.00x | 100% | 2.79s  | 4.63s  | 6.90s  |
| 4  | 1.03 | 145.6s | 3.17x | 79%  | 3.35s  | 7.27s  | 10.88s |
| 8  | 1.09 | 137.3s | 3.36x | 42%  | 6.80s  | 12.83s | 14.68s |
| 16 | 1.09 | 137.3s | 3.36x | 21%  | 13.38s | 23.12s | 24.23s |

End to end, including a 19s index build, 150 questions took 158 seconds at 8
workers against 485 seconds serial. Retrieval for all 150 is 0.7s.

### What makes it fast

1. **Batched query embedding.** All 150 questions go through the embedding model
   in one forward pass rather than 150 sequential calls. Retrieval for the whole
   batch is 0.7s.
2. **Thread pool over generation.** The calls are I/O-bound on a socket, so
   threads suffice, no process pool or async rewrite.
3. **Index built once and shared** across all 150 questions and across both
   tabs of the app.
4. **Per-window embedding cache**, keyed on window text rather than the
   document set.
5. **Content-addressed answer cache**, keyed on provider, model, cite mode,
   prompt version, question and the full text of every retrieved chunk. Re-runs
   are nearly free: after an interrupted batch, only the questions that did not
   complete are paid for.

### What it is not

The batch path is a synchronous run and not a job. There is no queue, no job id and
no persisted partial state: results are held in memory and written once at the
end. `ThreadPoolExecutor.map` also propagates the first exception, so a single
failed call tears down the pool and loses the in-memory rows. Having the answer cache
softens this, since a re-run replays completed questions for free, but it is not
a substitute for per-question error isolation.

### Where it stops scaling

Throughput plateaus at 3.36x. `OLLAMA_NUM_PARALLEL` defaults to 4, so the
server runs four generations concurrently and queues the rest: going from 8 to 16
workers buys 0.03 seconds of wall clock and doubles p50 latency from 6.8s to
13.4s.

The ceiling is the inference server, not the batch design. Against the same code
at 8 workers, latency inflation over each model's own serial baseline was:

| | serial p50 | at 8 workers | inflation |
|---|---|---|---|
| llama3.1:8b (Ollama) | 2.71s | 6.58s | +143% |
| Claude Haiku (hosted) | 1.11s | 1.29s | +16% |

Both runs held 7.6 of 8 workers in flight. The local calls spend that time queued
behind four GPU slots; the hosted calls barely queue at all. If the local model
were the only option, the natural fix would be `OLLAMA_NUM_PARALLEL` or vLLM's continuous
batching.

### Running the benchmark

    python -m scripts.run_batch data/samples questions.xlsx \
        --no-cache --workers 8

---

## Questionnaire round-trip

Batch mode takes the customer's own workbook and gives the same workbook back
with the answers in it.

- **Every sheet is parsed**, not just the first. Tested on a 103-question,
  15-sheet workbook.
- **Each sheet's own Response and Comments columns are located by header**, so
  the answers land in the columns the customer already uses.
- **"Select all that apply" questions are answered per option.** The options are
  read out of the adjacent column, the model is asked for one verdict per option
  in a fixed format, and a regex parses `<n>: Yes|No|Not specified - <reason>`
  back onto the right rows. `Not specified` is a distinct verdict from `No`.
- **Two sheets are appended**: `Answer detail` (citations, source files, latency,
  tokens per question) and `Run` (configuration and throughput), so the sheet
  carries its own provenance.

Output is written as `<original stem>_answered.xlsx`.

## Evaluation

Every configuration is scored on `eval/golden_set.json`: 20 questions, 17 the
documents answer and 3 they do not. Scoring is deterministic: required terms
in the answer, and gold source quotes in the cited passages. No model grades
another model.

| metric | what it measures | why a compliance team cares |
|---|---|---|
| **correct and cited** (headline) | the answer has every required part and every citation points at a passage holding the evidence; for an unanswerable question, the model declines and cites nothing | an answer the team can paste into a questionnaire and defend to an auditor |
| answer correct | every required part is in the answer, whatever was cited | the facts are right |
| parts found | the share of required parts present, for questions that ask for more than one thing | how close a partly right answer came |
| citation precision | the share of an answer's citations that point at a passage holding the evidence; the headline requires all of them | a reviewer can check the answer in one click |
| hit@k, MRR | whether a passage with the evidence was retrieved, and how high it ranked | the model cannot answer from evidence it never sees; this is where most wrong answers start |
| correct refusals | the model declines a question the documents do not answer | the system does not invent a policy the company does not have |
| false refusals | the model declines a question the documents do answer | each one is a question the team must research by hand |
| cost, latency | total USD per run, average seconds per answer | what a 300-question questionnaire costs and how long it takes |

**Why the headline is strict.** A right answer citing the wrong page still
costs a reviewer time and can fail an audit, so it does not count. The metric
is also harsh in one known way: each question lists only one or two gold
passages, so citing a second passage that also supports the answer counts as
an invalid citation.

**How much 20 questions can tell apart.** Each rate is reported with a 95%
Wilson interval, and two configurations are compared with an exact McNemar
test on the questions where they disagree. On 20 questions an interval is
about ±20 points wide, so most differences between configurations are within
noise. Results and the worst failures are in `eval/baseline.md`.

## Design decisions

### Citations are mapped

The model never writes a page number. In prompt mode it emits `[2]`, an index
into the source list we gave it; we map that index back to the chunk and render
the citation from the metadata captured at parse time. Out-of-range indices are
dropped. A citation therefore cannot point at a document that was not retrieved,
regardless of what the model writes.

### Two citation mechanisms

`--cite-mode native` uses Anthropic's Citations API. Each retrieved chunk is
sent as its own `document` block, and the API returns `content_block_location`
objects whose `document_index` points back at the chunk, plus the exact
`cited_text` span. This is attribution the API computes — the model cannot claim
it used a source it did not.

`--cite-mode prompt` numbers the sources in plain text and parses `[n]` markers.
Ollama has no native citation support, so this is the only mechanism available
locally.

Anthropic supports both on purpose. If the hosted path only ever ran in native
mode, a hosted-vs-local comparison would confound two variables — model quality
*and* citation mechanism. Running Anthropic in prompt mode isolates the model.
Native mode is then an extra configuration rather than the baseline.

### Abstention is a feature

The prompt requires one exact sentence when the sources do not contain the
answer. `is_abstention()` matches it back after normalising case and
punctuation. Fixed wording is what makes abstention measurable: "did it refuse?"
becomes a boolean instead of a judgement call. An abstention that still carries
citations has them cleared — it did not use them.

An empty retrieval result abstains without calling the model at all. Sending an
empty source list only buys an invented answer, and it costs money.

### Ingestion reports failures

An unreadable file inside a folder is collected and reported, not raised — one
corrupt PDF cannot kill a whole folder run — and never silently skipped. The
`load_document` dispatcher re-raises loader exceptions with the filename
attached, so a failure is always attributable to a file.

### Cost control

- **Response cache** keyed on provider, model, prompt version, question and the
  full text of every retrieved chunk. Chunk *text* is in the key, not just chunk
  ids, because re-ingesting a document can change a chunk's content while its id
  stays the same — serving a cached answer for text that no longer exists would
  be a silent correctness bug.
- **Usage log** at `logs/usage.jsonl` — tokens, computed USD, latency and cache
  hit/miss per call. `src.usage.summarise()` totals it, optionally per provider.
- **Local by default.** `get_provider()` returns Ollama unless told otherwise,
  so development costs nothing and the hosted key is spent only when you ask
  for it.

Pricing used for cost tracking (`PRICES` in `src/usage.py`), in USD per million
input/output tokens: `claude-haiku-5-5` $0.10/$0.50 (prompts up to 100K
tokens), `claude-sonnet-5-5` $2/$10, `claude-opus-5-5` $4/$20, and the older
`claude-haiku-4-5-20251001` $1/$5, `claude-sonnet-5` $2/$10 and `claude-opus-5`
$5/$25.

### Offline deployment

`scripts/fetch_embedding_model.py` writes the embedding weights into `models/` so the app
never resolves them from huggingface.co at runtime. The weights are MIT-licensed
and redistributable inside a deployment bundle.

---

## Sample documents

`data/samples/` holds six public documents:

| File | Source |
|---|---|
| `NIST.SP.800-63B-4.pdf` | NIST SP 800-63B-4, *Digital Identity Guidelines: Authentication and Authenticator Management*. https://doi.org/10.6028/NIST.SP.800-63B-4 |
| `sp800-53r5-control-catalog.xlsx` | Control catalog of NIST SP 800-53 Rev. 5, *Security and Privacy Controls for Information Systems and Organizations*. https://doi.org/10.6028/NIST.SP.800-53r5 |
| `sans_*.docx` (four files) | SANS Institute security policy templates. https://www.sans.org/information-security-policy/ |
