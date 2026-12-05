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
| Retrieval comparison — BM25, hybrid, larger embedder, two rerankers, whole corpus | done |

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

# another retrieval setup: bm25 | hybrid, optionally reranked by bge | jev (jev needs TYPESAFE_API_KEY)
python -m scripts.run_eval data/samples --provider anthropic --retriever hybrid --rerank jev

# no retrieval: every passage in a cached prompt; --estimate prints the cost first
python -m scripts.run_eval data/samples --provider anthropic --whole-corpus --estimate

# compare retrieval setups with no model in the loop
python -m scripts.compare_retrieval data/samples --golden eval/golden_set.json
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
  retrieval.py                 embedding, windowing, MMR, BM25, hybrid fusion, DocumentIndex
  rerankers.py                 second-stage rerankers: bge cross-encoder, Jev
  jev.py                       Jev request wording, request building and response cache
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
  compare_retrieval.py         compare retrieval setups with no model in the loop
  add_candidates.py            add passages new setups surface to the label files, for judging
  pool_candidates.py           pool candidate evidence passages for a frozen question
  check_golden.py              check every gold quote, answer term and label against the corpus
  audit_sheet.py               draw the random hand-check sample and score the marked sheet
  run_batch.py                 answer a questionnaire, write the filled workbook
  sweep.py                     retrieval parameter grid, no model in the loop
data/
  samples/                     sample policy documents
  conflict/                    superseded NIST SP 800-63B-3, conflict test only
eval/
  golden_set.json              120 questions with expected answers and evidence quotes
  conflict_set.json            12 questions whose answer changed between 800-63B-3 and B-4
  labels/                      every pooled candidate passage and its relevance judgment
  audit/                       the 25-question hand-check sheet
  baseline.md                  results per model, and the worst failures explained
  runs/                        raw results of each run_eval.py run
  retrieval/                   raw results of each compare_retrieval.py run
  sweeps/                      raw results of each sweep.py run
tests/                         loader and provider tests (pytest)
cache/                         embedding, response and Jev caches (gitignored)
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
A 27-combination sweep (`scripts/sweep.py`, retrieval only) over the original
20 questions of `eval/golden_set.json` finds `lambda=1.0` best at every `k`, so
MMR is implemented and measured but its diversity term is off by default. On
those 20, `k=8` retrieves a source passage for 88% of the answerable questions,
against 76% at `k=5`, at the cost of three more passages in every prompt. On
the full 120-question set, `k=8` retrieves one for 80%. Sweep results are in
`eval/sweeps/`; model results at both settings are in `eval/baseline.md`.

Optionally, the top 50 passages from embedding and BM25 search together can
be reranked by TypeSafe's Jev, which asks, for each passage, whether it states
a fact needed to answer the question. It raises that 80% to 96% (see
"Retrieval comparison" below). It is a paid service, off by default, and
offered only when `TYPESAFE_API_KEY` is set: a checkbox in the app's sidebar,
or `--rerank jev` in `scripts/run_batch.py`.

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

Every configuration is scored on `eval/golden_set.json`: 120 questions, 102 the
documents answer and 18 they do not. They cover single-fact lookups, two-part
questions, answers that span passages or documents, paraphrased questions,
and near misses the documents almost answer. Scoring is deterministic:
required terms in the answer, and gold evidence quotes in the cited passages.
No model grades another model.

| metric | what it measures | why a compliance team cares |
|---|---|---|
| **correct and cited** (headline) | the answer has every required part and every citation points at a passage holding the evidence; for an unanswerable question, the model declines and cites nothing | an answer the team can paste into a questionnaire and defend to an auditor |
| answer correct | every required part is in the answer, whatever was cited | the facts are right |
| parts found | the share of required parts present, for questions that ask for more than one thing | how close a partly right answer came |
| citation precision | the share of an answer's citations that point at a passage holding the evidence; the headline requires all of them | a reviewer can check the answer in one click |
| hit@k, MRR | whether a passage with the evidence was retrieved, and how high it ranked | the model cannot answer from evidence it never sees; this is where most wrong answers start |
| context recall | the share of an answer's required parts with at least one evidence passage among those retrieved | a two-part answer can only be complete if both parts' evidence was found |
| nDCG@8 | how high all the evidence passages rank in the top 8, not only the first | evidence near the top is what the model weighs most and what a reviewer checks first |
| correct refusals | the model declines a question the documents do not answer | the system does not invent a policy the company does not have |
| false refusals | the model declines a question the documents do answer | each one is a question the team must research by hand |
| cost, latency | total USD per run, average seconds per answer | what a 300-question questionnaire costs and how long it takes |

**Why the headline is strict.** A right answer citing the wrong page still
costs a reviewer time and can fail an audit, so it does not count. The metric
is also harsh in one known way: a supporting passage that none of the
labelling searches found, or one judged to give only background, counts as an
invalid citation.

**How the evidence was labelled.** For each question, candidate passages were
pooled from three searches (the embedding model's top 20, BM25's top 20, and
an exact search for the question's key terms) and every one was judged by
hand: 4,501 passages, of which 201 state a fact the answer needs. When other
retrieval setups were compared, every passage they ranked in their top 8, or
that an answer cited, was judged the same way, so a new method is not
penalised for passages nobody looked at: 430 more passages, 7 of them
relevant. Questions were frozen before any search ran on them. `scripts/check_golden.py` checks
that every quote matches exactly one passage and that no required answer term
appears in its own question.

**Who wrote the questions.** The 100 questions added to the original 20, and
the evidence labels for all 120, were drafted with an AI assistant, Claude
Opus 5.5, which is not one of the configurations tested. A person checked 25
of the new questions, drawn at random with a fixed seed, for fair wording, a
correct expected answer and supporting evidence: all 25 passed on all three
checks (100% agreement). Because the drafting model and two of the tested
models are from the same family, the questions may suit the way Claude models
read and phrase things. The local models are the only control for that.

**How much 120 questions can tell apart.** Each rate is reported with a 95%
Wilson interval, and two configurations are compared with an exact McNemar
test on the questions where they disagree. On 120 questions an interval is
about ±9 points wide, and two runs of the same configuration differ by about
3 points from the model's wording alone. Among models and citation modes, two
differences are significant: built-in citations beat numbered ones for Haiku
5.5 (p = 0.012), and Sonnet 5.5 with built-in citations beats Haiku 5.5 with
numbered ones (p < 0.001). The model itself matters less: with the same
citation mode, Sonnet and Haiku are not significantly different. Among
retrieval setups, one difference is significant: Jev reranking (p = 0.004,
below). Results and the worst failures are in `eval/baseline.md`.

**Conflicting sources.** `eval/conflict_set.json` asks 12 questions whose
answer changed between NIST SP 800-63B-3 and 800-63B-4, with both versions
indexed. The Claude models give both the old and the current rule on 4–6 of
the 12, which leaves the call to the reviewer. They give only the superseded
rule once, where retrieval surfaced only the old passage. The local models do
that on 3 questions, and point out the conflict at most once. With Jev
reranking, Haiku 5.5 gives the current rule there too, and no answer is stale.

### Retrieval comparison

Five alternatives to today's retrieval were measured on the same 120 questions,
first without a model, then with Haiku 5.5 (built-in citations) answering from
each. A sixth, the whole corpus in the prompt, tests whether retrieval is
needed at all. Details are in `eval/baseline.md`, section 7.

| retrieval | evidence in top 8 | context recall | correct and cited (Haiku 5.5) | paired p against today |
|---|---|---|---|---|
| today: bge-small embeddings | 0.804 | 0.733 | 0.583 [0.494, 0.668] | - |
| BM25 | 0.578 | 0.527 | 0.500 [0.412, 0.588] | 0.099 |
| hybrid (embeddings + BM25) | 0.716 | 0.669 | 0.558 [0.469, 0.644] | 0.711 |
| bge-base embeddings | 0.804 | 0.750 | 0.658 [0.570, 0.737] | 0.108 |
| hybrid + bge-reranker-base | 0.775 | 0.703 | 0.608 [0.519, 0.691] | 0.711 |
| hybrid + Jev reranking | 0.961 | 0.931 | 0.733 [0.648, 0.804] | 0.004 |
| whole corpus, no retrieval (numbered citations) | - | - | 0.492 [0.404, 0.580] | 0.868 against today with numbered citations |

- **Only Jev reranking is a significant improvement.** It finds evidence for
  96% of answerable questions, against 80%, and Haiku's correct and cited
  answers rise from 0.583 to 0.733 (27 questions against 9). Haiku also
  declines 4 answerable questions instead of 21. Jev adds $0.088 for 120
  questions and about 0.3 s per question.
- **No free setup is significantly better,** so the app's default retrieval
  is unchanged. A larger embedding model comes closest (p = 0.108).
- **The whole corpus finds answers but loses citations.** Haiku answers 91%
  of answerable questions correctly from all 1,666 passages, the most of any
  setup, but it often cites the wrong source number, so only 0.492 are
  correct and cited. It costs 44 times as much. Retrieval is needed for
  answers a reviewer can trace, not for finding them.

### Recommendation

**Use Claude Haiku 5.5 with built-in citations, and add Jev reranking if a
TypeSafe key is available.** With Jev, Haiku's headline, correct and cited,
is 0.733 [0.648, 0.804] on 120 questions, against 0.583 [0.494, 0.668]
without it (27 questions against 9, p = 0.004). A 300-question questionnaire
costs about $0.42 ($0.20 Haiku, $0.22 Jev), and each answer takes about 2.7 s.
It declines 4 of 102 answerable questions, and declines all 18 it should.

Without a TypeSafe key, the default retrieval with Haiku 5.5 and built-in
citations scores 0.583. That beats Haiku with numbered citations (10
questions against 1, p = 0.012) for about $0.19 per questionnaire.

On Jev's retrieval, Sonnet 5.5 scores 0.808, but its lead over Haiku is 14
questions against 5 (p = 0.064), and it costs about $4.29 per questionnaire.
On the default retrieval, its lead was 9 against 3 (p = 0.146).

Where documents may not leave the network, use qwen3:8b. Its headline of 0.517
is not significantly below Haiku's: Haiku alone is right on 18 questions, and
qwen alone on 10 (p = 0.185). It declines the
fewest answerable questions (13), but it answered one question it should have
declined, and it takes 15.68 s per answer.

What would change this:

- **Sonnet's lead becoming significant on Jev's retrieval.** At p = 0.064 on
  120 questions it is close. If a larger question set shows Sonnet with
  built-in citations beating Haiku at p < 0.05, the extra $3.87 per
  questionnaire buys a measurable gain.
- **A free retrieval setup beating today's.** The bge-base embedding model
  (0.658, p = 0.108) would become the default if a larger set showed it
  significantly better, since it needs no key and runs on CPU.
- **Citation errors with Jev.** 21 of its right answers still carry a
  citation that does not hold the evidence, often an extra one for a side
  remark. A citation mechanism that drops those would raise the headline
  without any change to retrieval.
- **A cheaper or local model inside Haiku's interval** with no significant
  paired loss and no wrong answers on unanswerable questions.
- **A drop in correct refusals** for any configuration. An invented policy
  costs more than a declined question.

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

`data/conflict/` holds one superseded document, used only by the conflict test:

| File | Source |
|---|---|
| `NIST.SP.800-63b.pdf` | NIST SP 800-63B-3 (2017, withdrawn), the version 800-63B-4 replaced. https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf |
