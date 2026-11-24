# Baseline results

Measured on 2026-11-21. Later changes are compared against these numbers.

## Setup

| | |
|---|---|
| Documents | the 6 files in `data/samples/`: NIST SP 800-63B-4 (PDF), the SP 800-53 Rev. 5 control catalog (XLSX), 4 SANS policy templates (DOCX) |
| Questions | `eval/golden_set.json`: 20 questions, 17 answerable and 3 the documents do not answer |
| Retrieval | `BAAI/bge-small-en-v1.5` embeddings, top 5 passages (`k=5`, `fetch_k=10`, `lambda=1.0`) |
| Answers | each model answers from the 5 retrieved passages only; the response cache is off |

Each run is one command, for example:

```
python -m scripts.run_eval data/samples --provider ollama --model qwen3:8b --no-cache
python -m scripts.run_eval data/samples --provider anthropic --model claude-haiku-5-5 --cite-mode native --no-cache
```

### How a question is scored

- **Correct:** an answerable question is correct when the answer contains every required term in `must_include`. An unanswerable question is correct when the model says the documents do not answer it.
- **Valid citations:** an answer's citations are valid when every passage it cites contains one of the question's source quotes (`gold_snippets`). One extra citation of a related but different passage makes the whole answer count as invalid. A refusal on an unanswerable question counts as valid when it cites nothing.
- **Latency:** the average time per answer, excluding retrieval.
- **Cost:** the total for all 20 questions, from the token counts the API reports. Local models cost $0.

## 1. First measurement (commit `c3aacdc`)

| model | correct /20 | valid citations /20 | avg latency | cost |
|---|---|---|---|---|
| llama3.1:8b | 12 | 10 | 3.15s | $0 |
| qwen3:8b | 15 | 14 | 12.65s | $0 |

Retrieval found a source passage in the top 5 for 70.6% of the answerable questions, with a mean reciprocal rank (MRR) of 0.465.

Raw results: `eval/runs/2026-11-21T17-52_ollama_llama3.1-8b.json` and `eval/runs/2026-11-21T17-57_ollama_qwen3-8b.json`.

## 2. Ingestion fix (commit `5d1d03b`)

The diagnosis of the first run found passages with almost no content ranking above real answers:

- **NIST pages that are one large table** left a prose passage holding only the running header and "Continued on next page". These matched any question that mentioned NIST's guidelines.
- **Boxed SHALL / SHALL NOT / MAY labels** in the NIST PDF were read as tiny tables. Those words were removed from the sentence around them, which reversed the p. 25 rule: "SHALL NOT require subscribers to change passwords periodically" became "require subscribers to change passwords periodically".
- **SANS title, date and sub-heading lines** became passages of their own.

The fix:

- ignores "tables" with fewer than 5 words;
- skips a page's prose when fewer than 15 words remain after removing the running header and page number;
- joins short label lines to the paragraph they introduce;
- adds tests in `tests/`.

Passages went from 1,708 to 1,666.

| model | correct /20 | valid citations /20 | avg latency |
|---|---|---|---|
| llama3.1:8b | 12 → 13 | 10 → 12 | 3.95s |
| qwen3:8b | 15 → 15 | 14 → 14 | 12.85s |

Retrieval rose from 70.6% to 76.5% of the answerable questions, and MRR from 0.465 to 0.484. On auth-04 (periodic password changes), the answering page now ranks 3rd instead of 10th. Before the fix, the header-only pages filled the top 5.

Raw results: `eval/runs/2026-11-21T19-44_ollama_llama3.1-8b.json` and `eval/runs/2026-11-21T19-51_ollama_qwen3-8b.json`.

## 3. All models on the same code

These runs use the code from the commit that adds this file. That commit also stops the Claude provider from sending `temperature`, which current Claude models reject.

Citations are requested one of two ways:

- **numbered:** the passages are numbered in the prompt and the model writes `[n]` markers.
- **built-in:** Anthropic's citations API is used, and each cited passage comes back with the answer.

| model | citations | correct /20 | valid citations /20 | avg latency | cost |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | numbered | 15 | 12 | 1.54s | $0.006 |
| Claude Haiku 5.5 | built-in | 15 | 14 | 1.97s | $0.009 |
| Claude Sonnet 5.5 | numbered | 15* | 11 | 2.00s | $0.112 |
| Claude Sonnet 5.5 | built-in | 15 | 12 | 3.48s | $0.192 |
| llama3.1:8b | numbered | 13 | 12 | 5.08s | $0 |
| qwen3:8b | numbered | 15 | 14 | 13.29s | $0 |

\* Sonnet's run file scores it 14. Its auth-04 answer ("The guidelines say not to require that passwords be changed arbitrarily…") is correct, but "not to require" was not yet one of the accepted phrasings. It has since been added to the golden set.

Retrieval is the same in every run: 76.5% hit rate, MRR 0.484.

Raw results, in table order:

| model | citations | file in `eval/runs/` |
|---|---|---|
| Claude Haiku 5.5 | numbered | `2026-11-21T20-59_anthropic_claude-haiku-5-5.json` |
| Claude Haiku 5.5 | built-in | `2026-11-21T21-02_anthropic_claude-haiku-5-5.json` |
| Claude Sonnet 5.5 | numbered | `2026-11-21T21-05_anthropic_claude-sonnet-5-5.json` |
| Claude Sonnet 5.5 | built-in | `2026-11-21T21-10_anthropic_claude-sonnet-5-5.json` |
| llama3.1:8b | numbered | `2026-11-21T21-17_ollama_llama3.1-8b.json` |
| qwen3:8b | numbered | `2026-11-21T21-29_ollama_qwen3-8b.json` |

**What the comparison shows:**

- **Every configuration fails the same 5 questions,** listed below. A larger or paid model does not recover them, because the passage with the answer is not retrieved.
- **The models handle a missing passage differently.** Claude says the sources do not answer the question. llama and qwen answer ctl-03 anyway, naming wrong controls.
- **Haiku 5.5 matches Sonnet 5.5 and qwen3:8b on correctness.** It is the fastest of the six and cost under one cent for all 20 questions.
- **Built-in citations gave more valid citations** for both Claude models, at about 1.5 times the tokens.
- **llama3.1:8b refuses 2 questions it had the answer for:** auth-05 (the answer passage ranked 1st) and ctl-04 (it ranked 5th).

## The 5 worst failures

These are the 5 questions every model got wrong. For each one, the answer was missing from the retrieved passages or only half there. No model misread a passage it had.

| question | what happened | cause |
|---|---|---|
| **auth-03**: session time-outs at the highest assurance level | Every model refused. The source passages rank 24th and 44th. | **Retrieval missed.** The question says "highest assurance level" and the document says "AAL3". The answering table passage also lacks its column headers. |
| **ctl-03**: how staff get only the access their job needs | Claude refused; llama and qwen named wrong controls (SA-21, PS-3(3), MA-5). AC-6 is not in the top 60. | **Retrieval missed.** The question never says "least privilege", the control's name. |
| **pol-04**: whether the data inventory covers data held by vendors | Every model refused. The answers (DTA-03, DTA-11 to DTA-13) rank 6th and lower. | **Retrieval missed.** The policy's general Scope and Purpose paragraphs rank above the specific safeguards. |
| **x-01**: which safeguard and which control cover screen lock | Every model refused. The answers rank 8th (AC-11) and 13th (CFG-08). | **Retrieval missed.** The answer spans two documents and one search is run, with the same Scope and Purpose problem. |
| **x-02**: hard-coded database passwords, in the SANS standard and in 800-53 | Most models answered the SANS half only; Sonnet with built-in citations refused. The SANS passage ranks 2nd; IA-5(7) is not in the top 60. | **Retrieval half missed.** One search for a two-document question finds only the SANS half. |
