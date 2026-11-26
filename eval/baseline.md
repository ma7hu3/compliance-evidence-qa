# Baseline results

Measured on 2026-11-21. Later changes are compared against these numbers.

## Setup

| | |
|---|---|
| Documents | the 6 files in `data/samples/`: NIST SP 800-63B-4 (PDF), the SP 800-53 Rev. 5 control catalog (XLSX), 4 SANS policy templates (DOCX) |
| Questions | `eval/golden_set.json`: 20 questions, 17 answerable and 3 the documents do not answer |
| Retrieval | `BAAI/bge-small-en-v1.5` embeddings, `fetch_k=10`, `lambda=1.0`; top 5 passages (`k=5`) in sections 1–3, top 8 (`k=8`) in sections 4 and 5 |
| Answers | each model answers from the retrieved passages only; the response cache is off |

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

## 4. Eight passages per question (`k=8`)

The retrieval sweep (`eval/sweeps/2026-11-24T12-00_retrieval.md`) found that 8 passages retrieve a source passage for 88.2% of the answerable questions, against 76.5% with 5 (MRR 0.501 against 0.484). These runs check whether the models turn that into correct answers. The commit that adds this section makes `k=8` the default, and fixes two problems that a first set of `k=8` runs on commit `1d232b9` exposed:

- **Scoring missed quoted phrases.** An answer that wrote `not to "require that passwords be changed..."` was scored as missing "not to require". Double quote marks are now removed before the required terms are matched. Re-scoring the run files from sections 1–3 with this change alters none of their numbers.
- **qwen3:8b could run out of output tokens while thinking.** The limit was 1,024 tokens. On auth-01, qwen spent all of them thinking and returned an empty answer. The limit is now 4,096. The longest qwen answer in the run below used 1,211.

Sonnet 5.5 was not re-run.

| model | citations | correct /20, k=5 → k=8 | valid citations /20 | avg latency | cost |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | numbered | 15 → 16 | 12 → 12 | 1.54s → 1.65s | $0.006 → $0.009 |
| Claude Haiku 5.5 | built-in | 15 → 16 | 14 → 15 | 1.97s → 1.94s | $0.009 → $0.012 |
| llama3.1:8b | numbered | 13 → 12 | 12 → 13 | 5.08s → 4.66s | $0 |
| qwen3:8b | numbered | 15 → 16 | 14 → 14 | 13.29s → 15.10s | $0 |

**What changed:**

- **pol-04 is now answered** by both Haiku runs and by qwen3:8b. Its answer passage ranks 6th, so `k=5` never included it. llama3.1:8b still refuses it.
- **x-01 still fails everywhere.** AC-11 now ranks inside the top 8, but CFG-08 ranks 13th, and the answer needs both.
- **llama3.1:8b now refuses auth-04,** although the answer passage ranks 3rd in both settings. With 8 passages it says the sources do not answer the question.
- **Extra citations cost some answers their valid citations.** With more passages to choose from, models sometimes cite a related passage as well, such as p. 60 next to p. 59 on auth-05, or the SP 800-53 row next to the NIST page on auth-02.
- **Every prompt is about 50% longer.** Haiku with numbered citations went from 44,356 to 67,928 input tokens for the 20 questions.

**Claude results vary slightly between runs.** Current Claude models do not accept `temperature`, so the same passages can produce slightly different answers. Between the two `k=8` runs of Haiku with numbered citations, the auth-04 answer was worded differently. Between the two runs with built-in citations, one citation differed. A change of one question in a Claude row is within this variation. llama3.1:8b and qwen3:8b run at temperature 0.

Raw results:

| model | citations | `k=8` on `1d232b9`, before the two fixes | `k=8` with the fixes (the table above) |
|---|---|---|---|
| Claude Haiku 5.5 | numbered | `2026-11-24T13-33_anthropic_claude-haiku-5-5.json` | `2026-11-24T15-25_anthropic_claude-haiku-5-5.json` |
| Claude Haiku 5.5 | built-in | `2026-11-24T13-35_anthropic_claude-haiku-5-5.json` | `2026-11-24T15-28_anthropic_claude-haiku-5-5.json` |
| llama3.1:8b | numbered | `2026-11-24T13-38_ollama_llama3.1-8b.json` | `2026-11-24T15-32_ollama_llama3.1-8b.json` |
| qwen3:8b | numbered | `2026-11-24T13-45_ollama_qwen3-8b.json` | `2026-11-24T15-40_ollama_qwen3-8b.json` |

## 5. Headline metric with confidence intervals

Sections 1–4 count a question as correct when the answer holds every required term. From here the headline metric is stricter: **correct and cited**. An answerable question counts only when the answer has every required part and every citation points at a passage holding a gold quote. An unanswerable question counts when the model declines and cites nothing. The README's Evaluation section explains each metric.

Two questions named their own answer, which let retrieval match on the name. They now read the way someone who does not know the control would ask:

| question | before | now |
|---|---|---|
| ctl-01 | Which control is titled Vulnerability Monitoring and Scanning? | Which control covers regularly checking our systems for known security weaknesses? |
| ctl-05 | Under AC-2(3), in which situations do user accounts have to be disabled? | When does the control catalog require user accounts to be switched off? |

The required terms and gold quotes are unchanged. When older run files are re-scored, these two rows are left out, because those runs answered the old wording.

All six configurations were re-run at `k=8` on the reworded set, including Sonnet 5.5, which had only been run at `k=5`. The tables come from:

```
python -m scripts.compare_runs eval/runs/2026-11-26T16-59_anthropic_claude-haiku-5-5.json eval/runs/2026-11-26T17-01_anthropic_claude-haiku-5-5.json eval/runs/2026-11-26T17-03_anthropic_claude-sonnet-5-5.json eval/runs/2026-11-26T17-06_anthropic_claude-sonnet-5-5.json eval/runs/2026-11-26T17-10_ollama_llama3.1-8b.json eval/runs/2026-11-26T17-18_ollama_qwen3-8b.json
```

Rates are out of all 20 questions for the headline, and out of the 17 answerable ones for answer correct, parts found and hit@k. Brackets give the 95% Wilson interval. "numbered" is `prompt` citations and "built-in" is `native`.

| model | citations | correct and cited | answer correct | parts found | hit@k | correct refusals | cost (USD) | avg latency (s) |
|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | numbered | 0.450 [0.258, 0.658] | 0.706 | 0.735 | 0.824 [0.590, 0.938] | 3/3 | 0.0089 | 1.64 |
| Claude Haiku 5.5 | built-in | 0.550 [0.342, 0.742] | 0.765 | 0.794 | 0.824 [0.590, 0.938] | 3/3 | 0.0122 | 2.07 |
| Claude Sonnet 5.5 | numbered | 0.400 [0.219, 0.613] | 0.706 | 0.735 | 0.824 [0.590, 0.938] | 3/3 | 0.1586 | 2.08 |
| Claude Sonnet 5.5 | built-in | 0.650 [0.433, 0.819] | 0.706 | 0.706 | 0.824 [0.590, 0.938] | 3/3 | 0.2431 | 3.16 |
| llama3.1:8b | numbered | 0.550 [0.342, 0.742] | 0.471 | 0.529 | 0.824 [0.590, 0.938] | 3/3 | 0 | 6.28 |
| qwen3:8b | numbered | 0.450 [0.258, 0.658] | 0.647 | 0.676 | 0.824 [0.590, 0.938] | 3/3 | 0 | 19.76 |

Each configuration against Claude Haiku 5.5 with numbered citations, on the headline metric. The exact McNemar test uses only the questions where the two disagree:

| configuration | right only in Haiku, numbered | right only in this one | p |
|---|---|---|---|
| Claude Haiku 5.5, built-in | 0 | 2 | 0.5 |
| Claude Sonnet 5.5, numbered | 1 | 0 | 1.0 |
| Claude Sonnet 5.5, built-in | 0 | 4 | 0.125 |
| llama3.1:8b, numbered | 2 | 4 | 0.688 |
| qwen3:8b, numbered | 1 | 1 | 1.0 |

**What the tables show:**

- **No difference between configurations is statistically significant.** Every headline interval overlaps every other, and the lowest paired p is 0.125. That is Sonnet 5.5 with built-in citations, which got 4 questions right that Haiku with numbered citations did not, and none the other way. Twenty questions cannot separate these configurations.
- **Built-in citations score higher than numbered for both Claude models**: Haiku 0.45 → 0.55 and Sonnet 0.40 → 0.65. Answer correctness hardly moves, so the gap comes mostly from citation validity, as in sections 3 and 4. The direction is consistent, but it is not significant on this set.
- **llama3.1:8b has the lowest answer correctness (0.471) but a middling headline (0.55).** It declines 6 answerable questions, the most of any configuration, but all 8 of its correct answers are validly cited.
- **Sonnet 5.5 costs 18–20 times as much as Haiku 5.5** with the same citation mode: $0.16–0.24 against $0.009–0.012 for the 20 questions.
- **Every configuration declined all 3 unanswerable questions.**

**The reworded questions:**

- **ctl-01 now fails everywhere.** RA-5 is no longer retrieved in the top 8, so hit@k drops from 15/17 to 14/17. Only the old wording, which quoted the control's title, found it.
- **ctl-05 is answered correctly everywhere, but only llama3.1:8b passes the headline.** The AC-2(3) row still ranks 2nd. The other five configurations also cite the AC-2 parent row, ranked 1st, which also bears on the answer but is not a listed gold passage. This is the harshness the README describes: a second supporting passage counts as an invalid citation.

Raw results, in table order:

| model | citations | file in `eval/runs/` |
|---|---|---|
| Claude Haiku 5.5 | numbered | `2026-11-26T16-59_anthropic_claude-haiku-5-5.json` |
| Claude Haiku 5.5 | built-in | `2026-11-26T17-01_anthropic_claude-haiku-5-5.json` |
| Claude Sonnet 5.5 | numbered | `2026-11-26T17-03_anthropic_claude-sonnet-5-5.json` |
| Claude Sonnet 5.5 | built-in | `2026-11-26T17-06_anthropic_claude-sonnet-5-5.json` |
| llama3.1:8b | numbered | `2026-11-26T17-10_ollama_llama3.1-8b.json` |
| qwen3:8b | numbered | `2026-11-26T17-18_ollama_qwen3-8b.json` |

## The 5 worst failures

These are the 5 questions every model got wrong at `k=5` (section 3). Section 4 recovers pol-04 for three of the four models it re-ran; the other four still fail. For each one, the answer was missing from the retrieved passages or only half there. No model misread a passage it had.

| question | what happened | cause |
|---|---|---|
| **auth-03**: session time-outs at the highest assurance level | Every model refused. The source passages rank 24th and 44th. | **Retrieval missed.** The question says "highest assurance level" and the document says "AAL3". The answering table passage also lacks its column headers. |
| **ctl-03**: how staff get only the access their job needs | Claude refused; llama and qwen named wrong controls (SA-21, PS-3(3), MA-5). AC-6 is not in the top 60. | **Retrieval missed.** The question never says "least privilege", the control's name. |
| **pol-04**: whether the data inventory covers data held by vendors | Every model refused. The answers (DTA-03, DTA-11 to DTA-13) rank 6th and lower. | **Retrieval missed.** The policy's general Scope and Purpose paragraphs rank above the specific safeguards. |
| **x-01**: which safeguard and which control cover screen lock | Every model refused. The answers rank 8th (AC-11) and 13th (CFG-08). | **Retrieval missed.** The answer spans two documents and one search is run, with the same Scope and Purpose problem. |
| **x-02**: hard-coded database passwords, in the SANS standard and in 800-53 | Most models answered the SANS half only; Sonnet with built-in citations refused. The SANS passage ranks 2nd; IA-5(7) is not in the top 60. | **Retrieval half missed.** One search for a two-document question finds only the SANS half. |
