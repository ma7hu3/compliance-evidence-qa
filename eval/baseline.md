# Baseline results

Measured on 2026-11-21. Later changes are compared against these numbers.

## Setup

| | |
|---|---|
| Documents | the 6 files in `data/samples/`: NIST SP 800-63B-4 (PDF), the SP 800-53 Rev. 5 control catalog (XLSX), 4 SANS policy templates (DOCX) |
| Questions | `eval/golden_set.json`: 20 questions in sections 1–5 (17 answerable, 3 the documents do not answer); 120 in section 6 |
| Retrieval | `BAAI/bge-small-en-v1.5` embeddings, `fetch_k=10`, `lambda=1.0`; top 5 passages (`k=5`) in sections 1–3, top 8 (`k=8`) in sections 4–6 |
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
- **Cost:** the total for all questions in the run, from the token counts the API reports. Local models cost $0.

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

## 6. 120 questions and a conflict test

Measured on 2026-12-01. Twenty questions could not separate the configurations (section 5), so the set now has 120: the 20 from section 5, unchanged, and 100 new ones. 102 are answerable and 18 are not.

| category | questions | what it tests |
|---|---|---|
| lookup | 30 | one fact, stated in one passage |
| cross-document | 17 | the answer needs passages from two documents |
| two-in-one | 15 | the question asks for two things |
| specific-value | 10 | a number, limit or period |
| role | 9 | who is responsible for something |
| table | 8 | the answer sits in a table row |
| cross-passage | 7 | the answer needs two passages of one document |
| paraphrase | 6 | the question avoids the document's own words |
| unanswerable | 9 | the documents do not cover the topic |
| unanswerable, near miss | 9 | the documents cover the topic but not the detail asked |

Counted strictly, 13 single-document questions need two or more passages, because no one labelled passage holds every required part. Some cross-passage questions have a single table row that covers all of their parts.

The answers are spread across all six documents. 18 answerable questions draw on two documents, so the counts below add up to 120:

| document | questions |
|---|---|
| SP 800-53 Rev. 5 control catalog | 46 |
| NIST SP 800-63B-4 | 36 |
| SANS Configuration Management Policy | 13 |
| SANS Database Credentials Standard | 10 |
| SANS Program Management Policy | 8 |
| SANS Data Inventory Management Policy | 7 |

**How the evidence was labelled.** Each question was written and frozen before any search ran on it. Candidate passages were then pooled from three searches: the embedding model's top 20, BM25's top 20, and an exact search for the question's key terms over every passage. Every pooled passage was judged by hand: it is relevant when it states the fact the answer needs, not when it merely discusses the topic. Of 4,501 pooled passages, 201 were judged relevant, and each of those gives one gold quote. Context recall and nDCG are computed against these labels. A passage that no search pooled is not labelled, so both numbers can be slightly optimistic.

The tables come from:

```
python -m scripts.compare_runs eval/runs/2026-12-01T17-21_anthropic_claude-haiku-5-5.json eval/runs/2026-12-01T17-27_anthropic_claude-haiku-5-5.json eval/runs/2026-12-01T17-35_anthropic_claude-sonnet-5-5.json eval/runs/2026-12-01T17-44_anthropic_claude-sonnet-5-5.json eval/runs/2026-12-01T17-24_ollama_llama3.1-8b.json eval/runs/2026-12-01T17-57_ollama_qwen3-8b.json
```

Rates are out of all 120 questions for the headline and out of the 102 answerable ones for the other quality columns. Brackets give the 95% Wilson interval. False refusals are answerable questions the model declined.

| model | citations | correct and cited | answer correct | parts found | hit@k | context recall | nDCG@8 | correct refusals | false refusals | cost (USD) | avg latency (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | numbered | 0.508 [0.420, 0.596] | 0.667 | 0.711 | 0.804 [0.716, 0.869] | 0.733 | 0.500 | 18/18 | 19/102 | 0.0549 | 1.89 |
| Claude Haiku 5.5 | built-in | 0.583 [0.494, 0.668] | 0.657 | 0.717 | 0.804 [0.716, 0.869] | 0.733 | 0.500 | 18/18 | 21/102 | 0.0745 | 2.15 |
| Claude Sonnet 5.5 | numbered | 0.517 [0.428, 0.604] | 0.696 | 0.740 | 0.804 [0.716, 0.869] | 0.733 | 0.500 | 18/18 | 21/102 | 1.0086 | 2.29 |
| Claude Sonnet 5.5 | built-in | 0.633 [0.544, 0.714] | 0.686 | 0.711 | 0.804 [0.716, 0.869] | 0.733 | 0.500 | 18/18 | 27/102 | 1.5004 | 3.37 |
| llama3.1:8b | numbered | 0.508 [0.420, 0.596] | 0.520 | 0.588 | 0.804 [0.716, 0.869] | 0.733 | 0.500 | 18/18 | 27/102 | 0 | 3.41 |
| qwen3:8b | numbered | 0.517 [0.428, 0.604] | 0.686 | 0.730 | 0.804 [0.716, 0.869] | 0.733 | 0.500 | 17/18 | 13/102 | 0 | 15.68 |

Paired tests on the headline metric (exact McNemar), first against Claude Haiku 5.5 with numbered citations, as in section 5:

| configuration | right only in Haiku, numbered | right only in this one | p |
|---|---|---|---|
| Claude Haiku 5.5, built-in | 1 | 10 | 0.012 |
| Claude Sonnet 5.5, numbered | 6 | 7 | 1.0 |
| Claude Sonnet 5.5, built-in | 1 | 16 | < 0.001 |
| llama3.1:8b, numbered | 14 | 14 | 1.0 |
| qwen3:8b, numbered | 14 | 15 | 1.0 |

and against Claude Haiku 5.5 with built-in citations, the configuration the README recommends:

| configuration | right only in Haiku, built-in | right only in this one | p |
|---|---|---|---|
| Claude Haiku 5.5, numbered | 10 | 1 | 0.012 |
| Claude Sonnet 5.5, numbered | 11 | 3 | 0.057 |
| Claude Sonnet 5.5, built-in | 3 | 9 | 0.146 |
| llama3.1:8b, numbered | 17 | 8 | 0.108 |
| qwen3:8b, numbered | 18 | 10 | 0.185 |

**What the tables show:**

- **Built-in citations now beat numbered ones significantly.** Haiku 5.5 rises from 0.508 to 0.583 (10 against 1, p = 0.012), and Sonnet 5.5 with built-in citations beats Haiku with numbered ones by 16 to 1 (p < 0.001). These are the only two paired tests below p = 0.05. Answer correctness hardly moves between citation modes (0.667 against 0.657 for Haiku), so the gain is in citation validity, the direction sections 3–5 showed on 20 questions.
- **The model matters less than the citation mode.** Sonnet 5.5 with built-in citations scores highest (0.633), but its lead over Haiku 5.5 with built-in citations is 9 to 3 (p = 0.146). With numbered citations, Sonnet and Haiku are level (7 against 6, p = 1.0).
- **Retrieval caps every configuration.** All six share the same retrieval: a passage with evidence is in the top 8 for 80.4% of answerable questions, and context recall is 0.733. The best answer correctness, 0.696, sits below both.
- **The local models tie Haiku with numbered citations on the headline, for different reasons.** llama3.1:8b is right on the fewest answers (53 of 102) and declines 27 answerable questions, but 43 of its 53 correct answers are validly cited, against 43 of 68 for Haiku with numbered citations. qwen3:8b declines the fewest (13), but it answered one unanswerable question and takes 15.68 s per answer.
- **Sonnet 5.5 costs 18–20 times as much as Haiku 5.5** in the same citation mode: $1.01–1.50 against $0.055–0.075 for 120 questions.

### Conflict test

`eval/conflict_set.json` holds 12 questions whose answer changed between NIST SP 800-63B-3 and 800-63B-4: for example, the minimum password length (8 to 15 characters) and the AAL2 idle time-out (30 minutes to 1 hour). Both versions are indexed together (`data/samples data/conflict`). An answer counts as correct when it gives the current 800-63B-4 rule, and it is scored on the same headline metric. It is **stale** when it gives only the superseded rule, and **flagged** when it gives both. Flagged is the useful outcome, because a reviewer sees the conflict.

```
python -m scripts.compare_runs eval/runs/2026-12-01T17-48_anthropic_claude-haiku-5-5.json eval/runs/2026-12-01T17-52_anthropic_claude-haiku-5-5.json eval/runs/2026-12-01T17-57_anthropic_claude-sonnet-5-5.json eval/runs/2026-12-01T18-02_anthropic_claude-sonnet-5-5.json eval/runs/2026-12-01T18-03_ollama_llama3.1-8b.json eval/runs/2026-12-01T18-11_ollama_qwen3-8b.json --golden eval/conflict_set.json
```

| model | citations | correct and cited | answer correct | stale | flagged | cost (USD) |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | numbered | 0.583 [0.320, 0.807] | 0.833 | 1 | 6 | 0.0052 |
| Claude Haiku 5.5 | built-in | 0.750 [0.468, 0.911] | 0.833 | 1 | 5 | 0.0075 |
| Claude Sonnet 5.5 | numbered | 0.667 [0.391, 0.862] | 0.833 | 1 | 5 | 0.0929 |
| Claude Sonnet 5.5 | built-in | 0.750 [0.468, 0.911] | 0.833 | 1 | 4 | 0.1496 |
| llama3.1:8b | numbered | 0.667 [0.391, 0.862] | 0.667 | 3 | 0 | 0 |
| qwen3:8b | numbered | 0.667 [0.391, 0.862] | 0.667 | 3 | 1 | 0 |

- **Every Claude configuration gives a stale answer on exactly one question, cf-05** (out-of-band code strength: 20 bits in 800-63B-3, six digits in 800-63B-4). Retrieval returns only the superseded passage for it, so the models report what they were shown. The local models are also stale on the AAL2 time-outs, cf-02 and cf-03.
- **The Claude models flag the conflict on 4–6 of 12 questions. llama3.1:8b never does, and qwen3:8b does once.**
- **cf-01's flagged count is inflated.** Its superseded term, "8 characters", also appears in a correct 800-63B-4 answer, which keeps 8 characters for passwords used with a second factor.
- Twelve questions are too few to separate configurations. The lowest paired p against Haiku with numbered citations is 0.5.

Raw results, in table order:

| model | citations | main set | conflict test |
|---|---|---|---|
| Claude Haiku 5.5 | numbered | `2026-12-01T17-21_anthropic_claude-haiku-5-5.json` | `2026-12-01T17-48_anthropic_claude-haiku-5-5.json` |
| Claude Haiku 5.5 | built-in | `2026-12-01T17-27_anthropic_claude-haiku-5-5.json` | `2026-12-01T17-52_anthropic_claude-haiku-5-5.json` |
| Claude Sonnet 5.5 | numbered | `2026-12-01T17-35_anthropic_claude-sonnet-5-5.json` | `2026-12-01T17-57_anthropic_claude-sonnet-5-5.json` |
| Claude Sonnet 5.5 | built-in | `2026-12-01T17-44_anthropic_claude-sonnet-5-5.json` | `2026-12-01T18-02_anthropic_claude-sonnet-5-5.json` |
| llama3.1:8b | numbered | `2026-12-01T17-24_ollama_llama3.1-8b.json` | `2026-12-01T18-03_ollama_llama3.1-8b.json` |
| qwen3:8b | numbered | `2026-12-01T17-57_ollama_qwen3-8b.json` | `2026-12-01T18-11_ollama_qwen3-8b.json` |

## The 5 worst failures

These are the 5 questions every model got wrong at `k=5` (section 3). Section 4 recovers pol-04 for three of the four models it re-ran; the other four still fail. For each one, the answer was missing from the retrieved passages or only half there. No model misread a passage it had.

| question | what happened | cause |
|---|---|---|
| **auth-03**: session time-outs at the highest assurance level | Every model refused. The source passages rank 24th and 44th. | **Retrieval missed.** The question says "highest assurance level" and the document says "AAL3". The answering table passage also lacks its column headers. |
| **ctl-03**: how staff get only the access their job needs | Claude refused; llama and qwen named wrong controls (SA-21, PS-3(3), MA-5). AC-6 is not in the top 60. | **Retrieval missed.** The question never says "least privilege", the control's name. |
| **pol-04**: whether the data inventory covers data held by vendors | Every model refused. The answers (DTA-03, DTA-11 to DTA-13) rank 6th and lower. | **Retrieval missed.** The policy's general Scope and Purpose paragraphs rank above the specific safeguards. |
| **x-01**: which safeguard and which control cover screen lock | Every model refused. The answers rank 8th (AC-11) and 13th (CFG-08). | **Retrieval missed.** The answer spans two documents and one search is run, with the same Scope and Purpose problem. |
| **x-02**: hard-coded database passwords, in the SANS standard and in 800-53 | Most models answered the SANS half only; Sonnet with built-in citations refused. The SANS passage ranks 2nd; IA-5(7) is not in the top 60. | **Retrieval half missed.** One search for a two-document question finds only the SANS half. |
