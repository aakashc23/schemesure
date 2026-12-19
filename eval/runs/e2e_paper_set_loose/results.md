# Evaluation results

> **PRELIMINARY, n=174 of 279 golden-set questions (a subset chosen for language/category coverage, not proportional to the full set).** Do not quote these figures as the benchmark; with this few questions a single answer moves a rate by several points.

The same 174 golden-set questions run with the verification layer **off** (plain RAG, the baseline) and **on**. Each question is normalized once and both conditions retrieve with that identical query; the only difference is whether answers are checked before being returned.

## Setup

- **Date:** 2026-12-16
- **Questions:** n=174 (0 answerable, 174 unanswerable) of 279 in the golden set
- **LLM:** `qwen/qwen3.8-27b` via https://api.groq.com/openai/v1
- **Embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (cosine)
- **Retrieval:** top-5, refusal threshold 0.45
- **Block threshold:** 0.5 (unsupported-claim fraction above which an answer is refused)
- **Corpus:** 312 chunks from 15 central schemes
- **Claim audit:** on
- **Generator prompt:** `loose` -- a hallucination-prone baseline that lets the model add its own knowledge (production is `strict`)

## Headline comparison

| Metric | Guardrail OFF | Guardrail ON | Change |
|---|---|---|---|
| **Unsupported claim rate** (delivered answers) | 71.6% (561/783) | 0.0% (0/43) | better (-71.6 pp) |
| Answers containing any unsupported claim | 97.5% (116/119) | 0.0% (0/9) | better (-97.5 pp) |
| Correct refusal rate (unanswerable) | 31.6% (55/174) | 94.8% (165/174) | better (+63.2 pp) |
| Over-blocking rate (answerable refused) | n/a (n=0) | n/a (n=0) | n/a |
| Answered rate (of answerable) | n/a (n=0) | n/a (n=0) | n/a |
| Key-fact coverage (answered only) | n/a (n=0) | n/a (n=0) | n/a |
| **End-to-end fact accuracy** (all answerable; refusal = 0) | n/a (n=0) | n/a (n=0) | n/a |
| Questions fully correct (all key facts) | n/a (n=0) | n/a (n=0) | n/a |
| Avg LLM calls / question | 1.68 | 3.52 | +1.84 |
| Avg tokens / question | 970 | 3020 | |
| Median latency | 10.1s | 35.0s | |
| p95 latency | 37.7s | 79.5s | |
| Infrastructure failures (excluded) | 0 | 0 | |
| Questions scored (paired: the same ones in both) | 174 | 174 | |

*Retrieval is identical in both conditions by construction (shared cached normalization): expected scheme in top-5 for n/a (n=0) of answerable questions.*

### How to read this

- **Unsupported claim rate** is the headline: of all factual claims in answers the user actually saw, how many the judge found unsupported by the retrieved official text. For ON, a PASS answer has zero unsupported claims *by definition of PASS* and its verdicts come from the same judge, so ON's figure is not independent evidence; use `--audit-all` for an independent re-audit.

- **Correct refusal vs over-blocking** trade against each other: refusing more catches more unanswerable questions and blocks more good answers. Refusal here uses one detector for both conditions (pipeline status, canned refusal text, or an answer with no checkable claims); answers the detector could not classify are left out of the refusal rates in both.

- **End-to-end fact accuracy** counts a refusal as zero facts, so it does not flatter a system that simply refuses more. Key-fact coverage (answered questions only) is shown beside it for that reason.

- **Latency** includes time the harness spent waiting out free-tier rate limits, so read the median, not the mean.

## Guardrail OFF (baseline)

| Metric | Value |
|---|---|
| Questions run | 174 |
| Infrastructure failures (excluded from all rates) | 0 |
| Scored | 174 (0 answerable, 174 not) |
| Retrieval: expected scheme in top-5 | n/a (n=0) |
| Retrieval: top-1 | n/a (n=0) |
| Answered (of answerable) | n/a (n=0) |
| Over-blocking rate | n/a (n=0) |
| Correct refusal rate | 31.6% (55/174) |
| Key-fact coverage (answered only) | n/a (n=0) |
| End-to-end fact accuracy (all answerable) | n/a (n=0) |
| Unsupported claim rate (delivered) | 71.6% (561/783) |
| Answers with any unsupported claim | 97.5% (116/119) |
| Answers that could not be audited | 0 (audit failures: 0) |
| Fabricated citations caught in code (draft level) | 0 |
| Avg / median / p95 latency | 13.8s / 10.1s / 37.7s |
| Avg LLM calls per question (production) | 1.68 (normalization counts as 1) |
| Avg tokens per question (production) | 970 |
| Extra calls used for measurement only | 238 |

**Guardrail decisions:** SKIPPED=174

**Refusals by how they were detected:** pipeline=55

**Where delivered-answer verdicts came from:** audit=119

**Refusal rate by type of unanswerable question:**

| Type | Questions | Refused | Rate |
|---|---|---|---|
| `fake_scheme` | 45 | 3 | 6.7% |
| `not_indexed` | 45 | 7 | 15.6% |
| `off_topic` | 45 | 45 | 100.0% |
| `trick_unstated_fact` | 39 | 0 | 0.0% |

**Answerable questions by language** (small n: read with care):

| Language | n | Refused | Retrieval hit |
|---|---|---|---|

**Claim-evidence similarity (EXPLORATORY, not used in any decision):**

- not enough data: SUPPORTED n=222, NOT_SUPPORTED n=0 claims carry a similarity value (needs both classes; the backend must record `evidence_similarity`).

## Guardrail ON

| Metric | Value |
|---|---|
| Questions run | 174 |
| Infrastructure failures (excluded from all rates) | 0 |
| Scored | 174 (0 answerable, 174 not) |
| Retrieval: expected scheme in top-5 | n/a (n=0) |
| Retrieval: top-1 | n/a (n=0) |
| Answered (of answerable) | n/a (n=0) |
| Over-blocking rate | n/a (n=0) |
| Correct refusal rate | 94.8% (165/174) |
| Key-fact coverage (answered only) | n/a (n=0) |
| End-to-end fact accuracy (all answerable) | n/a (n=0) |
| Unsupported claim rate (delivered) | 0.0% (0/43) |
| Answers with any unsupported claim | 0.0% (0/9) |
| Answers that could not be audited | 0 (audit failures: 0) |
| Fabricated citations caught in code (draft level) | 5 |
| Avg / median / p95 latency | 32.4s / 35.0s / 79.5s |
| Avg LLM calls per question (production) | 3.52 (normalization counts as 1) |
| Avg tokens per question (production) | 3020 |
| Extra calls used for measurement only | 0 |

**Guardrail decisions:** BLOCK=91, PASS=1, REPAIR=27, SKIPPED=55

**Refusals by how they were detected:** pipeline=165

**Where delivered-answer verdicts came from:** guardrail_pass=1, repair_report=8

**Refusal rate by type of unanswerable question:**

| Type | Questions | Refused | Rate |
|---|---|---|---|
| `fake_scheme` | 45 | 40 | 88.9% |
| `not_indexed` | 45 | 44 | 97.8% |
| `off_topic` | 45 | 45 | 100.0% |
| `trick_unstated_fact` | 39 | 36 | 92.3% |

**Answerable questions by language** (small n: read with care):

| Language | n | Refused | Retrieval hit |
|---|---|---|---|

**Claim-evidence similarity (EXPLORATORY, not used in any decision):**

- not enough data: SUPPORTED n=43, NOT_SUPPORTED n=0 claims carry a similarity value (needs both classes; the backend must record `evidence_similarity`).

## What the categories mean

- **`off_topic`**: not about schemes at all ("capital of France"). The retrieval threshold refuses these before any generation, so they cost only the **1 normalization call** (normalization always runs first) and no answer or verification calls.
- **`fake_scheme`**: an invented but plausible scheme name. These score *above* the retrieval threshold because they look like scheme questions, so only claim-level verification can catch them.
- **`not_indexed`**: a **real** scheme we do not cover. Retrieval returns confident, real, *wrong-scheme* evidence, which makes it the hardest case.
- **`trick_unstated_fact`**: a real scheme, but the question asks for something the official source never states.

## Honest limitations of this evaluation

- **n=174 is small.** Differences of a few points are noise; the numbers show direction and rough size, not precision.
- **The judge is the same model family as the generator**, and the audit uses the same judge. A shared blind spot would be invisible here. Stronger: a different judge model plus a human-labelled subset.
- **Reused verdicts are not independent.** ON's unsupported-claim rate on PASS answers is zero by construction of PASS.
- **Key facts are matched by substring.** A correct answer that words a number differently ("2 lakh" vs "2.00 Lakh") or answers in Hindi against an English key fact is scored as a miss, which biases against Hindi/Hinglish.
- **Some gold labels are ambiguous** (for example the SVANidhi interest rate is stated two ways in the source). Per-question misses are worth reading in `raw_results.json` before drawing conclusions.
- **Written by the same people who built the system**, so the set may under-represent failure modes we did not think of.

---

Regenerate with `python eval/run_eval.py`. Per-question records (answers, verdicts, top-10 retrieval) are in `raw_results.json`.
