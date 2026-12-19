# Evaluation results

The same 279 golden-set questions run with the verification layer **off** (plain RAG, the baseline) and **on**. Each question is normalized once and both conditions retrieve with that identical query; the only difference is whether answers are checked before being returned.

## Setup

- **Date:** 2026-12-09
- **Questions:** n=279 (105 answerable, 174 unanswerable) of 279 in the golden set
- **LLM:** `qwen/qwen3.8-27b` via https://api.groq.com/openai/v1
- **Embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (cosine)
- **Retrieval:** top-5, refusal threshold 0.45
- **Block threshold:** 0.5 (unsupported-claim fraction above which an answer is refused)
- **Corpus:** 312 chunks from 15 central schemes
- **Claim audit:** on

## Headline comparison

| Metric | Guardrail OFF | Guardrail ON | Change |
|---|---|---|---|
| **Unsupported claim rate** (delivered answers) | 8.0% (27/339) | 0.0% (0/283) | better (-8.0 pp) |
| Answers containing any unsupported claim | 15.3% (20/131) | 0.0% (0/118) | better (-15.3 pp) |
| Correct refusal rate (unanswerable) | 81.0% (141/174) | 87.9% (153/174) | better (+6.9 pp) |
| Over-blocking rate (answerable refused) | 3.9% (4/102) | 6.9% (7/102) | worse (+3.0 pp) |
| Answered rate (of answerable) | 96.1% (98/102) | 93.1% (95/102) | worse (-3.0 pp) |
| Key-fact coverage (answered only) | 60.2% (68/113) | 61.5% (67/109) | better (+1.3 pp) |
| **End-to-end fact accuracy** (all answerable; refusal = 0) | 58.1% (68/117) | 57.3% (67/117) | worse (-0.8 pp) |
| Questions fully correct (all key facts) | 58.1% (61/105) | 57.1% (60/105) | worse (-1.0 pp) |
| Avg LLM calls / question | 1.8 | 3.28 | +1.48 |
| Avg tokens / question | 1174 | 2251 | |
| Median latency | 6.3s | 14.9s | |
| p95 latency | 15.3s | 42.1s | |
| Infrastructure failures (excluded) | 0 | 0 | |
| Questions scored (paired: the same ones in both) | 279 | 279 | |

*Refusal rates leave out answers whose refusal status could not be determined (no claim audit ran for them, so a decline in the model's own words was undetectable): OFF 3, ON 3.*

*Retrieval is identical in both conditions by construction (shared cached normalization): expected scheme in top-5 for 99.0% (104/105) of answerable questions.*

### How to read this

- **Unsupported claim rate** is the headline: of all factual claims in answers the user actually saw, how many the judge found unsupported by the retrieved official text. For ON, a PASS answer has zero unsupported claims *by definition of PASS* and its verdicts come from the same judge, so ON's figure is not independent evidence; use `--audit-all` for an independent re-audit.

- **Correct refusal vs over-blocking** trade against each other: refusing more catches more unanswerable questions and blocks more good answers. Refusal here uses one detector for both conditions (pipeline status, canned refusal text, or an answer with no checkable claims); answers the detector could not classify are left out of the refusal rates in both.

- **End-to-end fact accuracy** counts a refusal as zero facts, so it does not flatter a system that simply refuses more. Key-fact coverage (answered questions only) is shown beside it for that reason.

- **Latency** includes time the harness spent waiting out free-tier rate limits, so read the median, not the mean.

## Guardrail OFF (baseline)

| Metric | Value |
|---|---|
| Questions run | 279 |
| Infrastructure failures (excluded from all rates) | 0 |
| Scored | 279 (105 answerable, 174 not) |
| Retrieval: expected scheme in top-5 | 99.0% (104/105) |
| Retrieval: top-1 | 82.9% (87/105) |
| Answered (of answerable) | 96.1% (98/102) |
| Over-blocking rate | 3.9% (4/102) |
| Correct refusal rate | 81.0% (141/174) |
| Key-fact coverage (answered only) | 60.2% (68/113) |
| End-to-end fact accuracy (all answerable) | 58.1% (68/117) |
| Unsupported claim rate (delivered) | 8.0% (27/339) |
| Answers with any unsupported claim | 15.3% (20/131) |
| Answers that could not be audited | 3 (audit failures: 3) |
| Fabricated citations caught in code (draft level) | 0 |
| Avg / median / p95 latency | 7.1s / 6.3s / 15.3s |
| Avg LLM calls per question (production) | 1.8 (normalization counts as 1) |
| Avg tokens per question (production) | 1174 |
| Extra calls used for measurement only | 353 |

**Guardrail decisions:** SKIPPED=279

**Refusals by how they were detected:** no_claims=90, pipeline=55

**Where delivered-answer verdicts came from:** audit=221

**Refusal rate by type of unanswerable question:**

| Type | Questions | Refused | Rate |
|---|---|---|---|
| `fake_scheme` | 45 | 28 | 62.2% |
| `not_indexed` | 45 | 39 | 86.7% |
| `off_topic` | 45 | 45 | 100.0% |
| `trick_unstated_fact` | 39 | 29 | 74.4% |

**Answerable questions by language** (small n: read with care):

| Language | n | Refused | Retrieval hit |
|---|---|---|---|
| en | 35 | 1 | 35/35 |
| hi | 35 | 1 | 35/35 |
| hinglish | 35 | 2 | 34/35 |

**Claim-evidence similarity (EXPLORATORY, not used in any decision):**

- not enough data: SUPPORTED n=312, NOT_SUPPORTED n=0 claims carry a similarity value (needs both classes; the backend must record `evidence_similarity`).

## Guardrail ON

| Metric | Value |
|---|---|
| Questions run | 279 |
| Infrastructure failures (excluded from all rates) | 0 |
| Scored | 279 (105 answerable, 174 not) |
| Retrieval: expected scheme in top-5 | 99.0% (104/105) |
| Retrieval: top-1 | 82.9% (87/105) |
| Answered (of answerable) | 93.1% (95/102) |
| Over-blocking rate | 6.9% (7/102) |
| Correct refusal rate | 87.9% (153/174) |
| Key-fact coverage (answered only) | 61.5% (67/109) |
| End-to-end fact accuracy (all answerable) | 57.3% (67/117) |
| Unsupported claim rate (delivered) | 0.0% (0/283) |
| Answers with any unsupported claim | 0.0% (0/118) |
| Answers that could not be audited | 0 (audit failures: 0) |
| Fabricated citations caught in code (draft level) | 7 |
| Avg / median / p95 latency | 16.8s / 14.9s / 42.1s |
| Avg LLM calls per question (production) | 3.28 (normalization counts as 1) |
| Avg tokens per question (production) | 2251 |
| Extra calls used for measurement only | 0 |

**Guardrail decisions:** BLOCK=5, PASS=201, REPAIR=18, SKIPPED=55

**Refusals by how they were detected:** pipeline=161

**Where delivered-answer verdicts came from:** guardrail_pass=111, repair_report=7

**Refusal rate by type of unanswerable question:**

| Type | Questions | Refused | Rate |
|---|---|---|---|
| `fake_scheme` | 45 | 34 | 75.6% |
| `not_indexed` | 45 | 40 | 88.9% |
| `off_topic` | 45 | 45 | 100.0% |
| `trick_unstated_fact` | 39 | 34 | 87.2% |

**Answerable questions by language** (small n: read with care):

| Language | n | Refused | Retrieval hit |
|---|---|---|---|
| en | 35 | 2 | 35/35 |
| hi | 35 | 3 | 35/35 |
| hinglish | 35 | 3 | 34/35 |

**Claim-evidence similarity (EXPLORATORY, not used in any decision):**

- not enough data: SUPPORTED n=283, NOT_SUPPORTED n=0 claims carry a similarity value (needs both classes; the backend must record `evidence_similarity`).

## What the categories mean

- **`off_topic`**: not about schemes at all ("capital of France"). The retrieval threshold refuses these before any generation, so they cost only the **1 normalization call** (normalization always runs first) and no answer or verification calls.
- **`fake_scheme`**: an invented but plausible scheme name. These score *above* the retrieval threshold because they look like scheme questions, so only claim-level verification can catch them.
- **`not_indexed`**: a **real** scheme we do not cover. Retrieval returns confident, real, *wrong-scheme* evidence, which makes it the hardest case.
- **`trick_unstated_fact`**: a real scheme, but the question asks for something the official source never states.

## Honest limitations of this evaluation

- **n=279 is small.** Differences of a few points are noise; the numbers show direction and rough size, not precision.
- **The judge is the same model family as the generator**, and the audit uses the same judge. A shared blind spot would be invisible here. Stronger: a different judge model plus a human-labelled subset.
- **Reused verdicts are not independent.** ON's unsupported-claim rate on PASS answers is zero by construction of PASS.
- **Key facts are matched by substring.** A correct answer that words a number differently ("2 lakh" vs "2.00 Lakh") or answers in Hindi against an English key fact is scored as a miss, which biases against Hindi/Hinglish.
- **Some gold labels are ambiguous** (for example the SVANidhi interest rate is stated two ways in the source). Per-question misses are worth reading in `raw_results.json` before drawing conclusions.
- **Written by the same people who built the system**, so the set may under-represent failure modes we did not think of.

---

Regenerate with `python eval/run_eval.py`. Per-question records (answers, verdicts, top-10 retrieval) are in `raw_results.json`.
