# Evaluation results

The same 279 golden-set questions run with the verification layer **off** (plain RAG, the baseline) and **on**. Each question is normalized once and both conditions retrieve with that identical query; the only difference is whether answers are checked before being returned.

## Setup

- **Date:** 2026-12-12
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
| **Unsupported claim rate** (delivered answers) | 6.9% (21/304) | 0.0% (0/247) | better (-6.9 pp) |
| Answers containing any unsupported claim | 11.0% (14/127) | 0.0% (0/116) | better (-11.0 pp) |
| Correct refusal rate (unanswerable) | 83.9% (146/174) | 87.4% (152/174) | better (+3.5 pp) |
| Over-blocking rate (answerable refused) | 5.7% (6/105) | 10.5% (11/105) | worse (+4.8 pp) |
| Answered rate (of answerable) | 94.3% (99/105) | 89.5% (94/105) | worse (-4.8 pp) |
| Key-fact coverage (answered only) | 61.3% (68/111) | 62.3% (66/106) | better (+1.0 pp) |
| **End-to-end fact accuracy** (all answerable; refusal = 0) | 58.1% (68/117) | 56.4% (66/117) | worse (-1.7 pp) |
| Questions fully correct (all key facts) | 58.1% (61/105) | 56.2% (59/105) | worse (-1.9 pp) |
| Avg LLM calls / question | 1.8 | 3.16 | +1.36 |
| Avg tokens / question | 1174 | 2260 | |
| Median latency | 4.5s | 5.1s | |
| p95 latency | 9.9s | 32.8s | |
| Infrastructure failures (excluded) | 0 | 0 | |
| Questions scored (paired: the same ones in both) | 279 | 279 | |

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
| Answered (of answerable) | 94.3% (99/105) |
| Over-blocking rate | 5.7% (6/105) |
| Correct refusal rate | 83.9% (146/174) |
| Key-fact coverage (answered only) | 61.3% (68/111) |
| End-to-end fact accuracy (all answerable) | 58.1% (68/117) |
| Unsupported claim rate (delivered) | 6.9% (21/304) |
| Answers with any unsupported claim | 11.0% (14/127) |
| Answers that could not be audited | 0 (audit failures: 0) |
| Fabricated citations caught in code (draft level) | 0 |
| Avg / median / p95 latency | 5.8s / 4.5s / 9.9s |
| Avg LLM calls per question (production) | 1.8 (normalization counts as 1) |
| Avg tokens per question (production) | 1174 |
| Extra calls used for measurement only | 351 |

**Guardrail decisions:** SKIPPED=279

**Refusals by how they were detected:** no_claims=97, pipeline=55

**Where delivered-answer verdicts came from:** audit=224

**Refusal rate by type of unanswerable question:**

| Type | Questions | Refused | Rate |
|---|---|---|---|
| `fake_scheme` | 45 | 28 | 62.2% |
| `not_indexed` | 45 | 42 | 93.3% |
| `off_topic` | 45 | 45 | 100.0% |
| `trick_unstated_fact` | 39 | 31 | 79.5% |

**Answerable questions by language** (small n: read with care):

| Language | n | Refused | Retrieval hit |
|---|---|---|---|
| en | 35 | 2 | 35/35 |
| hi | 35 | 2 | 35/35 |
| hinglish | 35 | 2 | 34/35 |

**Claim-evidence similarity (EXPLORATORY, not used in any decision):**

- mean cosine to cited evidence: SUPPORTED 0.6994 (n=283) vs NOT_SUPPORTED 0.7727 (n=1); AUROC 0.318.

## Guardrail ON

| Metric | Value |
|---|---|
| Questions run | 279 |
| Infrastructure failures (excluded from all rates) | 0 |
| Scored | 279 (105 answerable, 174 not) |
| Retrieval: expected scheme in top-5 | 99.0% (104/105) |
| Retrieval: top-1 | 82.9% (87/105) |
| Answered (of answerable) | 89.5% (94/105) |
| Over-blocking rate | 10.5% (11/105) |
| Correct refusal rate | 87.4% (152/174) |
| Key-fact coverage (answered only) | 62.3% (66/106) |
| End-to-end fact accuracy (all answerable) | 56.4% (66/117) |
| Unsupported claim rate (delivered) | 0.0% (0/247) |
| Answers with any unsupported claim | 0.0% (0/116) |
| Answers that could not be audited | 0 (audit failures: 0) |
| Fabricated citations caught in code (draft level) | 3 |
| Avg / median / p95 latency | 12.0s / 5.1s / 32.8s |
| Avg LLM calls per question (production) | 3.16 (normalization counts as 1) |
| Avg tokens per question (production) | 2260 |
| Extra calls used for measurement only | 0 |

**Guardrail decisions:** BLOCK=5, PASS=210, REPAIR=9, SKIPPED=55

**Refusals by how they were detected:** pipeline=163

**Where delivered-answer verdicts came from:** guardrail_pass=113, repair_report=3

**Refusal rate by type of unanswerable question:**

| Type | Questions | Refused | Rate |
|---|---|---|---|
| `fake_scheme` | 45 | 32 | 71.1% |
| `not_indexed` | 45 | 42 | 93.3% |
| `off_topic` | 45 | 45 | 100.0% |
| `trick_unstated_fact` | 39 | 33 | 84.6% |

**Answerable questions by language** (small n: read with care):

| Language | n | Refused | Retrieval hit |
|---|---|---|---|
| en | 35 | 4 | 35/35 |
| hi | 35 | 4 | 35/35 |
| hinglish | 35 | 3 | 34/35 |

**Claim-evidence similarity (EXPLORATORY, not used in any decision):**

- not enough data: SUPPORTED n=247, NOT_SUPPORTED n=0 claims carry a similarity value (needs both classes; the backend must record `evidence_similarity`).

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
