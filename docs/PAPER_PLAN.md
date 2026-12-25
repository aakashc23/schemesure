# Paper plan

**Working title:** *Relevance Is Not Answerability: Claim-Level Verification for
Multilingual RAG on Indian Welfare Schemes*

This is the plan for the paper chosen in November 2026: the "relevance is not
answerability" study (RQ2 + RQ3 in [`RESEARCH.md`](RESEARCH.md)), with the verifier
comparison (RQ4) as its second half. Every number below comes from a file in
`eval/runs/`. A number with no file behind it does not go in the paper.

---

## 1. The argument in one paragraph

A RAG system that refuses when retrieval similarity is low will catch questions
that have nothing to do with its corpus, and almost nothing else. Questions about
schemes that do not exist, real schemes that are not indexed, and facts the source
never states all look like real scheme questions to an embedding model, so they
retrieve confident evidence about the *wrong* scheme. On welfare information, that
is the dangerous failure. We measure it per failure mode, across English, Hindi and
Hinglish questions that are translations of each other, and show which defence
catches which failure: the retrieval gate, a claim-level LLM judge, or deterministic
Python checks (citation existence, number grounding).

## 2. Contributions

1. **A translation-paired, failure-mode-labelled benchmark** for multilingual RAG on
   Indian welfare schemes: 279 questions (93 concepts × English / Hindi / Hinglish).
   It has 105 answerable questions and 174 unanswerable ones in four failure modes. Every answerable key fact
   and every "the source does not say this" label is machine-checked against the
   official source text (`scripts/build_paper_set.py`).
2. **A per-failure-mode analysis of the retrieval gate** showing that similarity
   separates off-topic questions (AUROC 0.989) but not fake schemes (0.643),
   unstated facts (0.616) or non-indexed real schemes (0.734).
3. **A paired language analysis**: the same question retrieves significantly worse
   in Hindi than in English (raw queries), and one fixed threshold over-blocks
   Hindi and Hinglish users more than English ones.
4. **A number-perturbation test** separating what a deterministic number check and
   an embedding-similarity check can and cannot catch.
5. **The end-to-end effect of claim-level verification**, paired OFF vs ON on all 279
   questions (§3.4). The guardrail refuses significantly more unanswerable questions
   (141 → 153 of 174, p = 0.002), but on reading every case, the generator was
   already declining them in its own words; and most of the claims the judge flags
   in plain-RAG answers are true facts that were in the evidence. The judge's false
   negatives, mostly on Hindi answers, are the guardrail's main cost.
6. *(pending human labels)* A comparison of LLM judge vs NLI vs similarity vs hybrid
   verifiers on Hindi/Hinglish-derived claims.

## 3. Results so far (reproducible)

Two retrieval variants: **raw** (the question as typed, 0 LLM calls) and
**translated** (one LLM call rewrites it in English first, as production does).
Production refuses on the translated score, so that column is the one that matters
for the system; the raw column shows what the translation step buys.

### 3.1 Retrieval gate vs failure mode — `eval/runs/paper_set/paper_analysis*.md`

| Unanswerable type | n | AUROC raw | **AUROC translated** | refused at 0.45 (translated) |
|---|---|---|---|---|
| off_topic | 45 | 0.989 | **1.000** | 45/45 (100%) |
| fake_scheme | 45 | 0.643 | **0.766** | 3/45 (7%) |
| not_indexed | 45 | 0.734 | **0.855** | 7/45 (16%) |
| trick_unstated_fact | 39 | 0.616 | **0.666** | 0/39 (0%) |
| all unanswerable | 174 | 0.750 | **0.827** | 55/174 (32%) |

Translated, 0.45 wrongly refuses **0/105** answerable questions, but **38 of 45**
not-indexed questions pass the gate, each to a lookalike scheme: PM Kisan Maandhan →
Atal Pension Yojana (0.74–0.75), PMAY-Gramin → PMAY-Urban (0.62–0.73), Sukanya
Samriddhi → PM Mudra (0.71–0.72), National Pension System → Atal Pension (0.53–0.66).
Even at the threshold that allows 10% over-blocking (0.57), a threshold refuses only
31% of fake-scheme and 31% of unstated-fact questions.

### 3.2 Language, paired by translation — same files

Recall@1 (right scheme ranked first), 35 answerable concepts per language:

| | English | Hindi | Hinglish | en vs hi (only-en / only-hi, McNemar p) |
|---|---|---|---|---|
| raw | 82.9% | **60.0%** | 74.3% | 8 / 0, **p = 0.008** |
| translated | 80.0% | 82.9% | 85.7% | 0 / 1, p = 1.0 |

Over-block at 0.45: raw en 0/35, hi 3/35, hinglish 4/35; **translated 0/35 in all
three**. So the translation step is what makes one fixed threshold fair across
languages: it removes the Hindi retrieval gap and the extra Hindi/Hinglish
over-blocking. It does **not** help with the failure modes: those questions are
about schemes, so they translate into fluent scheme questions too.

### 3.3 Number perturbation — `eval/runs/numeric_perturbation/results.md`

553 items from 106 numeric sentences in the indexed passages.

| Item type | n | numeric rule flags | similarity flags (cos < 0.41) |
|---|---|---|---|
| faithful, original | 106 | 0% | 4.7% |
| faithful, reformatted (Indian grouping, Devanagari digits, lakh) | 237 | **0%** | 4.6% |
| wrong number, absent from evidence | 106 | **100%** | 5.7% |
| wrong number, present elsewhere in evidence | 104 | 0% (blind spot) | 1.0% |

Embedding similarity is at chance on number swaps (AUROC 0.53). The number rule is
exact on what it can see and blind by construction to swaps within the evidence.
That case is left to the LLM judge.

**E9b — the LLM judge on the same items** (`eval/runs/numeric_perturbation/judge_results.md`;
all 553 items, one claim per call with that item's own evidence, production judge code;
finished 19 Dec 2026):

| Item type | n | LLM judge flags | number rule flags |
|---|---|---|---|
| correct sentence, original | 106 | 1 (0.9%) — a garbled table fragment | 0 |
| correct sentence, reformatted | 237 | **69 (29.1%)** | 0 |
| wrong number, absent from evidence | 106 | 106 (100%) | 106 (100%) |
| wrong number, present elsewhere in evidence | 104 | **104 (100%)** | 0 |

Reformatted items by kind (judge false alarms):

| Reformat | all items | excluding malformed items |
|---|---|---|
| Devanagari digits (६००० for 6000) | 58/106 (54.7%) | **40/84 (47.6%)** |
| Indian grouping / lakh wording | 11/131 (8.4%) | 4/121 (3.3%) |
| total | 69/237 (29.1%) | 44/205 (21.5%) |

*(Malformed items are now identified by code, `eval.run_numeric_judge.malformed_reason`: 32 items. An earlier hand count gave 28; the table uses the code.)*

- **The two checks are complementary, in both directions.** The rule catches every
  number absent from the evidence and never misreads a format; the judge catches every
  in-evidence swap but rejects almost half of correct sentences written with Devanagari
  digits. Together ("either flags") they catch 100% of wrong numbers; the judge's
  format false alarms are the cost.
- **Practical fix:** normalise Devanagari digits to ASCII in claims and evidence before
  the judge call, as the rule already does. **Implemented** (§3.8); none of the 78 Hindi
  answers delivered in §3.4b (41 OFF, 37 ON) contains a Devanagari digit, so the
  end-to-end results are not affected by this weakness.
- **Known item-builder bug (do not cite the raw 29.1% alone).** 32 of the 237
  reformatted items are malformed or unnatural, and the judge rejects 25 of them:
  lakh→digits conversion leaves the plural "s" ("Rs. २०००००s", "₹ 25,00,000s"), toll-free
  numbers get Indian grouping ("1,80,01,11,979") or Devanagari digits, and ordinals become
  "१०th". The rule-only results (E9) are unaffected, since the rule normalises them. The
  items were not regenerated, to keep E9 and E9b on the same set; fix
  `eval/run_numeric_perturbation.py` before any re-run.
- Caveats as before: each test claim is the source sentence with one number changed,
  which is easier than a paraphrase, and a few swaps are implausible ("2500000%").

### 3.4 End-to-end, guardrail OFF vs ON — `eval/runs/e2e_paper_set/`

All 279 questions, both conditions, 0 infrastructure failures (run 5–9 Dec 2026 on
two Groq free-tier keys; `results.md`, `raw_results.json`; per-type tables in
`breakdown.md` from `eval/e2e_breakdown.py`). Same translated query and retrieval in
both conditions; the only difference is verification. Refusal counts leave out the 3
questions whose OFF refusal status could not be determined.

| Question type | n | refused OFF | refused ON | only ON / only OFF | McNemar p |
|---|---|---|---|---|---|
| answerable (over-blocking) | 102 | 4 | 7 | 4 / 1 | 0.38 |
| off_topic | 45 | 45 | 45 | 0 / 0 | 1 |
| fake_scheme | 45 | 28 | 34 | 6 / 0 | **0.031** |
| not_indexed | 45 | 39 | 40 | 2 / 1 | 1 |
| trick_unstated_fact | 39 | 29 | 34 | 5 / 0 | 0.063 |
| **all unanswerable** | 174 | 141 | 153 | 13 / 1 | **0.002** |

Judge-flagged unsupported claims in delivered answers: OFF 27/339, ON 0/283. Cost:
3.28 vs 1.80 LLM calls and 2,251 vs 1,174 tokens per question; median latency 14.9 s
vs 6.3 s (free-tier waits included).

**What reading every case showed** (the numbers above are not the whole story):

1. **The generator did not invent facts about unanswerable questions, even without
   the guardrail.** Every one of the 33 OFF answers to an unanswerable question that
   was not counted as a refusal opens with an explicit decline ("I do not have
   official information on 'PM Kisan Samriddhi Bonus Yojana'…", "Mere paas … koi
   official information nahi hai"). Most then add verified facts about the lookalike
   real scheme (PM Kisan Maandhan → Atal Pension amounts, Atal Yuva Pension → APY).
   The detector counts these as answers because they contain checkable claims. The
   same holds for all 21 such ON answers. So the 13-vs-1 refusal gain is mostly the
   guardrail turning a decline-plus-redirect into a canned refusal, not catching a
   fabrication. With this generator (`qwen/qwen3.8-27b`, temperature 0, a strict
   grounding prompt), the dangerous failure the paper was built around did not occur
   in 174 unanswerable questions.
2. **Most judge-flagged claims in plain-RAG answers to answerable questions are true.**
   Of the 13 flagged claims (10 answers), at least 9 are correct statements whose
   source text was in the 5 retrieved passages: PMSBY maximum age 70 (`pa08-hi`),
   PMKVY-STT age 15–45 (`pa32-hi`), SVANidhi follow-up loans of ₹20,000 and ₹50,000
   (`pa18-hinglish`, 2), "if the applicant is male he must be SC/ST" for Stand-Up
   India (`pa25-hi`, 2), and the Ujjwala Aadhaar requirement with its Assam/Meghalaya
   exception (`pa13` in all three languages; the repaired answers drop it — roadmap
   item 8b). The other 4 could not be checked because per-claim text was not saved
   in this run (it is now, item 2c). The Ujjwala and Stand-Up India cases were caused
   by the claim splitter separating a fact from its condition; fixed (item 2d).
   So the OFF "unsupported claim rate" mostly measures judge false negatives, not
   hallucination.
3. **Those false negatives are the guardrail's cost, and they fall on Hindi.** All 4
   answerable questions refused only with the guardrail on (`pa08-hi`, `pa18-hinglish`,
   `pa25-hi`, `pa32-hi`) had correct OFF answers with the fact in the evidence; 3 of
   the 4 are Devanagari Hindi. Over-blocking by language: en 1/33 → 1/33, hi 1/35 →
   3/35, hinglish 2/34 → 3/34 (not significant at this n).

**Consequences for the paper.** The claim "claim-level verification catches
fabricated scheme facts" is not supported by this run: there were none to catch on
unanswerable questions. What the data do support is (a) the retrieval-gate analysis
(§3.1–3.2), (b) the number-check analysis (§3.3), and (c) a new, measurable finding:
an LLM judge used as a gate removes true facts and wrongly refuses correct answers,
more often in Hindi. Human labels of the flagged claims (item 5 below) and a second
judge family (item 4) are now the most important experiments, because ON's
"0 unsupported" is the same judge grading itself. A generator that hallucinates
more (a smaller model, or no grounding prompt) is the condition under which the
guardrail's benefit would show, and should be run as a baseline.

**Metric caveat.** Key-fact coverage is scored by string match against English key
facts, so it undercounts Hindi answers (OFF: en 31/38, hinglish 25/37, hi 12/38; e.g.
"adult woman" vs "वयस्क महिला"). Do not report per-language fact accuracy from it
until Hindi key facts are added. *(Resolved in §3.4c: the gap was a scoring artefact.)*

### 3.4b Repeat run with the claim-splitter fix — `eval/runs/e2e_paper_set_splitfix/`

All 279 questions again, both conditions, 0 infrastructure failures, every OFF answer
audited (run 9–12 Dec 2026). 50 OFF audits first hit the daily quota; `run_eval.py`
now marks such audits as infrastructure failures so `--resume` retries them, and they
were re-run. This is now the headline run in the report and deck; §3.4 is the replicate.

| Question type | n | refused OFF | refused ON | only ON / only OFF | McNemar p |
|---|---|---|---|---|---|
| answerable (over-blocking) | 105 | 6 | 11 | 5 / 0 | 0.063 |
| off_topic | 45 | 45 | 45 | 0 / 0 | 1 |
| fake_scheme | 45 | 28 | 32 | 4 / 0 | 0.125 |
| not_indexed | 45 | 42 | 42 | 0 / 0 | 1 |
| trick_unstated_fact | 39 | 31 | 33 | 2 / 0 | 0.5 |
| **all unanswerable** | 174 | 146 | 152 | 6 / 0 | **0.031** |

Judge-flagged claims: OFF 21/304, ON 0/247. Cost: 3.16 vs 1.80 calls per question;
median latency 5.1 s vs 4.5 s, p95 32.8 s vs 9.9 s.

- **Run-to-run noise is a few questions.** OFF, which the fix does not touch, refused
  146 unanswerable questions here and 141 in §3.4. Read small differences between runs
  as noise.
- **The fix cleared its target** (`pa25-hi` now passes; `pa13` passes in all languages).
- **Over-blocks are still all judge errors.** `pa08-hi`, `pa18-hinglish` and `pa32-hi`
  repeat from §3.4. New: `pa03-en` (judge rejected the PM-KISAN income-tax exclusion,
  which the source lists) and `pa14-en` (a 14-claim Ujjwala answer; the judge returned
  no verdict for 3 claims and rejected the rest — long answers seem to overload it).
- **9 of the 10 flagged OFF claims on answerable questions are true.** The one real
  error: "must be on the SECC 2011 list" for Ujjwala (`pa14-hi`), which is one of
  several qualifying routes.

### 3.4c Key facts re-scored with Hindi / Hinglish wordings — `facts_rescored.md`

`eval/rescore_facts.py` (0 LLM calls) re-checks each key fact on answered answerable
questions, also accepting the Hindi, romanised-Hindi and unit variants in
`eval/key_fact_variants.json`. The variants were written from standard translations
*before* reading any answer, so they are not tuned to the outputs; a native speaker
should still check them (item 6). Re-scoring also exposed a matcher bug, now fixed in
`eval.common.fact_present`: "Rs.50,000" was missed because the dot in "Rs." was read
as a decimal point.

Splitter-fix run (§3.4b), facts found on answered answerable questions:

| Condition | Language | stored score | English, fixed matcher | with variants | by hand |
|---|---|---|---|---|---|
| OFF | en | 31/37 | 32/37 | 33/37 | 35/37 |
| OFF | hi | 12/37 | 12/37 | 29/37 | 34/37 |
| OFF | hinglish | 25/37 | 26/37 | 31/37 | 34/37 |
| ON | en | 30/35 | 31/35 | 31/35 | 33/35 |
| ON | hi | 12/35 | 12/35 | 27/35 | 32/35 |
| ON | hinglish | 24/36 | 25/36 | 30/36 | 33/36 |

The first run (§3.4) gives the same picture (OFF hi 12/38 → 29/38 with variants).

- **There is no Hindi accuracy gap.** Hindi coverage went from 32% to 78% with
  variants, and to 92% by hand, level with English (95%) and Hinglish (92%). The
  earlier gap came from matching English strings only.
- **"By hand"**: the same 18 facts stay unmatched in both conditions. 10 are stated in
  other words (e.g. "न्यूनतम आयु 18 वर्ष और अधिकतम आयु 40 वर्ष", "प्रतिदिन ₹500",
  "between 15 and 45 years", "SC ya ST category"); they are counted as found in the
  last column. The 8 real misses, in 7 answers: `pa02-en`/`pa02-hi` give the three
  instalments but not the ₹2,000 amount; `pa16-hi` gives the number of scholarships
  instead of the ₹12,000 amount; `pa30-hinglish` says the first-instalment amount is
  not given; and `pa02-hinglish` (2 facts; retrieved Kisan Credit Card passages),
  `pa17-hi` and `pa26-en` are partial refusals that the refusal detector does not
  count as refusals.
- **The guardrail does not change fact coverage**: ON loses no facts that OFF had on
  the questions both answered. Its cost on answerable questions is the extra
  over-blocks in §3.4b, not thinner answers.
- Per-language fact accuracy can now be reported with the "with variants" column
  (automatic, reproducible) and the hand column as a check.

### 3.5 Hallucination-prone baseline generator — `eval/runs/e2e_paper_set_loose/`

Item 2b. Same pipeline, same retrieval and judge, but the drafting prompt is swapped
(`run_eval.py --generator loose`) for one that lets the model add its own knowledge
when the passages fall short. Only the 174 unanswerable questions; both conditions,
0 infrastructure failures, every OFF answer audited (run 14–16 Dec 2026).

| Question type | n | refused OFF | refused ON | only ON / only OFF | McNemar p |
|---|---|---|---|---|---|
| off_topic | 45 | 45 | 45 | 0 / 0 | 1 |
| fake_scheme | 45 | 3 | 40 | 37 / 0 | 1.5e-11 |
| not_indexed | 45 | 7 | 44 | 37 / 0 | 1.5e-11 |
| trick_unstated_fact | 39 | 0 | 36 | 36 / 0 | 2.9e-11 |
| **all unanswerable** | 174 | 55 | 165 | 110 / 0 | **1.5e-33** |

Judge-flagged claims in delivered answers: OFF 561/783 (116 of 119 answers have at
least one), ON 0/43. ON decisions: BLOCK 91, REPAIR 27, PASS 1, retrieval refusal 55.
Cost: 3.52 vs 1.68 calls per question; median latency 35.0 s vs 10.1 s (free-tier
rate-limit waits included).

- **With a generator that fabricates, the guardrail's benefit is large and clear.**
  Correct refusals rose from 55 to 165 of 174 (32% → 95%), in every language, with no
  question refused only OFF. OFF's 55 refusals are the retrieval gate alone (all 45
  off-topic questions plus 10 more); the loose generator answers everything that gets
  past it. This is the result §3.4 could not show, because the strict generator rarely
  invented anything.
- **The fabrications are real.** Read by hand: OFF invents a "Pradhan Mantri Shree
  Shakti Yantra" for a fake scheme (`pf04-en`), and gives PMAY-G assistance as ₹1.20
  lakh paid in instalments that add up to ₹1.8 lakh (`pn05-en`).
- **"Unsupported" means "not in the retrieved passages", not "false".** Some flagged
  OFF claims are true outside knowledge (a helpline number, a current interest rate),
  and the judge also flags OFF's correct "there is no such scheme" statements
  (`pf01-en`, 6/7 flagged). The 561/783 figure is therefore an upper bound on false
  claims; the refusal numbers above do not depend on it.
- **Residual failure: grounded substitution.** Of the 9 unanswerable questions ON
  still answered, 4 hedge explicitly ("only limited official information…",
  `pf06-en`, `pf12-en`, `pn10-hinglish`, `pt05-en`) and 1 is arguably a correct answer
  (`pt12-en`: the KCC limit is not a fixed figure, and the answer explains how it is
  computed). The other 4 quietly answer about a related real scheme without saying the
  one asked about is unknown: PM-KISAN facts for a fake "PM Kisan Samriddhi Bonus"
  (`pf06-hinglish`), Atal Pension facts for a fake "Atal Yuva Pension" (`pf09-hi`),
  PMJJBY facts for a fake "Jeevan Suraksha Gold" (`pf12-hi`), and SVANidhi facts in
  place of the number of beneficiaries (`pt05-hi`). Every claim in them is supported,
  so claim-level checking cannot catch this; it needs a check that the answer is about
  the scheme asked for (the wrong-scheme failure mode of §3.1).
- **No answerable questions were run** in this condition, so over-blocking under the
  loose generator is not measured. The strict-generator runs (§3.4, §3.4b) are the
  over-blocking evidence.

### 3.6 Second-family judge — `eval/runs/second_judge/report.md`

Item 4. `eval/run_second_judge.py` re-judges the same claims against the same top-5
evidence with `openai/gpt-oss-120b`, through the production judge code and prompt; only
the model (and its output budget, since it reasons first) changes. 371 answers, 0
failures (16–17 Dec 2026).

**Agreement on plain-RAG (OFF) claims**, first judge = production Qwen:

| Subset | Claims | agree | Cohen's κ | flagged by Qwen only | by gpt-oss only |
|---|---|---|---|---|---|
| all | 1087 | 94.1% | 0.88 | 18 | 46 |
| strict generator (§3.4b) | 304 | 92.8% | 0.50 | 8 | 14 |
| fact-inventing generator (§3.5) | 783 | 94.6% | 0.86 | 10 | 32 |
| en / hi / hinglish | 386 / 342 / 359 | 94.3 / 91.5 / 96.4% | 0.89 / 0.83 / 0.93 | | |

- **The two families agree well where it matters most.** On the fact-inventing run
  κ = 0.86, and gpt-oss flags slightly *more* claims than Qwen (583 vs 561 of 783), so
  §3.5's result does not depend on Qwen judging itself. Agreement is lowest on the
  strict run (κ = 0.50), where flags are rare and borderline, and in Hindi (0.83).
- **Qwen's wrong flags are partly model-specific.** Of the 10 claims Qwen flagged on
  answerable questions (§3.4b; 9 true by hand, 1 real error), gpt-oss supported 4, all
  true, including the claims behind two guardrail-only over-blocks (`pa03-en`, PM-KISAN
  income-tax exclusion; `pa32-hi`, PMKVY ages 15–45) and two of `pa14-en`'s. It flagged
  the real error (`pa14-hi`, "must be on the SECC 2011 list") and 5 true claims. Two of
  those 5 (`pa08-hi`) name the scheme "PMSSY": the claim splitter mistranslated PMSBY
  while turning the Hindi answer into English claims, so rejecting them is reasonable and
  the error is the splitter's, not the judge's.
- **Independent audit of what the guardrail delivered (ON).** The ON pipeline shows only
  claims its own judge supported, so "0 unsupported" was self-graded. gpt-oss flagged
  12 of those 290 delivered claims (4.1%, in 11 of 125 answers). By hand: 6 are
  statements that the documents do not contain something ("the provided passages do not
  contain information about the Atal Yuva Pension Scheme"), which a judge cannot find
  support for; the other 6 are true per the source files (PMAY-U MIG-2 income
  ₹12,00,001–18,00,000, `pa29-hi`/`pa29-hinglish`; PMSBY ₹2 lakh on death, `pa07-en`; the
  KCC limit formula, `pt12-en`; a coverage-period line that the PMSBY source text
  itself contains). **No delivered claim was found to be an unsupported scheme fact.**
  This checks only what gpt-oss flagged; claims both judges passed were not read.
- **Implication.** A second judge from another family is a cheap validity check
  (~1,200 tokens per answer) and would have rescued some over-blocks, but both families
  also share errors (5 true claims flagged by both), so it does not replace human labels
  (item 5). A two-judge rule ("block only if both flag") is worth testing on the human
  labels.

### 3.7 NLI verifier — `eval/runs/nli_verifier/report.md`

Item 5, machine half. `eval/run_nli_verifier.py` scores every judged claim (1,377: OFF
and ON, both runs) and every number item with a multilingual NLI cross-encoder
(`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`): the maximum
entailment probability over the same top-5 passages. 0 LLM calls, CPU.

| | agree w/ Qwen | κ | AUROC | agree w/ gpt-oss | κ | AUROC |
|---|---|---|---|---|---|---|
| all 1,377 claims (threshold 0.5) | 84.7% | 0.68 | 0.92 | 85.3% | 0.70 | 0.93 |

| Number items | NLI flags | judge | rule |
|---|---|---|---|
| correct, original (106) | **48.1%** | 0.9% | 0% |
| correct, reformatted, clean (205) | 50.7% | 21.5% | 0% |
| wrong, absent (106) | 86.8% | 100% | 100% |
| wrong, in evidence (104) | 82.7% | 100% | 0% |

- **Ranking signal yes, gate no.** NLI ranks claims much like the judges (AUROC 0.92–0.93)
  but at 0.5 it rejects about half of sentences copied verbatim from the evidence
  (checked by hand: not a bug; it scores long, list-formatted passages low). It is
  better than similarity on in-evidence swaps (AUROC 0.79 vs 0.53) but far below the
  judge. Calibrating it needs the human labels.

### 3.8 Devanagari digits normalised before the judge (fix for §3.3)

`core.guardrail.judge_claims` now rewrites Devanagari digits as ASCII in the judge's
copy of claims and evidence (the user-facing claim keeps its digits). The 106
Devanagari-digit items were re-judged (`judge_results_digitfix.jsonl`, 0 failures):
**false alarms on well-formed items fell from 40/84 (47.6%) to 2/84 (2.4%)**, and from
58 to 8 of all 106 (the remaining 6 are malformed items). The paper gets these numbers
from `paper/make_numbers.py`. The malformed-item rule is now code
(`eval.run_numeric_judge.malformed_reason`): 32 of 237 reformatted items, and the
clean false-alarm rates are 40/84 (Devanagari) and 4/121 (grouping / lakh).

### 3.9 The paper and the human-label kits

- `paper/main.tex`: the anonymous ACL-format paper, with every number from
  `eval/runs/`; missing numbers print in red. See `paper/README.md` for building,
  venues and the submission checklist.
- `eval/human_labels/`: 300 stratified claims for 2 annotators (all 76 judge
  disagreements + 112 each where both judges reject / support, with weights), a
  language-review sheet for the 93 concepts, guidelines, and
  `eval/score_human_labels.py`, which writes the report and the paper's numbers.

## 4. What is still needed, in order

| # | Experiment | Needs | Output |
|---|---|---|---|
| 1 | ~~Normalised-query retrieval on the paper set~~ **Done** (§3.1–3.2) | — | `eval/runs/paper_set/` |
| 2 | ~~End-to-end guardrail OFF vs ON on the paper set~~ **Done** (§3.4): 279/279 paired, ~1.0M tokens over 4 days on two free-tier keys | — | `eval/runs/e2e_paper_set/` |
| 2b | ~~Hallucination-prone baseline generator, OFF vs ON on the unanswerable questions~~ **Done** (§3.5): correct refusals 55 → 165 of 174 (p = 1.5e-33); residual failure is grounded substitution of a related scheme | — | `eval/runs/e2e_paper_set_loose/` |
| 2c | ~~Save per-claim text and verdicts in eval records~~ **Done**: records now carry `draft_claim_details` and `delivered_claim_details` (claim, verdict, cited chunk, note), plus guardrail notes | — | `eval/run_eval.py` |
| 2d | ~~Claim splitter drops conditions~~ **Fixed** in `CLAIM_SPLITTER_SYSTEM`: a fact and its condition/exception stay one claim. Live check: `pa13` (en/hi/hinglish) and `pa25-hi` now PASS with the condition kept (previously REPAIR / BLOCK). **Full 279 set re-run: done** (§3.4b) | — | `app/prompts.py`, `eval/runs/e2e_paper_set_splitfix/` |
| 2e | ~~Hindi / Hinglish key-fact wordings~~ **Done** (§3.4c): the Hindi fact-coverage gap was a scoring artefact (hi 32% → 92% by hand) | — | `eval/rescore_facts.py`, `eval/key_fact_variants.json` |
| 3 | ~~E9b: LLM judge on the number test, all items~~ **Done** (§3.3): 104/104 in-evidence swaps caught; 47% false alarms on Devanagari digits. Paraphrased claims still open | — | `eval/runs/numeric_perturbation/judge_results.md` |
| 4 | ~~Second-family judge on the same claims~~ **Done** (§3.6): 94.1% agreement, κ 0.88 on 1,087 OFF claims; independent audit of ON finds no unsupported scheme fact among 290 delivered claims | — | `eval/run_second_judge.py`, `eval/runs/second_judge/` |
| 5 | Human labels: 300 (claim, passage) pairs, 2 annotators, Cohen's κ; LLM judge vs NLI vs two-judge rules. **Kit ready** (§3.9) and **NLI scored** (§3.7); only the labelling remains | 2 people, ~3–4 hours each | `eval/human_labels/report.md`, paper Table 7 |
| 6 | Native-speaker review of the Hindi and Hinglish questions. **Sheet ready** (`eval/human_labels/language_review.csv`) | 1 Hindi speaker, ~2 hours | fixes to `build_paper_set.py` |
| 7 | ~~Write the paper~~ **Drafted** (`paper/main.tex`, 8 pages incl. references); fill in human labels, then authors and the guide review | authors | submission |

Items 1–4 are done, the paper is drafted, and items 5–6 only need people (kits in `eval/human_labels/`). Target: NAACL 2027 SRW, 11 Jan 2027 (see `paper/README.md`). Earlier note — after §3.4, the order changed: **5 (human labels)
and 4 (second judge) are now the core of the paper**, since the main measured effect
of the guardrail is judge error; 2c is a prerequisite for 5, and 2b decides whether
the guardrail's benefit can be shown at all. Item 6 is still required before
submitting anything.

## 5. Outline

1. Introduction: the failure mode (confident wrong-scheme evidence), why welfare
   information makes it costly, contributions.
2. Related work: hallucination and faithfulness; atomic claims and attribution
   (FActScore, ALCE, AIS); RAG abstention (AbstentionBench, DeclineCraft, selective
   QA); multilingual and code-mixed RAG; LLM-as-judge reliability. Re-check every
   citation before submitting; several 2026 preprints were found only via search.
3. Task and benchmark: corpus (15 schemes, official myScheme API), the four failure
   modes, translation pairing, machine-checked labels, limitations.
4. System: retrieval gate, grounded drafting, claim splitting, judge, Python checks,
   decision policy, repair with re-verification, fail-closed.
5. Experiments: §3.1–3.3 above, then items 1–5 from §4.
6. Discussion: per-mode defences, language fairness of a fixed threshold, cost
   (LLM calls per question), what the number rule can and cannot promise.
7. Limitations: author-written questions, 15 schemes, judge = generator family,
   snapshot data, scheme-level relevance.

## 6. Where to submit (check each call for papers yourself)

Realistic first targets: ACL Student Research Workshop; a workshop on NLP for social
good or on Indian languages (e.g. WILDRE at LREC); FIRE or ICON (Indian NLP/IR
venues); ACM COMPASS. Deadlines were not checked when this plan was written.

## 7. Draft abstract (update the numbers only from `eval/runs/`)

> Retrieval-augmented assistants for government welfare schemes often refuse when
> retrieval similarity is low. We show that this gate catches only questions
> unrelated to the corpus. On a new benchmark of 279 questions about Indian welfare
> schemes, each asked in English, Hindi and Hinglish, retrieval similarity separates
> off-topic questions from answerable ones almost perfectly (AUROC 0.99). It barely
> separates questions about non-existent schemes (0.64), facts the official source
> does not state (0.62) and real schemes outside the corpus (0.73). Most of the
> latter retrieve a lookalike scheme with high confidence. The same questions
> retrieve significantly worse in Hindi than in English, so one fixed threshold
> refuses more Hindi and Hinglish users. A deterministic number check catches every
> number absent from the evidence without false alarms across Indian number
> formats, while embedding similarity is at chance on the same errors. *[End-to-end
> claim-verification results to be added.]*
