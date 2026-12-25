# NLI verifier vs the two LLM judges (E5, machine half)

- **Date:** 2026-12-25 · **model:** `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` · **threshold:** entailment ≥ 0.5 · 0 LLM calls
- A claim's score is its highest entailment probability over the same top-5 passages the judges saw (premise = passage, hypothesis = claim).
- Neither judge is ground truth: these are agreement figures. Accuracy needs the human labels (`eval/human_labels/`).

## Agreement with the LLM judges

| Subset | Claims | NLI supports | agree w/ Qwen | κ (Qwen) | AUROC (Qwen) | agree w/ gpt-oss | κ (gpt-oss) | AUROC (gpt-oss) | κ on claims both judges agree on |
|---|---|---|---|---|---|---|---|---|---|
| all | 1377 | 64.0% [61.4-66.5] | 84.7% | 0.68 | 0.920 | 85.3% | 0.70 | 0.929 | 0.73 (n=1301) |
| strict generator, guardrail OFF | 304 | 91.4% [87.8-94.1] | 88.5% | 0.19 | 0.720 | 91.8% | 0.48 | 0.838 | 0.26 (n=282) |
| strict generator, guardrail ON | 247 | 94.7% [91.2-96.9] | 94.7% | 0.00 | n/a | 94.7% | 0.41 | 0.838 | 0.00 (n=237) |
| fact-inventing generator, guardrail OFF | 783 | 41.9% [38.5-45.4] | 79.6% | 0.56 | 0.906 | 79.6% | 0.56 | 0.914 | 0.59 (n=741) |
| fact-inventing generator, guardrail ON | 43 | 95.3% [84.5-98.7] | 95.3% | 0.00 | n/a | 90.7% | -0.05 | 0.951 | 0.00 (n=41) |
| language: en | 494 | 67.0% [62.7-71.0] | 86.4% | 0.71 | 0.912 | 86.4% | 0.71 | 0.921 | 0.75 (n=466) |
| language: hi | 425 | 58.6% [53.8-63.2] | 82.1% | 0.64 | 0.904 | 84.7% | 0.69 | 0.933 | 0.72 (n=392) |
| language: hinglish | 458 | 65.7% [61.3-69.9] | 85.4% | 0.70 | 0.945 | 84.7% | 0.68 | 0.934 | 0.71 (n=443) |

## Number-perturbation items

| Item type | n | NLI flags (score < threshold) | LLM judge flags | number rule flags |
|---|---|---|---|---|
| correct, original | 106 | 48.1% [38.8-57.5] | 0.9% [0.2-5.2] | 0.0% [0.0-3.5] |
| correct, reformatted (clean) | 205 | 50.7% [43.9-57.5] | 21.5% [16.4-27.6] | 0.0% [0.0-1.8] |
| wrong number, absent from evidence | 106 | 86.8% [79.0-92.0] | 100.0% [96.5-100.0] | 100.0% [96.5-100.0] |
| wrong number, present elsewhere in evidence | 104 | 82.7% [74.3-88.8] | 100.0% [96.4-100.0] | 0.0% [0.0-3.6] |

AUROC of the NLI score, correct (clean) vs in-evidence wrong numbers: **0.794** (0.5 = chance).

## Claims where NLI disagrees with both judges (168)

First 15, for reading by hand:

- `pa08-hi` (off), NLI supports (0.92), both judges reject: *The maximum age to join the Prime Minister's Insurance Scheme (PMSSY) is 70 years.*
- `pa08-hi` (off), NLI supports (0.98), both judges reject: *The age eligibility for the Prime Minister's Insurance Scheme (PMSSY) is determined by the age nearest to the applicant's birthday.*
- `pf13-en` (off), NLI rejects (0.48), both judges support: *The available information covers PM SVANidhi.*
- `pf13-en` (off), NLI supports (1.00), both judges reject: *The available information does not mention a specific pension scheme for street vendors.*
- `pf13-en` (off), NLI supports (1.00), both judges reject: *The available information does not mention the registration process for a specific pension scheme for street vendors.*
- `pa30-hi` (off), NLI rejects (0.36), both judges support: *The amount of the first instalment under the Prime Minister Matru Vandana Yojana is 3,000 rupees*
- `pt12-hi` (off), NLI supports (0.98), both judges reject: *A specific Kisan Credit Card amount cannot be stated without knowing the specific crop financing level.*
- `pt12-en` (off), NLI rejects (0.49), both judges support: *The Kisan Credit Card limit is calculated using a formula based on the scale of finance for the crop.*
- `pa07-hi` (off), NLI rejects (0.04), both judges support: *Under the PM Suraksha Bima Yojana, the nominee receives Rs 2,00,000 in the event of death due to an accident.*
- `pa03-en` (off), NLI rejects (0.30), both judges support: *The PM-KISAN scheme explicitly excludes all persons who paid Income Tax in the last assessment year*
- `pa07-hinglish` (off), NLI rejects (0.24), both judges support: *Under the PM Suraksha Bima Yojana, the nominee receives Rs. 2 Lakhs if the insured person dies due to an accident.*
- `pa01-hi` (off), NLI rejects (0.37), both judges support: *Under the PM Kisan Yojana, eligible farmers' families receive an amount of Rs 6,000 per year.*
- `pa24-hi` (off), NLI supports (1.00), both judges reject: *Under the Stand-Up India scheme, a joint loan of up to Rs 100 lakh is provided.*
- `pa24-hi` (off), NLI rejects (0.47), both judges support: *Under the Stand-Up India scheme, the minimum loan amount is Rs 10 lakh.*
- `pa14-hi` (off), NLI supports (0.98), both judges reject: *To be eligible for the Ujjwala Yojana, the woman must be included in the SECC 2011 list.*

Regenerate: `python eval/run_nli_verifier.py --report-only`.
