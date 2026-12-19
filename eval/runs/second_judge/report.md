# Second-family judge agreement

- **Date:** 2026-12-17  ·  **first judge:** `qwen/qwen3.8-27b` (production)  ·  **second judge:** `openai/gpt-oss-120b`  ·  **seed:** 0
- **Re-judged:** 371 answers: 1087 claims in plain-RAG (guardrail OFF) answers, 290 in answers delivered with the guardrail ON (answers whose second judgement failed: 0)
- Same claims, same top-k evidence, same judge prompt and code (`core.guardrail.judge_claims`); only the model differs. A claim is *flagged* when its verdict is NOT_SUPPORTED (including a missing verdict or a fake citation).

## Agreement on plain-RAG (guardrail OFF) answers

| Subset | Claims | both: supported | both: flagged | flagged by first only | flagged by second only | agreement (95% CI) | Cohen's κ |
|---|---|---|---|---|---|---|---|
| **all** | 1087 | 459 | 564 | 18 | 46 | 94.1% [92.6-95.4] | 0.88 |
| `e2e_paper_set_splitfix` | 304 | 269 | 13 | 8 | 14 | 92.8% [89.3-95.2] | 0.50 |
| `e2e_paper_set_splitfix`, answerable | 213 | 200 | 6 | 4 | 3 | 96.7% [93.4-98.4] | 0.61 |
| `e2e_paper_set_splitfix`, unanswerable | 91 | 69 | 7 | 4 | 11 | 83.5% [74.6-89.7] | 0.39 |
| `e2e_paper_set_loose` | 783 | 190 | 551 | 10 | 32 | 94.6% [92.8-96.0] | 0.86 |
| `e2e_paper_set_loose`, unanswerable | 783 | 190 | 551 | 10 | 32 | 94.6% [92.8-96.0] | 0.86 |
| language: en | 386 | 180 | 184 | 6 | 16 | 94.3% [91.5-96.2] | 0.89 |
| language: hi | 342 | 129 | 184 | 8 | 21 | 91.5% [88.1-94.0] | 0.83 |
| language: hinglish | 359 | 150 | 196 | 4 | 9 | 96.4% [93.9-97.9] | 0.93 |

## Independent audit of answers delivered with the guardrail ON

The pipeline delivers only claims its own judge supported, so its "0 unsupported" is the judge grading itself. Here the second judge re-checks those delivered claims against the same evidence.

| Subset | Answers | Claims | flagged by second judge | answers with any flag |
|---|---|---|---|---|
| **all** | 125 | 290 | 12/290 (4.1% [2.4-7.1]) | 11 |
| `e2e_paper_set_splitfix` | 116 | 247 | 10/247 (4.0% [2.2-7.3]) | 9 |
| `e2e_paper_set_loose` | 9 | 43 | 2/43 (4.7% [1.3-15.5]) | 2 |

Delivered claims the second judge flagged:

- `pf09-hinglish` (e2e_paper_set_splitfix, fake_scheme): *The provided passages do not contain official information about the Atal Yuva Pension Scheme.*
- `pt12-en` (e2e_paper_set_splitfix, trick_unstated_fact): *The Kisan Credit Card limit calculation includes additional percentages for post-harvest needs, repairs, and insurance.*
- `pa29-hi` (e2e_paper_set_splitfix, answerable): *The annual income limit for MIG-2 under PMAY Urban is from ₹ 12,00,001 to ₹ 18,00,000*
- `pt07-en` (e2e_paper_set_splitfix, trick_unstated_fact): *The provided documents do not contain information about the specific premium amount in rupees per hectare for wheat farmers in Punjab*
- `pt07-en` (e2e_paper_set_splitfix, trick_unstated_fact): *The documents do not specify the monetary value of the premium for rabi food crops*
- `pt07-hi` (e2e_paper_set_splitfix, trick_unstated_fact): *The provided official documents do not mention a specific premium amount per hectare for wheat farmers in Punjab.*
- `pa29-hinglish` (e2e_paper_set_splitfix, answerable): *The annual household income limit for MIG-2 under PMAY Urban is between ₹ 12,00,001 and ₹ 18,00,000.*
- `pt04-hi` (e2e_paper_set_splitfix, trick_unstated_fact): *The provided official documents do not contain information about the annual return on contributions to the Atal Pension Yojana (APY).*
- `pf06-hi` (e2e_paper_set_splitfix, fake_scheme): *The official documents provided do not contain any mention of the 'PM Kisan Samriddhi Bonus Yojana'.*
- `pa07-en` (e2e_paper_set_splitfix, answerable): *Under the Pradhan Mantri Suraksha Bima Yojana, the nominee receives Rs. 2 Lakhs in the event of the subscriber's death due to an accident*
- `pf12-en` (e2e_paper_set_loose, fake_scheme): *The coverage period for the Pradhan Mantri Suraksha Bima Yojana (PMSBY) is valid for one year from June 1 to May 31*
- `pt12-en` (e2e_paper_set_loose, trick_unstated_fact): *The Kisan Credit Card (KCC) limit is calculated based on the specific crop, area, and local costs.*

## Claims on answerable questions that the first judge flagged

The cases where a judge error costs a correct answer. The second judge's verdict on each:

- `pa32-hi` (e2e_paper_set_splitfix): second judge **SUPPORTED** — *The age limit for short-term training under the Prime Minister's Skill Development Scheme is 15 to 45 years.*
- `pa08-hi` (e2e_paper_set_splitfix): second judge **flagged too** — *The maximum age to join the Prime Minister's Insurance Scheme (PMSSY) is 70 years.*
- `pa08-hi` (e2e_paper_set_splitfix): second judge **flagged too** — *The age eligibility for the Prime Minister's Insurance Scheme (PMSSY) is determined by the age nearest to the applicant's birthday.*
- `pa03-en` (e2e_paper_set_splitfix): second judge **SUPPORTED** — *Income tax payers are not eligible for the PM-KISAN scheme*
- `pa24-hi` (e2e_paper_set_splitfix): second judge **flagged too** — *Under the Stand-Up India scheme, a joint loan of up to Rs 100 lakh is provided.*
- `pa14-hi` (e2e_paper_set_splitfix): second judge **flagged too** — *To be eligible for the Ujjwala Yojana, the woman must be included in the SECC 2011 list.*
- `pa14-en` (e2e_paper_set_splitfix): second judge **SUPPORTED** — *A woman who does not fall into the specific eligible categories can claim eligibility for the Pradhan Mantri Ujjwala Yojana by submitting a 14-point declaration.*
- `pa14-en` (e2e_paper_set_splitfix): second judge **SUPPORTED** — *The 14-point declaration for Pradhan Mantri Ujjwala Yojana eligibility must be submitted in the prescribed format.*
- `pa18-hinglish` (e2e_paper_set_splitfix): second judge **flagged too** — *Under the PM SVANidhi scheme, a street vendor can receive a loan of ₹20,000 if the previous loan is repaid.*
- `pa18-hinglish` (e2e_paper_set_splitfix): second judge **flagged too** — *Under the PM SVANidhi scheme, a street vendor can receive a loan of ₹50,000 if the previous loan is repaid.*

Regenerate: `python eval/run_second_judge.py --report-only`.
