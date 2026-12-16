# Second-family judge agreement

- **Date:** 2026-12-16  ·  **first judge:** `qwen/qwen3.8-27b` (production)  ·  **second judge:** `openai/gpt-oss-120b`  ·  **seed:** 0
- **Re-judged:** 201 plain-RAG answers, 814 claims (answers whose second judgement failed: 0)
- Same claims, same top-k evidence, same judge prompt and code (`core.guardrail.judge_claims`); only the model differs. A claim is *flagged* when its verdict is NOT_SUPPORTED (including a missing verdict or a fake citation).

## Agreement

| Subset | Claims | both: supported | both: flagged | flagged by first only | flagged by second only | agreement (95% CI) | Cohen's κ |
|---|---|---|---|---|---|---|---|
| **all** | 814 | 404 | 366 | 14 | 30 | 94.6% [92.8-95.9] | 0.89 |
| `e2e_paper_set_splitfix` | 304 | 269 | 13 | 8 | 14 | 92.8% [89.3-95.2] | 0.50 |
| `e2e_paper_set_splitfix`, answerable | 213 | 200 | 6 | 4 | 3 | 96.7% [93.4-98.4] | 0.61 |
| `e2e_paper_set_splitfix`, unanswerable | 91 | 69 | 7 | 4 | 11 | 83.5% [74.6-89.7] | 0.39 |
| `e2e_paper_set_loose` | 510 | 135 | 353 | 6 | 16 | 95.7% [93.6-97.1] | 0.89 |
| `e2e_paper_set_loose`, unanswerable | 510 | 135 | 353 | 6 | 16 | 95.7% [93.6-97.1] | 0.89 |
| language: en | 293 | 156 | 123 | 5 | 9 | 95.2% [92.1-97.1] | 0.90 |
| language: hi | 261 | 116 | 124 | 7 | 14 | 92.0% [88.0-94.7] | 0.84 |
| language: hinglish | 260 | 132 | 119 | 2 | 7 | 96.5% [93.6-98.2] | 0.93 |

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
