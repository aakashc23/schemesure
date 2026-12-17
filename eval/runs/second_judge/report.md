# Second-family judge agreement

- **Date:** 2026-12-17  ·  **first judge:** `qwen/qwen3.8-27b` (production)  ·  **second judge:** `openai/gpt-oss-120b`  ·  **seed:** 0
- **Re-judged:** 246 plain-RAG answers, 1087 claims (answers whose second judgement failed: 0)
- Same claims, same top-k evidence, same judge prompt and code (`core.guardrail.judge_claims`); only the model differs. A claim is *flagged* when its verdict is NOT_SUPPORTED (including a missing verdict or a fake citation).

## Agreement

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
