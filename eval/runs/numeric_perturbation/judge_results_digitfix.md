# Number-perturbation test, LLM judge (E9b)

- **Date:** 2026-12-25  ·  **model:** `qwen/qwen3.8-27b`  ·  **seed:** 0
- **Judged:** 106 items from 106 sentences, one claim per call, each with its own top-5 evidence
- A claim is **flagged** when the production judge (`core.guardrail.judge_claims`, including the Python check that the cited passage was retrieved) returns NOT_SUPPORTED.
- Items are a seeded random sample of sentences; the quota decides how many.

## Flag rates: judge vs the Python number check, on the same items

For correct items a flag is a **false alarm**; for wrong-number items it is a **detection**.

| Item type | n | LLM judge flags | Python number check flags | either flags |
|---|---|---|---|---|
| `faithful_original` | 0 | n/a (n=0) | n/a (n=0) | n/a (n=0) |
| `faithful_format` | 106 | 7.5% [3.9-14.2] | 0.0% [0.0-3.5] | 7.5% [3.9-14.2] |
| `perturbed_out` | 0 | n/a (n=0) | n/a (n=0) | n/a (n=0) |
| `perturbed_in` | 0 | n/a (n=0) | n/a (n=0) | n/a (n=0) |

## Wrong numbers the judge passed (0)

These reach the user in production: the number exists elsewhere in the evidence, so the Python check cannot see them either.


## Correct sentences the judge rejected (8)

- `faithful_format`: *For cases with exposure above ₹ २५०००००s: - Profile of the unit (includes names of promoters, other directors in the company, the activity being undertaken addresses of all offices*
- `faithful_format`: *Stand-Up India (Overview): १००००००० to at least one Scheduled Caste (SC) or Scheduled Tribe (ST) borrower and at least one woman borrower per bank branch for setting up a greenfiel*
- `faithful_format`: *३०००/- Second Instalment Childbirth is registered.*
- `faithful_format`: *The scheme facilitates micro credit/Loan up to Rs. २००००००s to income generating micro enterprises engaged in the non farm sector in manufacturing, trading or service sectors inclu*
- `faithful_format`: *Stand-Up India (Benefits): - Facilitation of composite loan (inclusive of term loan and working capital) between ₹१००००००s and ₹100 Lakhs.*
- `faithful_format`: *Kisan Credit Card (Documents Required): - Security documents for loan limit above Rs.1.60 lakhs / Rs.३०००००s, as applicable.*
- `faithful_format`: *Pradhan Mantri Mudra Yojana (Documents Required): (Applicable for all cases from Rs.2 Lacs and above).Projected balance sheets for one year in case of working capital limits and fo*
- `faithful_format`: *- Kishore: Covering loans above Rs.50,000/- and upto Rs. ५०००००s.*

Regenerate: `python eval/run_numeric_judge.py --report-only`.
