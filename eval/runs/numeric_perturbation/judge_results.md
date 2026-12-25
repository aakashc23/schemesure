# Number-perturbation test, LLM judge (E9b)

- **Date:** 2026-12-19  ·  **model:** `qwen/qwen3.8-27b`  ·  **seed:** 0
- **Judged:** 553 items from 106 sentences, one claim per call, each with its own top-5 evidence
- A claim is **flagged** when the production judge (`core.guardrail.judge_claims`, including the Python check that the cited passage was retrieved) returns NOT_SUPPORTED.
- Items are a seeded random sample of sentences; the quota decides how many.

## Flag rates: judge vs the Python number check, on the same items

For correct items a flag is a **false alarm**; for wrong-number items it is a **detection**.

| Item type | n | LLM judge flags | Python number check flags | either flags |
|---|---|---|---|---|
| `faithful_original` | 106 | 0.9% [0.2-5.2] | 0.0% [0.0-3.5] | 0.9% [0.2-5.2] |
| `faithful_format` | 237 | 29.1% [23.7-35.2] | 0.0% [0.0-1.6] | 29.1% [23.7-35.2] |
| `perturbed_out` | 106 | 100.0% [96.5-100.0] | 100.0% [96.5-100.0] | 100.0% [96.5-100.0] |
| `perturbed_in` | 104 | 100.0% [96.4-100.0] | 0.0% [0.0-3.6] | 100.0% [96.4-100.0] |

## Wrong numbers the judge passed (0)

These reach the user in production: the number exists elsewhere in the evidence, so the Python check cannot see them either.


## Correct sentences the judge rejected (70)

- `faithful_original`: *3,000/- Second Instalment Childbirth is registered.*
- `faithful_format`: *National Means-cum-Merit Scholarship Scheme (Benefits): - Under this scheme, १००००० fresh scholarships @ ₹12,000/- per annum (₹1,000 per month) are awarded to the meritorious stude*
- `faithful_format`: *Atal Pension Yojana (How to Apply): Helpline Number - - Toll Free Helpline number for APY Scheme is 1800-११०-069 Mode: Offline One can visit the nearest Bank branch or Post Office *
- `faithful_format`: *Pradhan Mantri Suraksha Bima Yojana (Benefits): - On Death- the Nominee shall get Rs. २०००००s.*
- `faithful_format`: *For cases with exposure above ₹ 25,00,000s: - Profile of the unit (includes names of promoters, other directors in the company, the activity being undertaken addresses of all offic*
- `faithful_format`: *For cases with exposure above ₹ २५०००००s: - Profile of the unit (includes names of promoters, other directors in the company, the activity being undertaken addresses of all offices*
- `faithful_format`: *- For continuing the scholarship in class 10th and 12th, the awardees should get clear promotion from class 9th to class १०th and from class 11th to class 12th in the first attempt*
- `faithful_format`: *Pradhan Mantri Ujjwala Yojana (Eligibility): - If she is not falling in the above 2 categories, then she can stake her claim to be a beneficiary under Poor household by submitting *
- `faithful_format`: *However, in case of subscribers who joined the scheme before ३१st March 2016 and have received the Government Co-Contribution, shall not receive the same including the accrued inco*
- `faithful_format`: *National Means-cum-Merit Scholarship Scheme (Eligibility): - Scholastic Aptitude Test (SAT), ९० minutes duration: 90 multiple-choice questions covering subjects, namely, science, s*
- `faithful_format`: *Kisan Credit Card (Benefits): In case the revision of the scale of finance for any year by the district-level committee exceeds the notional hike of १०% contemplated while fixing t*
- `faithful_format`: *Pradhan Mantri Matru Vandana Yojana (Overview): For the second child, the benefit of ₹६०००/- is to be provided subject to second child is a girl child, in one installment after the*

Regenerate: `python eval/run_numeric_judge.py --report-only`.
