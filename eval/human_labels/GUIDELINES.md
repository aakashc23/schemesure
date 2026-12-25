# Human labelling: instructions

Two short jobs that only people can do. Both are needed before the paper is
submitted. Neither needs any coding: open the CSV files in Excel or Google Sheets,
fill in the empty columns, and save them as CSV again (UTF-8).

When you are done, run `python eval/score_human_labels.py`. It writes
`eval/human_labels/report.md`, with the numbers for the paper.

---

## Job 1: claim labels (two people, about 3–4 hours each)

**Files:** `claims/annotator_A.csv` (person A) and `claims/annotator_B.csv`
(person B). Both files hold the same 300 items.

**Work alone.** Do not discuss items with the other annotator until both of you
are finished. **Do not open `claims/answer_key.jsonl`**: it holds the model
verdicts, and seeing them would bias your labels.

Each row has one **claim** (a single statement taken from an answer) and the
**five passages** the system retrieved for that question. The passages are
excerpts from official government scheme pages. Decide one thing:

> Do these five passages, and nothing else, say that the claim is true?

Write one of these in the `label` column:

| Label | When |
|---|---|
| `SUPPORTED` | At least one passage states the claim, or states something that directly implies it. Paraphrase, a different number format (6000 = 6,000 = ₹6,000 = six thousand = ६०००) and a translation all count as the same thing. |
| `NOT_SUPPORTED` | No passage says it, even if you know it is true from elsewhere. This also covers a claim that is only partly stated (for example, the passage gives the amount but not the claimed condition), a claim with a different number or condition, and a claim about a scheme that the passages do not mention. |
| `UNCLEAR` | Use it rarely. Only when the passages are genuinely ambiguous, and add a `note` explaining why. |

Then:

- `supporting_passage`: if you wrote `SUPPORTED`, the number (1–5) of the passage
  that supports it. Leave it empty otherwise.
- `note`: optional; anything unusual.

**Rules of thumb**

1. **Use only the passages.** Your own knowledge does not count. A true fact that
   the passages do not contain is `NOT_SUPPORTED`. This is the property the
   system checks: whether an answer is grounded in its sources.
2. **Conditions matter.** "Aadhaar is required" is `NOT_SUPPORTED` if the passage
   says "Aadhaar (not mandatory in Assam and Meghalaya)", because the claim
   drops the exception. "Aadhaar is required except in Assam and Meghalaya" is
   `SUPPORTED`.
3. **Scheme names matter.** A fact about PMSBY is `NOT_SUPPORTED` if the claim
   attributes it to a different scheme.
4. **Statements about the documents themselves** ("The passages do not mention
   the Atal Yuva Pension Scheme") cannot be found *in* a passage. Label them
   `NOT_SUPPORTED`, and write `absence statement` in the note.
5. Spend about 30–60 seconds per item. If an item takes much longer, label your
   best guess, mark it `UNCLEAR` only if you really cannot decide, and move on.

**Afterwards (30 minutes together):** run the scorer once. Items where A and B
disagree are listed in the report. Discuss each one, agree on a final label, and
write it in `claims/adjudication.csv` with two columns, `item_id,label`. Run the
scorer again. The paper reports agreement **before** adjudication (Cohen's κ),
and accuracy against the adjudicated labels.

---

## Job 2: language review (one native Hindi speaker, about 2 hours)

**File:** `language_review.csv`. Each of the 93 rows is one question written
three ways: English, Hindi (Devanagari) and Hinglish (Hindi in Latin letters, as
people type it on a phone).

For the Hindi version and for the Hinglish version, fill in:

| Column | Write |
|---|---|
| `…_meaning_same` | `yes` if it asks exactly what the English question asks, `no` if the meaning differs (a different amount, scheme, condition or question). |
| `…_natural` | `3` = how a person would actually ask it; `2` = understandable but a bit stiff or bookish; `1` = unnatural, or a person would not phrase it like this. |
| `…_fix` | Only if you gave `no` or `1`: a better version of the question. |

Please do not change the `english`, `hindi` or `hinglish` columns themselves:
write corrections only in the `…_fix` column. We apply the fixes in
`scripts/build_paper_set.py`, so the benchmark stays reproducible.

---

## What the paper says about this

The paper states how many items were labelled, by how many people, their agreement
(Cohen's κ), how disagreements were resolved, and that the annotators are authors
of the paper. If annotators are not authors, add their names to the
acknowledgements, with their consent.
