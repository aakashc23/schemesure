# Dataset card: translation-paired welfare-scheme RAG benchmark

A data statement for `eval/paper_set.jsonl` and the run outputs in `eval/runs/`.

## Summary

| | |
|---|---|
| Questions | 279 = 93 concepts × English, Hindi (Devanagari), Hinglish (romanised Hindi) |
| Answerable | 105 (35 concepts), each with an expected scheme and key facts |
| Unanswerable | 174 (58 concepts): off-topic 45, fake scheme 45, real scheme not indexed 45, fact the source does not state 39 |
| Corpus | 15 central Government of India schemes, 312 section-aware passages (`data/schemes/`) |
| Built by | `scripts/build_paper_set.py` (deterministic; checks every key fact against the source text, and every "unstated" question against it too) |
| License | Questions, labels and run outputs: CC BY 4.0. Scheme texts: excerpts of public government pages, each with its source URL |

## Fields (`paper_set.jsonl`)

`id` (e.g. `pa01-hi`), `pair_id` (shared by the three language versions), `question`,
`language` (`en` / `hi` / `hinglish`), `answerable`, `expected_scheme`, `key_facts`,
and `category`. For answerable questions, `category` is the kind of fact (benefit
amount, eligibility, ...). For unanswerable ones it is the failure mode
(`off_topic`, `fake_scheme`, `not_indexed`, `trick_unstated_fact`).

Hindi and Hinglish wordings of each key fact, written before any system output
was read, are in `key_fact_variants.json`.

## Curation

- **Source text.** Official government pages only (`*.gov.in`, `*.nic.in`,
  myScheme). Each file records its URL and verification date. Two well-known
  schemes whose official pages could not be fetched were left out rather than
  written from memory, and became "not indexed" questions.
- **Questions.** Written by the authors in English, then in Hindi and Hinglish
  as translations of the same question. They are not collected from real users.
- **Checks.** The build script refuses to write the set if a key fact does not
  occur in the expected scheme's text, or if an "unstated" question's asked-for
  detail does occur in it.
- **Pending.** A native Hindi speaker's review of every Hindi and Hinglish
  question (`human_labels/language_review.csv`). Fixes will be applied in the
  build script and recorded here.

## Speaker and language variety

The Hindi is standard Devanagari Hindi. The Hinglish is Hindi in Latin script, as
typed on phones: informal, with English scheme names and some English words.
Questions were written by the authors, university students in India. Other
regional varieties and other Indian languages are not covered.

## Run outputs (`eval/runs/`)

Every answer, per-claim verdict, cited passage and LLM-call count from the
experiments in the paper. Each folder has a `results.md` or `report.md` that the
paper's tables come from. LLM outputs are model-generated and may contain errors;
they are released for analysis, not as reference answers.

## Intended use and limits

Use it to evaluate abstention and claim verification in multilingual RAG over a
small, fixed corpus. Do not use it as a source of scheme information: rules and
amounts change, and the corpus is a snapshot (see each file's `last_verified`).
The set is small (35 answerable concepts) and author-written. Treat differences
of a few questions as noise.
