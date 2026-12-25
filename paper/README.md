# The paper: build, finish, submit

`main.tex` is the anonymous review version of the paper, in the official ACL
template (`acl.sty`, `acl_natbib.bst`, from `acl-org/acl-style-files`). Every
number in it comes from a file in `eval/runs/`.

## Build

```bash
python paper/make_numbers.py
```

```bash
cd paper && latexmk -pdf main.tex
```

`make_numbers.py` writes `generated/numbers.tex` (NLI and digit-fix figures) from
the run outputs. `eval/score_human_labels.py` writes `generated/human_labels.tex`.
Anything not generated yet is printed in **red** in the PDF, so an unfinished
paper can't be submitted by accident.

## What is left before submitting (needs people)

| # | Step | Who | Time | How |
|---|---|---|---|---|
| 1 | Label 300 claims | 2 team members, independently | ~3–4 h each | `eval/human_labels/GUIDELINES.md`, Job 1 |
| 2 | Adjudicate disagreements | both, together | ~30 min | write `claims/adjudication.csv`, re-run the scorer |
| 3 | Review the Hindi and Hinglish questions | 1 native Hindi speaker | ~2 h | `GUIDELINES.md`, Job 2; apply fixes in `scripts/build_paper_set.py` |
| 4 | Re-build the paper | anyone | 2 min | `python eval/score_human_labels.py`, then the build commands above |
| 5 | Read the whole PDF; check every claim about your own work | all authors and the guide | ~1 h | the red text must be gone |
| 6 | Ask the guide to review it, and check whether DTU needs approval to publish | — | — | — |

If the native-speaker review changes questions, re-run the affected experiments,
or list the changed questions in the Limitations section.

## Venues (checked 25 Dec 2026; confirm on each official page)

| Venue | Deadline | Fit |
|---|---|---|
| **NAACL 2027 Student Research Workshop** (San Francisco, 1–5 Jun 2027) | papers by **11 Jan 2027**, via OpenReview; notification 8 Mar | **Best first target.** For student first authors (proof of status needed); long papers up to 8 pages. https://2027.naacl.org/calls/srw/ |
| **Joint CHiPSAL–IndoNLP workshop @ COLING 2027** (Macau, 14–15 May 2027) | CFP open since 21 Nov 2026; check the site | South Asian languages: a direct topical fit. https://chipsal-indonlp.github.io/ |
| SLT-Eval 2027 @ COLING 2027 | direct submissions by 22 Jan 2027 | An evaluation workshop that starts with Indian languages. https://www.aclweb.org/portal/content/1st-speech-and-language-technologies-evaluation-workshop-0 |
| ACL 2027 main conference (via ARR) | ARR cycle 4 Jan 2027 | Not recommended now: it needs the human labels and a larger study to be competitive. |
| arXiv preprint (cs.CL) | any time | A first-time submitter needs an endorsement from an existing cs.CL author, e.g. the guide. |

Realistic plan: finish steps 1–5 by about 8 Jan and submit to the NAACL SRW. If it
isn't accepted, revise using the reviews and submit to CHiPSAL–IndoNLP or another
workshop. No venue guarantees acceptance. This paper's strengths are an honest
paired design, a new translation-paired benchmark and two independent checks on
its own measurements, which are what workshop reviewers look for.

## Double-blind rules

- The PDF is anonymous: no names, no "our previous work", and a neutral system
  name (`\sys` = GroundCheck). Restore the real name for the camera-ready version.
- **Do not link the GitHub repository in the review version**: it shows your
  account name. To share code with reviewers, upload an anonymised copy to
  https://anonymous.4open.science and link that.
- The supplementary material, if any, must be anonymous too.

## Camera-ready (after acceptance)

1. In `main.tex`, change `\usepackage[review]{acl}` to `\usepackage[final]{acl}`.
2. Put the author names and affiliations in `\author{...}`.
3. Set `\sys` to SchemeSure, add the repository link, and add acknowledgements
   (annotators who are not authors, the guide).

## Responsible NLP checklist (ARR / ACL venues): answers to copy

| Question | Answer |
|---|---|
| Limitations section? | Yes, "Limitations". |
| Risks discussed? | Yes, the ethics statement (wrong welfare information; not an official service). |
| Artifacts used and cited? | Yes: models (Qwen, gpt-oss, mDeBERTa NLI, MiniLM), ACL template; §4, App. A. |
| Licenses? | Code MIT; data CC BY 4.0; scheme texts are public government pages (`LICENSE`, `eval/DATASET_CARD.md`). |
| Intended use consistent? | Yes: evaluation and research use, stated in the dataset card. |
| Personal or offensive data? | None: public scheme texts and author-written questions. |
| Documentation of artifacts? | `eval/DATASET_CARD.md`. |
| Dataset statistics? | Table 1 and the dataset card. |
| Computational experiments: parameters, budget, infrastructure? | App. A: hosted API models on a free tier, temperature 0; NLI on CPU; no training. |
| Descriptive statistics with significance? | Yes: exact McNemar tests, Wilson intervals, Cohen's κ. |
| Human annotators: instructions, recruitment, pay, consent, demographics? | Instructions in App. C and `GUIDELINES.md`; annotators are the authors (unpaid); fill in demographics (e.g. native languages) once the labelling is done. |
| AI assistants used? | Yes, for coding and drafting text; stated in the ethics statement. |
