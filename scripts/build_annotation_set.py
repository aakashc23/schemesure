"""
Build the two kits that need people: claim labels (item 5) and a language review (item 6).

1. CLAIM LABELS (eval/human_labels/claims/)
   A seeded, stratified sample of claims that both LLM judges already ruled on
   (eval/runs/second_judge/results.jsonl), each with the same five evidence
   passages the judges saw. Two people label every item independently, WITHOUT
   seeing any model verdict. `eval/score_human_labels.py` then reports their
   agreement (Cohen's kappa) and how well each verifier matches them.

   Strata (so the interesting cases are not drowned by easy ones):
     disagree       the two judges disagree          -> all of them
     both_reject    both judges say NOT_SUPPORTED    -> random sample
     both_support   both judges say SUPPORTED        -> random sample
   Each item carries its stratum's weight (population / sample), so overall
   accuracy can be re-weighted back to the full claim population.

2. LANGUAGE REVIEW (eval/human_labels/language_review.csv)
   Every question concept with its English, Hindi and Hinglish versions side by
   side, for one native Hindi speaker to check meaning and naturalness.

Output is UTF-8 CSV with a byte-order mark, so Excel and Google Sheets show
Devanagari correctly. The answer key (model verdicts, strata) is kept in a
separate file that annotators must not open.

Run:  python scripts/build_annotation_set.py            # 300 claims, seed 13
      python scripts/build_annotation_set.py --n 200
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

JUDGE_FILE = ROOT / "eval" / "runs" / "second_judge" / "results.jsonl"
PAPER_SET = ROOT / "eval" / "paper_set.jsonl"
OUT_DIR = ROOT / "eval" / "human_labels"

ANNOTATOR_COLUMNS = ["item_id", "answer_language", "claim",
                     "passage_1", "passage_2", "passage_3", "passage_4", "passage_5",
                     "label", "supporting_passage", "note"]
REVIEW_COLUMNS = ["pair_id", "category", "answerable", "english",
                  "hindi", "hindi_meaning_same", "hindi_natural", "hindi_fix",
                  "hinglish", "hinglish_meaning_same", "hinglish_natural", "hinglish_fix"]


def load_claims(path: Path = JUDGE_FILE) -> list[dict]:
    """One row per judged claim, with both verdicts and its evidence ids."""
    rows: list[dict] = []
    for line in io.open(path, encoding="utf-8"):
        if not line.strip():
            continue
        unit = json.loads(line)
        condition = unit.get("condition", "off")
        for index, claim in enumerate(unit["claims"]):
            qwen = unit["first_verdicts"][index] == "SUPPORTED"
            gptoss = unit["second_verdicts"][index] == "SUPPORTED"
            rows.append({
                "source_key": f"{unit['run']}|{condition}|{unit['id']}|{index}",
                "run": unit["run"], "condition": condition, "question_id": unit["id"],
                "language": unit["language"], "category": unit["category"],
                "answerable": unit["answerable"], "claim": claim,
                "evidence_ids": unit["evidence_ids"],
                "qwen_supported": qwen, "gptoss_supported": gptoss,
                "stratum": "disagree" if qwen != gptoss else
                           ("both_support" if qwen else "both_reject"),
            })
    return rows


def sample_claims(rows: list[dict], n: int, seed: int) -> list[dict]:
    """
    All disagreements, then the rest split evenly between both_reject and
    both_support (or all of a stratum, if it is smaller than its share).
    Within a stratum the sample is uniform. Returns a shuffled list with weights.
    """
    rng = random.Random(seed)
    by_stratum: dict[str, list[dict]] = {"disagree": [], "both_reject": [], "both_support": []}
    for row in sorted(rows, key=lambda r: r["source_key"]):
        by_stratum[row["stratum"]].append(row)

    chosen = {"disagree": list(by_stratum["disagree"])[:n]}
    remaining = n - len(chosen["disagree"])
    reject_share = min(len(by_stratum["both_reject"]), remaining // 2)
    support_share = min(len(by_stratum["both_support"]), remaining - reject_share)
    reject_share = min(len(by_stratum["both_reject"]), remaining - support_share)
    chosen["both_reject"] = rng.sample(by_stratum["both_reject"], reject_share)
    chosen["both_support"] = rng.sample(by_stratum["both_support"], support_share)

    sample: list[dict] = []
    for stratum, picked in chosen.items():
        weight = len(by_stratum[stratum]) / len(picked) if picked else 0.0
        for row in picked:
            sample.append({**row, "weight": round(weight, 4)})
    rng.shuffle(sample)
    for number, row in enumerate(sample, start=1):
        row["item_id"] = f"c{number:03d}"
    return sample


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with io.open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def annotator_rows(sample: list[dict], text_of) -> list[dict]:
    """The blind sheet: claim and passages only, empty label columns."""
    rows = []
    for item in sample:
        row = {"item_id": item["item_id"], "answer_language": item["language"],
               "claim": item["claim"], "label": "", "supporting_passage": "", "note": ""}
        for number, chunk_id in enumerate(item["evidence_ids"][:5], start=1):
            row[f"passage_{number}"] = f"[{chunk_id}] {text_of(chunk_id)}"
        rows.append(row)
    return rows


def review_rows(questions: list[dict]) -> list[dict]:
    by_pair: dict[str, dict] = {}
    for q in questions:
        entry = by_pair.setdefault(q["pair_id"], {
            "pair_id": q["pair_id"], "category": q["category"],
            "answerable": "yes" if q["answerable"] else "no"})
        entry[{"en": "english", "hi": "hindi", "hinglish": "hinglish"}[q["language"]]] = q["question"]
    return [by_pair[key] for key in sorted(by_pair)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the human-labelling kits.")
    parser.add_argument("--n", type=int, default=300, help="claims to sample")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    from app.config import Settings
    from core.ingest import get_collection

    stored = get_collection(Settings()).get(include=["documents"])
    by_id = dict(zip(stored["ids"], stored["documents"]))

    rows = load_claims()
    sample = sample_claims(rows, args.n, args.seed)
    sheet = annotator_rows(sample, by_id.__getitem__)
    claims_dir = OUT_DIR / "claims"
    for who in ("A", "B"):
        _write_csv(claims_dir / f"annotator_{who}.csv", ANNOTATOR_COLUMNS, sheet)
    key_fields = ["item_id", "source_key", "run", "condition", "question_id", "language",
                  "category", "answerable", "stratum", "weight", "qwen_supported",
                  "gptoss_supported", "evidence_ids", "claim"]
    with io.open(claims_dir / "answer_key.jsonl", "w", encoding="utf-8") as fh:
        for item in sorted(sample, key=lambda r: r["item_id"]):
            fh.write(json.dumps({k: item[k] for k in key_fields}, ensure_ascii=False) + "\n")

    questions = [json.loads(l) for l in io.open(PAPER_SET, encoding="utf-8") if l.strip()]
    _write_csv(OUT_DIR / "language_review.csv", REVIEW_COLUMNS, review_rows(questions))

    counts = Counter(item["stratum"] for item in sample)
    population = Counter(row["stratum"] for row in rows)
    print(f"Sampled {len(sample)} of {len(rows)} claims: "
          + ", ".join(f"{k} {counts[k]}/{population[k]}" for k in population))
    print(f"Wrote {claims_dir}/annotator_A.csv, annotator_B.csv, answer_key.jsonl")
    print(f"Wrote {OUT_DIR / 'language_review.csv'} ({len(review_rows(questions))} concepts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
