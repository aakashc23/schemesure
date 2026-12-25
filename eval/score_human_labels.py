"""
Score the human labels: annotator agreement, and every verifier against people.

Reads the sheets made by scripts/build_annotation_set.py once two people have
filled them in:

  eval/human_labels/claims/annotator_A.csv, annotator_B.csv   (label column filled)
  eval/human_labels/claims/adjudication.csv                   (optional: item_id,label)
  eval/human_labels/language_review.csv                       (optional, filled)

A claim's human label is the label both annotators gave; where they differ, the
adjudicated label if there is one, otherwise the item is left out (and counted).
UNCLEAR is left out too. NOT_SUPPORTED is the positive class: a verifier that
flags a claim people call NOT_SUPPORTED is a true positive.

Verifiers compared (all read from files already in the repository):
  qwen            the production judge
  gpt-oss         the second-family judge
  either judge    flags if EITHER judge flags (stricter)
  both judges     flags only if BOTH flag (the "two-judge rule")
  nli             entailment < 0.5 (eval/runs/nli_verifier/scores.jsonl), if present

Writes eval/human_labels/report.md. 0 LLM calls.

Run:  python eval/score_human_labels.py
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_second_judge import cohen_kappa  # noqa: E402

LABEL_DIR = ROOT / "eval" / "human_labels"
CLAIMS_DIR = LABEL_DIR / "claims"
NLI_SCORES = ROOT / "eval" / "runs" / "nli_verifier" / "scores.jsonl"
VALID = {"SUPPORTED", "NOT_SUPPORTED", "UNCLEAR"}


def normalise_label(raw: str) -> str | None:
    """Accept common spellings ("supported", "not supported", "NS", "S", "?")."""
    text = (raw or "").strip().upper().replace(" ", "_").replace("-", "_")
    aliases = {"S": "SUPPORTED", "YES": "SUPPORTED", "Y": "SUPPORTED",
               "NS": "NOT_SUPPORTED", "NO": "NOT_SUPPORTED", "N": "NOT_SUPPORTED",
               "UNSUPPORTED": "NOT_SUPPORTED", "?": "UNCLEAR", "U": "UNCLEAR"}
    text = aliases.get(text, text)
    return text if text in VALID else None


def read_labels(path: Path) -> dict[str, str | None]:
    with io.open(path, encoding="utf-8-sig", newline="") as fh:
        return {row["item_id"]: normalise_label(row.get("label", "")) for row in csv.DictReader(fh)}


def combine(a: dict, b: dict, adjudicated: dict) -> tuple[dict[str, str], dict[str, int]]:
    """Final human label per item, plus counts of what was left out and why."""
    final: dict[str, str] = {}
    counts = {"agreed": 0, "adjudicated": 0, "unresolved": 0, "unclear": 0, "missing": 0}
    for item_id in sorted(set(a) | set(b)):
        la, lb = a.get(item_id), b.get(item_id)
        if la is None or lb is None:
            counts["missing"] += 1
            continue
        if la == lb:
            label = la
            counts["agreed"] += 1
        elif adjudicated.get(item_id):
            label = adjudicated[item_id]
            counts["adjudicated"] += 1
        else:
            counts["unresolved"] += 1
            continue
        if label == "UNCLEAR":
            counts["unclear"] += 1
            continue
        final[item_id] = label
    return final, counts


def binary_metrics(pairs: list[tuple[bool, bool]], weights: list[float] | None = None) -> dict:
    """pairs = (verifier flags, human says NOT_SUPPORTED)."""
    weights = weights or [1.0] * len(pairs)
    tp = sum(w for (p, h), w in zip(pairs, weights) if p and h)
    fp = sum(w for (p, h), w in zip(pairs, weights) if p and not h)
    fn = sum(w for (p, h), w in zip(pairs, weights) if not p and h)
    tn = sum(w for (p, h), w in zip(pairs, weights) if not p and not h)
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall else None)
    return {"n": len(pairs), "accuracy": (tp + tn) / total if total else None,
            "precision": precision, "recall": recall, "f1": f1,
            "kappa": cohen_kappa(pairs)}


def _pct(value) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def verifier_flags(key: dict, nli: dict) -> dict[str, bool | None]:
    qwen = not key["qwen_supported"]
    gpt = not key["gptoss_supported"]
    score = nli.get(key["source_key"])
    return {"qwen": qwen, "gpt-oss": gpt, "either judge": qwen or gpt,
            "both judges": qwen and gpt,
            "nli": None if score is None else score < 0.5}


def claims_report(a: dict, b: dict, adjudicated: dict, keys: list[dict], nli: dict) -> list[str]:
    out = ["## Claim labels\n"]
    both = [i for i in a if a.get(i) and b.get(i)]
    kappa = cohen_kappa([(a[i] == "NOT_SUPPORTED", b[i] == "NOT_SUPPORTED") for i in both
                         if "UNCLEAR" not in (a[i], b[i])])
    raw_agree = sum(a[i] == b[i] for i in both)
    out.append(f"- Items labelled by both annotators: {len(both)}; raw agreement "
               f"{_pct(raw_agree / len(both) if both else None)}; Cohen's κ "
               f"(SUPPORTED vs NOT_SUPPORTED, UNCLEAR left out): "
               f"{'n/a' if kappa is None else f'{kappa:.2f}'}")
    final, counts = combine(a, b, adjudicated)
    out.append(f"- Final labels: {len(final)} ({counts['agreed']} agreed, "
               f"{counts['adjudicated']} adjudicated); left out: {counts['unresolved']} "
               f"unresolved, {counts['unclear']} UNCLEAR, {counts['missing']} unlabelled.")
    out.append(f"- NOT_SUPPORTED among final labels: "
               f"{sum(v == 'NOT_SUPPORTED' for v in final.values())}/{len(final)}\n")

    by_id = {k["item_id"]: k for k in keys}
    labelled = [by_id[i] for i in sorted(final) if i in by_id]
    out.append("### Each verifier against the human labels (positive class = NOT_SUPPORTED)\n")
    out.append("Weighted accuracy re-weights the strata back to the full claim population.\n")
    out.append("| Verifier | n | accuracy | weighted accuracy | precision | recall | F1 | κ with humans |")
    out.append("|---|---|---|---|---|---|---|---|")
    for name in ("qwen", "gpt-oss", "either judge", "both judges", "nli"):
        rows = [(verifier_flags(k, nli)[name], final[k["item_id"]] == "NOT_SUPPORTED", k["weight"])
                for k in labelled if verifier_flags(k, nli)[name] is not None]
        if not rows:
            out.append(f"| {name} | 0 | | | | | | |")
            continue
        m = binary_metrics([(p, h) for p, h, _ in rows])
        mw = binary_metrics([(p, h) for p, h, _ in rows], [w for _, _, w in rows])
        kappa_text = "n/a" if m["kappa"] is None else f"{m['kappa']:.2f}"
        out.append(f"| {name} | {m['n']} | {_pct(m['accuracy'])} | {_pct(mw['accuracy'])} | "
                   f"{_pct(m['precision'])} | {_pct(m['recall'])} | {_pct(m['f1'])} | "
                   f"{kappa_text} |")
    out.append("")
    out.append("### Production judge (qwen) by answer language\n")
    out.append("| Language | n | accuracy | precision | recall |")
    out.append("|---|---|---|---|---|")
    for language in ("en", "hi", "hinglish"):
        rows = [(not k["qwen_supported"], final[k["item_id"]] == "NOT_SUPPORTED")
                for k in labelled if k["language"] == language]
        m = binary_metrics(rows)
        out.append(f"| {language} | {m['n']} | {_pct(m['accuracy'])} | {_pct(m['precision'])} | "
                   f"{_pct(m['recall'])} |")
    out.append("")
    return out


def latex_macros(a: dict, b: dict, adjudicated: dict, keys: list[dict], nli: dict) -> str:
    """The numbers the paper quotes, as LaTeX macros (paper/generated/human_labels.tex)."""
    both = [i for i in a if a.get(i) and b.get(i)]
    kappa = cohen_kappa([(a[i] == "NOT_SUPPORTED", b[i] == "NOT_SUPPORTED") for i in both
                         if "UNCLEAR" not in (a[i], b[i])])
    agree = sum(a[i] == b[i] for i in both) / len(both) if both else None
    final, _ = combine(a, b, adjudicated)
    by_id = {k["item_id"]: k for k in keys}
    labelled = [by_id[i] for i in sorted(final) if i in by_id]

    def cell(value) -> str:
        return "--" if value is None else f"{100 * value:.1f}"

    rows = []
    for name in ("qwen", "gpt-oss", "either judge", "both judges", "nli"):
        data = [(verifier_flags(k, nli)[name], final[k["item_id"]] == "NOT_SUPPORTED", k["weight"])
                for k in labelled if verifier_flags(k, nli)[name] is not None]
        if not data:
            continue
        m = binary_metrics([(p, h) for p, h, _ in data])
        mw = binary_metrics([(p, h) for p, h, _ in data], [w for _, _, w in data])
        kappa_cell = "--" if m["kappa"] is None else f"{m['kappa']:.2f}"
        rows.append(f"{name} & {m['n']} & {cell(m['accuracy'])} & {cell(mw['accuracy'])} & "
                    f"{cell(m['precision'])} & {cell(m['recall'])} & {kappa_cell} \\\\")
    lines = [
        "% Written by eval/score_human_labels.py. Do not edit by hand.",
        "\\renewcommand{\\HLdone}{1}",
        f"\\renewcommand{{\\HLitems}}{{{len(both)}}}",
        f"\\renewcommand{{\\HLagree}}{{{cell(agree)}\\%}}",
        f"\\renewcommand{{\\HLkappa}}{{{'--' if kappa is None else f'{kappa:.2f}'}}}",
        f"\\renewcommand{{\\HLfinal}}{{{len(final)}}}",
        f"\\renewcommand{{\\HLnotsupported}}{{{sum(v == 'NOT_SUPPORTED' for v in final.values())}}}",
        "\\renewcommand{\\HLtable}{" + "\n".join(rows) + "}",
    ]
    return "\n".join(lines) + "\n"


def review_report(path: Path) -> list[str]:
    with io.open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = ["## Language review\n", "| Version | reviewed | same meaning | natural (mean of 1–3) | fixes suggested |",
           "|---|---|---|---|---|"]
    for lang in ("hindi", "hinglish"):
        done = [r for r in rows if (r.get(f"{lang}_meaning_same") or "").strip()]
        same = sum(r[f"{lang}_meaning_same"].strip().lower() in ("y", "yes", "same", "1", "true")
                   for r in done)
        scores = [int(r[f"{lang}_natural"]) for r in done
                  if (r.get(f"{lang}_natural") or "").strip() in ("1", "2", "3")]
        fixes = sum(bool((r.get(f"{lang}_fix") or "").strip()) for r in rows)
        mean = f"{sum(scores) / len(scores):.2f}" if scores else "n/a"
        out.append(f"| {lang} | {len(done)}/{len(rows)} | {same}/{len(done)} | {mean} | {fixes} |")
    out.append("")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Score the human labels (0 LLM calls).")
    parser.parse_args()
    key_path = CLAIMS_DIR / "answer_key.jsonl"
    if not key_path.exists():
        print("No annotation set yet: run scripts/build_annotation_set.py first.")
        return 1
    keys = [json.loads(l) for l in io.open(key_path, encoding="utf-8") if l.strip()]
    a = read_labels(CLAIMS_DIR / "annotator_A.csv")
    b = read_labels(CLAIMS_DIR / "annotator_B.csv")
    adjudicated: dict[str, str] = {}
    if (CLAIMS_DIR / "adjudication.csv").exists():
        adjudicated = {k: v for k, v in read_labels(CLAIMS_DIR / "adjudication.csv").items() if v}
    nli: dict[str, float] = {}
    if NLI_SCORES.exists():
        for line in io.open(NLI_SCORES, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                nli[row["key"]] = row["nli_score"]

    out = ["# Human labels: agreement and verifier accuracy\n"]
    if not any(a.values()) or not any(b.values()):
        out.append("**Not labelled yet.** Fill in `claims/annotator_A.csv` and "
                   "`claims/annotator_B.csv` (see `GUIDELINES.md`), then re-run.\n")
    else:
        out += claims_report(a, b, adjudicated, keys, nli)
        generated = ROOT / "paper" / "generated"
        generated.mkdir(parents=True, exist_ok=True)
        (generated / "human_labels.tex").write_text(
            latex_macros(a, b, adjudicated, keys, nli), encoding="utf-8")
        print(f"Wrote {generated / 'human_labels.tex'} (the paper picks it up on the next build)")
    review = LABEL_DIR / "language_review.csv"
    if review.exists():
        out += review_report(review)
    (LABEL_DIR / "report.md").write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {LABEL_DIR / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
