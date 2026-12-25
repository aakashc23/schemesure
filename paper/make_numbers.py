"""
Write paper/generated/numbers.tex: the NLI and digit-fix numbers the paper quotes,
computed from the saved run outputs (0 LLM calls). Re-run after any of these files
change, then rebuild the PDF.

  eval/runs/nli_verifier/scores.jsonl
  eval/runs/second_judge/results.jsonl
  eval/runs/numeric_perturbation/judge_results.jsonl
  eval/runs/numeric_perturbation/judge_results_digitfix.jsonl   (if present)

Run from the repository root:  python paper/make_numbers.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.common import auroc  # noqa: E402
from eval.run_nli_verifier import load_judged_claims, load_numeric_items  # noqa: E402
from eval.run_numeric_judge import has_devanagari_digits, malformed_reason  # noqa: E402
from eval.run_second_judge import cohen_kappa  # noqa: E402

RUNS = ROOT / "eval" / "runs"
THRESHOLD = 0.5


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}\\%"


def nli_macros() -> list[str]:
    scores = {}
    for line in io.open(RUNS / "nli_verifier" / "scores.jsonl", encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            scores[row["key"]] = row["nli_score"]
    claims = [dict(r, nli=scores[r["key"]]) for r in load_judged_claims() if r["key"] in scores]
    items = [dict(i, nli=scores[i["key"]]) for i in load_numeric_items() if i["key"] in scores]

    out = [f"\\renewcommand{{\\NLIn}}{{{len(claims):,}}}".replace(",", "{,}")]
    for judge, suffix in (("qwen_supported", "Q"), ("gptoss_supported", "G")):
        pairs = [(c["nli"] >= THRESHOLD, c[judge]) for c in claims]
        agree = sum(a == b for a, b in pairs)
        out.append(f"\\renewcommand{{\\NLIagree{suffix}}}{{{_pct(agree, len(pairs))}}}")
        out.append(f"\\renewcommand{{\\NLIkappa{suffix}}}{{{cohen_kappa(pairs):.2f}}}")
    q_auc = auroc([c["nli"] for c in claims if c["qwen_supported"]],
                  [c["nli"] for c in claims if not c["qwen_supported"]])
    g_auc = auroc([c["nli"] for c in claims if c["gptoss_supported"]],
                  [c["nli"] for c in claims if not c["gptoss_supported"]])

    groups = {
        "NLIorig": [i for i in items if i["kind"] == "faithful_original"],
        "NLIfmt": [i for i in items if i["kind"] == "faithful_format"],
        "NLIout": [i for i in items if i["kind"] == "perturbed_out"],
        "NLIin": [i for i in items if i["kind"] == "perturbed_in"],
    }
    for name, rows in groups.items():
        flagged = sum(i["nli"] < THRESHOLD for i in rows)
        out.append(f"\\renewcommand{{\\{name}}}{{{_pct(flagged, len(rows))}}}")
    clean = [i["nli"] for i in items if i["kind"].startswith("faithful") and not malformed_reason(i)]
    swapped = [i["nli"] for i in groups["NLIin"]]
    swap_auc = auroc(clean, swapped)
    orig_flag = sum(i["nli"] < THRESHOLD for i in groups["NLIorig"])

    finding = (
        f"As a ranking signal it tracks both judges (AUROC {q_auc:.2f} against the "
        f"production judge's verdicts, {g_auc:.2f} against the second judge's), but at a "
        f"fixed threshold it is miscalibrated for this text: it rejects "
        f"{orig_flag} of {len(groups['NLIorig'])} source sentences copied verbatim from "
        f"the evidence (Table~\\ref{{tab:numbers}}), mostly long, list-formatted passages. "
        f"On in-evidence number swaps it is better than embedding similarity (AUROC "
        f"{swap_auc:.2f} vs 0.53) but far below the judge. An off-the-shelf NLI model is "
        f"thus usable as a score, not as a gate, until it is calibrated on labelled "
        f"claims."
    )
    out.append(f"\\renewcommand{{\\NLIfinding}}{{{finding}}}")
    return out


def digit_macros() -> list[str]:
    path = RUNS / "numeric_perturbation" / "judge_results_digitfix.jsonl"
    if not path.exists():
        return []
    fixed = {}
    for line in io.open(path, encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            fixed[(row["source_chunk_id"], row["kind"], row["claim"])] = row
    before = {}
    for line in io.open(RUNS / "numeric_perturbation" / "judge_results.jsonl", encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            if has_devanagari_digits(row["claim"]):
                before[(row["source_chunk_id"], row["kind"], row["claim"])] = row
    keys = [k for k in before if k in fixed]
    if len(keys) < len(before):
        return [f"\\renewcommand{{\\DIGITfinding}}{{\\pending{{digit-fix run incomplete: "
                f"{len(keys)}/{len(before)}}}}}"]
    clean = [k for k in keys if not malformed_reason(before[k])]
    b = sum(before[k]["judge_flag"] for k in clean)
    a = sum(fixed[k]["judge_flag"] for k in clean)
    b_all = sum(before[k]["judge_flag"] for k in keys)
    a_all = sum(fixed[k]["judge_flag"] for k in keys)
    finding = (f"cuts these false alarms from {b} to {a} of {len(clean)} well-formed items "
               f"({b_all} to {a_all} of all {len(keys)} Devanagari-digit items), and is now "
               f"part of the system's judge.")
    return [f"\\renewcommand{{\\DIGITfinding}}{{{finding}}}"]


def main() -> int:
    lines = ["% Written by paper/make_numbers.py from eval/runs/. Do not edit by hand."]
    lines += nli_macros()
    lines += digit_macros()
    out = ROOT / "paper" / "generated" / "numbers.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
