"""
Experiment E5 (machine half): a multilingual NLI verifier on the same claims.

The research plan proposed natural-language inference (NLI) as a verifier. This
script scores every claim that the two LLM judges already ruled on
(eval/runs/second_judge/results.jsonl) and every number-perturbation item
(eval/runs/numeric_perturbation/items.jsonl) with a multilingual NLI
cross-encoder, using the same top-5 evidence passages. It makes 0 LLM calls and
runs on CPU.

WHAT IS MEASURED
  * For each claim, the entailment probability against each evidence passage
    (premise = passage, hypothesis = claim). The claim's score is the MAXIMUM over
    passages: a claim is supported if ANY passage entails it, as for the judge.
  * Agreement of "NLI supported (score >= threshold)" with each LLM judge, Cohen's
    kappa, and the AUROC of the raw score against each judge's verdict.
  * On the number test: how often NLI flags correct sentences (false alarms) and
    wrong numbers (detections), next to the Python rule and the LLM judge.

WHAT IS NOT MEASURED
  Accuracy. Neither LLM judge is ground truth. Once people have labelled the
  annotation sample (eval/human_labels/), `eval/score_human_labels.py` compares
  every verifier, this one included, against the human labels.

Run:  python eval/run_nli_verifier.py              # score everything, write report
      python eval/run_nli_verifier.py --report-only
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.common import auroc, fmt_interval  # noqa: E402
from eval.run_second_judge import cohen_kappa  # noqa: E402

MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
OUT_DIR = ROOT / "eval" / "runs" / "nli_verifier"
JUDGE_FILE = ROOT / "eval" / "runs" / "second_judge" / "results.jsonl"
NUMERIC_DIR = ROOT / "eval" / "runs" / "numeric_perturbation"
THRESHOLD = 0.5


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def load_judged_claims(path: Path = JUDGE_FILE) -> list[dict]:
    """One row per claim, with both judges' verdicts and its evidence ids."""
    rows: list[dict] = []
    for line in io.open(path, encoding="utf-8"):
        if not line.strip():
            continue
        unit = json.loads(line)
        condition = unit.get("condition", "off")
        for index, claim in enumerate(unit["claims"]):
            rows.append({
                "key": f"{unit['run']}|{condition}|{unit['id']}|{index}",
                "run": unit["run"], "condition": condition, "id": unit["id"],
                "language": unit["language"], "answerable": unit["answerable"],
                "category": unit["category"], "claim": claim,
                "evidence_ids": unit["evidence_ids"],
                "qwen_supported": unit["first_verdicts"][index] == "SUPPORTED",
                "gptoss_supported": unit["second_verdicts"][index] == "SUPPORTED",
            })
    return rows


def load_numeric_items(path: Path = NUMERIC_DIR / "judge_results.jsonl") -> list[dict]:
    rows = []
    for line in io.open(path, encoding="utf-8"):
        if line.strip():
            item = json.loads(line)
            item["key"] = f"num|{item['source_chunk_id']}|{item['kind']}|{item['claim']}"
            rows.append(item)
    return rows


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


class NLIScorer:
    """Entailment probability of (premise, hypothesis) pairs, batched, on CPU."""

    def __init__(self, model_name: str = MODEL, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail_index = labels["entailment"]
        self.batch_size = batch_size

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        out: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            enc = self.tokenizer([p for p, _ in batch], [h for _, h in batch],
                                 truncation="only_first", max_length=320,
                                 padding=True, return_tensors="pt")
            with self.torch.no_grad():
                probs = self.model(**enc).logits.softmax(dim=-1)
            out.extend(float(p) for p in probs[:, self.entail_index])
        return out


def max_over_passages(scorer, claim: str, passages: list[str]) -> tuple[float, int]:
    """(best entailment probability, index of the passage that gave it)."""
    scores = scorer.entailment([(passage, claim) for passage in passages])
    best = max(range(len(scores)), key=scores.__getitem__)
    return scores[best], best


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def agreement_rows(rows: list[dict], threshold: float) -> list[str]:
    lines = ["| Subset | Claims | NLI supports | agree w/ Qwen | κ (Qwen) | AUROC (Qwen) "
             "| agree w/ gpt-oss | κ (gpt-oss) | AUROC (gpt-oss) | κ on claims both judges agree on |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def line(name: str, subset: list[dict]) -> str:
        if not subset:
            return f"| {name} | 0 | | | | | | | | |"
        nli = [r["nli_score"] >= threshold for r in subset]
        cells = [name, str(len(subset)), fmt_interval(sum(nli), len(subset))]
        for judge in ("qwen_supported", "gptoss_supported"):
            pairs = [(a, r[judge]) for a, r in zip(nli, subset)]
            agree = sum(a == b for a, b in pairs)
            kappa = cohen_kappa(pairs)
            pos = [r["nli_score"] for r in subset if r[judge]]
            neg = [r["nli_score"] for r in subset if not r[judge]]
            area = auroc(pos, neg) if pos and neg else None
            cells += [f"{100 * agree / len(subset):.1f}%",
                      "n/a" if kappa is None else f"{kappa:.2f}",
                      "n/a" if area is None else f"{area:.3f}"]
        both = [r for r in subset if r["qwen_supported"] == r["gptoss_supported"]]
        kappa_both = cohen_kappa([(r["nli_score"] >= threshold, r["qwen_supported"]) for r in both])
        cells.append("n/a" if kappa_both is None else f"{kappa_both:.2f} (n={len(both)})")
        return "| " + " | ".join(cells) + " |"

    lines.append(line("all", rows))
    for run, label in (("e2e_paper_set_splitfix", "strict generator"),
                       ("e2e_paper_set_loose", "fact-inventing generator")):
        for condition in ("off", "on"):
            subset = [r for r in rows if r["run"] == run and r["condition"] == condition]
            if subset:
                lines.append(line(f"{label}, guardrail {condition.upper()}", subset))
    for language in ("en", "hi", "hinglish"):
        lines.append(line(f"language: {language}", [r for r in rows if r["language"] == language]))
    return lines


def numeric_rows(items: list[dict], threshold: float, malformed) -> list[str]:
    lines = ["| Item type | n | NLI flags (score < threshold) | LLM judge flags | number rule flags |",
             "|---|---|---|---|---|"]
    groups = [("correct, original", lambda i: i["kind"] == "faithful_original"),
              ("correct, reformatted (clean)", lambda i: i["kind"] == "faithful_format" and not malformed(i)),
              ("wrong number, absent from evidence", lambda i: i["kind"] == "perturbed_out"),
              ("wrong number, present elsewhere in evidence", lambda i: i["kind"] == "perturbed_in")]
    for name, keep in groups:
        rows = [i for i in items if keep(i)]
        nli = sum(i["nli_score"] < threshold for i in rows)
        judge = sum(bool(i.get("judge_flag")) for i in rows)
        rule = sum(bool(i.get("rule_flags")) for i in rows)
        lines.append(f"| {name} | {len(rows)} | {fmt_interval(nli, len(rows))} | "
                     f"{fmt_interval(judge, len(rows))} | {fmt_interval(rule, len(rows))} |")
    pos = [i["nli_score"] for i in items if i["kind"].startswith("faithful") and not malformed(i)]
    neg = [i["nli_score"] for i in items if i["kind"] == "perturbed_in"]
    lines.append("")
    lines.append(f"AUROC of the NLI score, correct (clean) vs in-evidence wrong numbers: "
                 f"**{auroc(pos, neg):.3f}** (0.5 = chance).")
    return lines


def build_report(claims: list[dict], numeric: list[dict], meta: dict) -> str:
    from eval.run_numeric_judge import malformed_reason

    out = ["# NLI verifier vs the two LLM judges (E5, machine half)\n",
           f"- **Date:** {meta['date']} · **model:** `{meta['model']}` · **threshold:** "
           f"entailment ≥ {meta['threshold']} · 0 LLM calls",
           "- A claim's score is its highest entailment probability over the same top-5 "
           "passages the judges saw (premise = passage, hypothesis = claim).",
           "- Neither judge is ground truth: these are agreement figures. Accuracy needs the "
           "human labels (`eval/human_labels/`).\n",
           "## Agreement with the LLM judges\n"]
    out += agreement_rows(claims, meta["threshold"])
    out.append("")
    if numeric:
        out.append("## Number-perturbation items\n")
        out += numeric_rows(numeric, meta["threshold"], malformed_reason)
        out.append("")
    disagree = [r for r in claims if (r["nli_score"] >= meta["threshold"]) != r["qwen_supported"]
                and r["qwen_supported"] == r["gptoss_supported"]]
    out.append(f"## Claims where NLI disagrees with both judges ({len(disagree)})\n")
    out.append("First 15, for reading by hand:\n")
    for r in disagree[:15]:
        verdict = "supports" if r["nli_score"] >= meta["threshold"] else "rejects"
        out.append(f"- `{r['id']}` ({r['condition']}), NLI {verdict} ({r['nli_score']:.2f}), "
                   f"both judges {'support' if r['qwen_supported'] else 'reject'}: *{r['claim'][:160]}*")
    out.append("\nRegenerate: `python eval/run_nli_verifier.py --report-only`.\n")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def _score_all(rows: list[dict], text_of, scorer, done: dict, fh, claim_field: str) -> None:
    for n, row in enumerate(rows, start=1):
        if row["key"] in done:
            continue
        passages = [text_of(cid) for cid in row["evidence_ids"]]
        score, best = max_over_passages(scorer, row[claim_field], passages)
        record = {"key": row["key"], "nli_score": round(score, 4),
                  "nli_best_evidence": row["evidence_ids"][best]}
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        done[row["key"]] = record
        if n % 100 == 0:
            print(f"  {n}/{len(rows)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="NLI verifier on the judged claims (0 LLM calls).")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores_path = OUT_DIR / "scores.jsonl"
    done: dict[str, dict] = {}
    if scores_path.exists():
        for line in io.open(scores_path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                done[row["key"]] = row

    claims = load_judged_claims()
    numeric = load_numeric_items() if (NUMERIC_DIR / "judge_results.jsonl").exists() else []

    if not args.report_only:
        from app.config import Settings
        from core.ingest import get_collection

        stored = get_collection(Settings()).get(include=["documents"])
        by_id = dict(zip(stored["ids"], stored["documents"]))
        scorer = NLIScorer(args.model)
        print(f"{len(done)} already scored; {len(claims)} claims and {len(numeric)} number items")
        with io.open(scores_path, "a", encoding="utf-8") as fh:
            _score_all(claims, by_id.__getitem__, scorer, done, fh, "claim")
            _score_all(numeric, by_id.__getitem__, scorer, done, fh, "claim")

    for row in claims + numeric:
        if row["key"] in done:
            row["nli_score"] = done[row["key"]]["nli_score"]
    claims = [r for r in claims if "nli_score" in r]
    numeric = [r for r in numeric if "nli_score" in r]
    meta = {"date": date.today().isoformat(), "model": args.model, "threshold": args.threshold}
    (OUT_DIR / "report.md").write_text(build_report(claims, numeric, meta), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'report.md'} ({len(claims)} claims, {len(numeric)} number items)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
