"""
Second-family judge: does a different model agree with the production judge?

WHY
  In every eval run the same model (Qwen) drafts the answers AND judges them, so
  "the judge found 0 unsupported claims" can be the model agreeing with itself.
  This script re-judges the SAME claims, against the SAME evidence, with a model
  from a different family (default: openai/gpt-oss-120b on Groq) and reports how
  often the two judges agree (raw agreement and Cohen's kappa).

WHAT IS RE-JUDGED
  The plain-RAG (guardrail OFF) answers of finished `run_eval.py` runs. Each of
  them was audited by the production judge, so every claim already carries a
  first verdict (`delivered_claim_details`). For each answer we rebuild the
  evidence the production judge saw (the first top_k passages of
  `retrieval_ranked`) and call the exact production judge,
  `core.guardrail.judge_claims` (one call per answer, the Python citation check
  included), with only the model swapped.

  The second model reasons before it answers, so its output budget is raised
  from the judge's 900 tokens to 4000 (the `RoomyJudge` wrapper). The prompt is
  unchanged.

  Answers are taken run by run in a seeded random order, so a run cut short by
  quota is still a random sample. Results are checkpointed after every call
  (results.jsonl); re-running continues where it stopped.

Run:  python eval/run_second_judge.py --max-tokens 180000 --delay 2
      python eval/run_second_judge.py --report-only
Writes eval/runs/second_judge/results.jsonl and report.md.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.common import fmt_interval  # noqa: E402

OUT_DIR = ROOT / "eval" / "runs" / "second_judge"
DEFAULT_RUNS = ("e2e_paper_set_splitfix", "e2e_paper_set_loose")
DEFAULT_MODEL = "openai/gpt-oss-120b"
LANGS = ("en", "hi", "hinglish")


class RoomyJudge:
    """Pass-through LLM wrapper that gives JSON calls a larger output budget."""

    def __init__(self, inner, max_tokens: int = 4000) -> None:
        self.inner = inner
        self.max_tokens = max_tokens

    def complete_json(self, prompt_name, system, user, max_tokens=None, counter=None):
        return self.inner.complete_json(
            prompt_name, system, user,
            max_tokens=max(max_tokens or 0, self.max_tokens), counter=counter,
        )


def _unit(run: str, condition: str, record: dict, top_k: int) -> dict:
    details = record["delivered_claim_details"]
    return {
        "run": run,
        "condition": condition,
        "id": record["id"],
        "language": record["language"],
        "category": record.get("category"),
        "answerable": bool(record.get("answerable")),
        "evidence_ids": [c["chunk_id"] for c in record["retrieval_ranked"][:top_k]],
        "claims": [d["claim"] for d in details],
        "first_verdicts": [d["verdict"] for d in details],
    }


def load_units(run_names, seed: int, conditions=("off",)) -> list[dict]:
    """
    One unit per delivered answer with claim verdicts: its claims, first verdicts
    and evidence ids. OFF answers carry the production judge's audit; ON answers
    carry the pipeline's own verdicts on what it delivered (all SUPPORTED), so for
    ON the second judge is an independent audit of what users would see.
    """
    units: list[dict] = []
    for run in run_names:
        data = json.loads((ROOT / "eval" / "runs" / run / "raw_results.json").read_text(encoding="utf-8"))
        top_k = data["meta"]["top_k"]
        for condition in conditions:
            batch = [_unit(run, condition, record, top_k) for record in data["records"][condition]
                     if record.get("delivered_claim_details") and not record.get("infra_failure")]
            batch.sort(key=lambda u: u["id"])
            random.Random(seed).shuffle(batch)
            units.extend(batch)
    return units


def unit_key(unit: dict) -> str:
    """OFF keys stay "run|id" so checkpoints written before ON existed still resume."""
    condition = unit.get("condition", "off")
    if condition == "off":
        return f"{unit['run']}|{unit['id']}"
    return f"{unit['run']}|{condition}|{unit['id']}"


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa for two binary raters; None if undefined (no pairs, or no variation)."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    p_a = sum(a for a, _ in pairs) / n
    p_b = sum(b for _, b in pairs) / n
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    if expected >= 1:
        return None
    return (observed - expected) / (1 - expected)


def claim_pairs(rows: list[dict]) -> list[dict]:
    """Flatten judged units into one row per claim (flag = NOT_SUPPORTED)."""
    out = []
    for row in rows:
        if row.get("error"):
            continue
        for claim, first, second in zip(row["claims"], row["first_verdicts"], row["second_verdicts"]):
            out.append({**{k: row[k] for k in ("run", "id", "language", "category", "answerable")},
                        "condition": row.get("condition", "off"),
                        "claim": claim, "first_flag": first != "SUPPORTED",
                        "second_flag": second != "SUPPORTED"})
    return out


def _agreement_row(label: str, pairs: list[dict]) -> str:
    both_ok = sum(not p["first_flag"] and not p["second_flag"] for p in pairs)
    both_flag = sum(p["first_flag"] and p["second_flag"] for p in pairs)
    first_only = sum(p["first_flag"] and not p["second_flag"] for p in pairs)
    second_only = sum(not p["first_flag"] and p["second_flag"] for p in pairs)
    agree = both_ok + both_flag
    kappa = cohen_kappa([(p["first_flag"], p["second_flag"]) for p in pairs])
    kappa_txt = "n/a" if kappa is None else f"{kappa:.2f}"
    return (f"| {label} | {len(pairs)} | {both_ok} | {both_flag} | {first_only} | {second_only} "
            f"| {fmt_interval(agree, len(pairs))} | {kappa_txt} |")


def build_report(rows: list[dict], meta: dict) -> str:
    all_pairs = claim_pairs(rows)
    pairs = [p for p in all_pairs if p["condition"] == "off"]
    on_pairs = [p for p in all_pairs if p["condition"] == "on"]
    errors = [r for r in rows if r.get("error")]
    out = [
        "# Second-family judge agreement\n",
        f"- **Date:** {meta['date']}  ·  **first judge:** `{meta['first_model']}` (production)  ·  "
        f"**second judge:** `{meta['second_model']}`  ·  **seed:** {meta['seed']}",
        f"- **Re-judged:** {len(rows) - len(errors)} answers: {len(pairs)} claims in plain-RAG "
        f"(guardrail OFF) answers, {len(on_pairs)} in answers delivered with the guardrail ON "
        f"(answers whose second judgement failed: {len(errors)})",
        "- Same claims, same top-k evidence, same judge prompt and code "
        "(`core.guardrail.judge_claims`); only the model differs. A claim is *flagged* when "
        "its verdict is NOT_SUPPORTED (including a missing verdict or a fake citation).\n",
        "## Agreement on plain-RAG (guardrail OFF) answers\n",
        "| Subset | Claims | both: supported | both: flagged | flagged by first only "
        "| flagged by second only | agreement (95% CI) | Cohen's κ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    out.append(_agreement_row("**all**", pairs))
    for run in meta["runs"]:
        sub = [p for p in pairs if p["run"] == run]
        if not sub:
            continue
        out.append(_agreement_row(f"`{run}`", sub))
        for answerable in (True, False):
            part = [p for p in sub if p["answerable"] == answerable]
            if part:
                out.append(_agreement_row(f"`{run}`, {'answerable' if answerable else 'unanswerable'}", part))
    for lang in LANGS:
        sub = [p for p in pairs if p["language"] == lang]
        if sub:
            out.append(_agreement_row(f"language: {lang}", sub))
    out.append("")

    if on_pairs:
        out.append("## Independent audit of answers delivered with the guardrail ON\n")
        out.append("The pipeline delivers only claims its own judge supported, so its "
                   "\"0 unsupported\" is the judge grading itself. Here the second judge re-checks "
                   "those delivered claims against the same evidence.\n")
        out.append("| Subset | Answers | Claims | flagged by second judge | answers with any flag |")
        out.append("|---|---|---|---|---|")
        subsets = [("**all**", on_pairs)] + [
            (f"`{run}`", [p for p in on_pairs if p["run"] == run]) for run in meta["runs"]]
        for label, sub in subsets:
            if not sub:
                continue
            answers = {(p["run"], p["id"]) for p in sub}
            flagged_answers = {(p["run"], p["id"]) for p in sub if p["second_flag"]}
            out.append(f"| {label} | {len(answers)} | {len(sub)} "
                       f"| {sum(p['second_flag'] for p in sub)}/{len(sub)} "
                       f"({fmt_interval(sum(p['second_flag'] for p in sub), len(sub))}) "
                       f"| {len(flagged_answers)} |")
        out.append("")
        out.append("Delivered claims the second judge flagged:\n")
        for p in [p for p in on_pairs if p["second_flag"]]:
            out.append(f"- `{p['id']}` ({p['run']}, {'answerable' if p['answerable'] else p['category']}): "
                       f"*{p['claim'][:200]}*")
        if not any(p["second_flag"] for p in on_pairs):
            out.append("- none")
        out.append("")

    out.append("## Claims on answerable questions that the first judge flagged\n")
    out.append("The cases where a judge error costs a correct answer. The second judge's verdict "
               "on each:\n")
    flagged = [p for p in pairs if p["answerable"] and p["first_flag"]]
    for p in flagged:
        verdict = "flagged too" if p["second_flag"] else "SUPPORTED"
        out.append(f"- `{p['id']}` ({p['run']}): second judge **{verdict}** — *{p['claim'][:200]}*")
    if not flagged:
        out.append("- none")
    out.append("")
    if errors:
        out.append("## Answers the second judge could not rule on\n")
        for r in errors:
            out.append(f"- `{r['id']}` ({r['run']}): {r['error']}")
        out.append("")
    out.append("Regenerate: `python eval/run_second_judge.py --report-only`.\n")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Second-family judge agreement.")
    parser.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--conditions", default="off,on",
                        help="which answers to re-judge: off (audited plain RAG), on (delivered)")
    parser.add_argument("--max-tokens", type=int, default=180000,
                        help="stop after this many tokens in THIS run (quota guard)")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between calls")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "results.jsonl"
    done: dict[str, dict] = {}
    if results_path.exists():
        for line in io.open(results_path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):  # failed answers are retried on the next run
                    done[unit_key(row)] = row

    from app.config import Settings

    first_model = Settings().llm_model
    meta = {"date": date.today().isoformat(), "first_model": first_model,
            "second_model": args.model, "seed": args.seed, "runs": runs}
    exit_code = 0

    if not args.report_only:
        from app.llm_client import CallCounter, LLMClient, LLMError
        from app.schemas import ChunkMetadata, RetrievedChunk
        from core.guardrail import judge_claims
        from core.ingest import get_collection

        settings = Settings(llm_model=args.model)
        stored = get_collection(settings).get(include=["documents", "metadatas"])
        by_id = dict(zip(stored["ids"], zip(stored["documents"], stored["metadatas"])))

        def chunk(cid: str) -> RetrievedChunk:
            text, m = by_id[cid]
            return RetrievedChunk(chunk_id=cid, text=text, score=1.0, metadata=ChunkMetadata(
                **{k: m.get(k, "") for k in ChunkMetadata.model_fields}))

        judge_llm = RoomyJudge(LLMClient(settings))
        conditions = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
        todo = [u for u in load_units(runs, args.seed, conditions) if unit_key(u) not in done]
        print(f"{len(done)} answers already judged, {len(todo)} to go, model {args.model}, "
              f"token budget {args.max_tokens}")
        used = 0
        with io.open(results_path, "a", encoding="utf-8") as fh:
            for n, unit in enumerate(todo, start=1):
                if used >= args.max_tokens:
                    print(f"Stopping: token budget reached ({used}).")
                    break
                counter = CallCounter()
                try:
                    checks = judge_claims(judge_llm, unit["claims"],
                                          [chunk(c) for c in unit["evidence_ids"]], counter=counter)
                except LLMError as exc:
                    if exc.kind in ("quota", "auth", "rate_limit", "timeout", "upstream"):
                        print(f"  LLM error ({exc.kind}) on {unit['id']}; stopping. Re-run to continue.")
                        exit_code = 2
                        break
                    row = {**unit, "error": exc.kind}  # bad output: recorded, retried next run
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    continue
                used += counter.prompt_tokens + counter.completion_tokens
                row = {**unit, "second_verdicts": [c.verdict.value for c in checks],
                       "tokens": counter.prompt_tokens + counter.completion_tokens}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                done[unit_key(row)] = row
                if n % 20 == 0:
                    print(f"  {len(done)} answers judged, {used} tokens this run")
                time.sleep(args.delay)
        remaining = len([u for u in load_units(runs, args.seed, conditions) if unit_key(u) not in done])
        if remaining == 0 and exit_code == 0:
            print("FINISHED: every answer judged.")
        elif exit_code == 0:
            exit_code = 3  # stopped on budget or bad outputs; more to do

    failed: dict[str, dict] = {}
    if results_path.exists():  # keep the latest error per still-unjudged unit
        for line in io.open(results_path, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                if row.get("error") and unit_key(row) not in done:
                    failed[unit_key(row)] = row
    rows = list(done.values()) + list(failed.values())
    (args.out_dir / "report.md").write_text(build_report(rows, meta), encoding="utf-8")
    print(f"Wrote {args.out_dir / 'report.md'} ({len(rows)} answers)")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
