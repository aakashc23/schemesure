"""Tests for eval/run_second_judge.py (no LLM calls)."""

import json

import pytest

from eval.run_second_judge import (
    RoomyJudge, build_report, claim_pairs, cohen_kappa, load_units, main, unit_key,
)


def test_cohen_kappa_known_values():
    assert cohen_kappa([]) is None
    # Perfect agreement with variation -> 1.
    assert cohen_kappa([(True, True), (False, False)]) == pytest.approx(1.0)
    # Always opposite -> -1.
    assert cohen_kappa([(True, False), (False, True)]) == pytest.approx(-1.0)
    # Both raters constant and equal: chance agreement is 1, kappa undefined.
    assert cohen_kappa([(False, False)] * 5) is None
    # Textbook example: 20 yes-yes, 5 yes-no, 10 no-yes, 15 no-no -> kappa 0.4.
    pairs = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15
    assert cohen_kappa(pairs) == pytest.approx(0.4)


def test_roomy_judge_raises_budget_and_passes_everything_else():
    seen = {}

    class Inner:
        def complete_json(self, prompt_name, system, user, max_tokens=None, counter=None):
            seen.update(prompt_name=prompt_name, system=system, user=user,
                        max_tokens=max_tokens, counter=counter)
            return {"verdicts": []}, None

    judge = RoomyJudge(Inner(), max_tokens=4000)
    judge.complete_json("judge_claims", "SYS", "USER", max_tokens=900, counter="c")
    assert seen == {"prompt_name": "judge_claims", "system": "SYS", "user": "USER",
                    "max_tokens": 4000, "counter": "c"}
    judge.complete_json("judge_claims", "SYS", "USER", max_tokens=9000)
    assert seen["max_tokens"] == 9000  # never lowers a larger budget


def _row(qid, first, second, answerable=True, lang="en", run="r1", error=None):
    row = {"run": run, "id": qid, "language": lang, "category": "x", "answerable": answerable,
           "claims": [f"claim {i}" for i in range(len(first))], "first_verdicts": first}
    if error:
        row["error"] = error
    else:
        row["second_verdicts"] = second
    return row


def test_claim_pairs_and_report():
    rows = [
        _row("q1", ["SUPPORTED", "NOT_SUPPORTED"], ["SUPPORTED", "SUPPORTED"]),
        _row("q2", ["NOT_SUPPORTED"], ["NOT_SUPPORTED"], answerable=False, lang="hi"),
        _row("q3", ["SUPPORTED"], None, error="bad_output"),
    ]
    pairs = claim_pairs(rows)
    assert len(pairs) == 3  # the failed answer is left out
    assert [(p["first_flag"], p["second_flag"]) for p in pairs] == [
        (False, False), (True, False), (True, True)]
    report = build_report(rows, {"date": "d", "first_model": "a", "second_model": "b",
                                 "seed": 0, "runs": ["r1"]})
    assert "| **all** | 3 | 1 | 1 | 1 | 0 |" in report
    assert "`q1` (r1): second judge **SUPPORTED** — *claim 1*" in report
    assert "`q3` (r1): bad_output" in report


def test_load_units_uses_production_evidence_and_skips_unaudited(tmp_path, monkeypatch):
    import eval.run_second_judge as mod

    run_dir = tmp_path / "eval" / "runs" / "runA"
    run_dir.mkdir(parents=True)
    ranked = [{"chunk_id": f"c{i}"} for i in range(10)]
    data = {"meta": {"top_k": 5}, "records": {"off": [
        {"id": "a", "language": "en", "answerable": True, "retrieval_ranked": ranked,
         "delivered_claim_details": [{"claim": "x", "verdict": "SUPPORTED"}]},
        {"id": "b", "language": "en", "answerable": True, "retrieval_ranked": ranked,
         "delivered_claim_details": []},
        {"id": "c", "language": "en", "answerable": True, "retrieval_ranked": ranked,
         "infra_failure": True, "delivered_claim_details": [{"claim": "y", "verdict": "SUPPORTED"}]},
    ], "on": []}}
    (run_dir / "raw_results.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    units = load_units(["runA"], seed=0)
    assert [u["id"] for u in units] == ["a"]
    assert units[0]["evidence_ids"] == ["c0", "c1", "c2", "c3", "c4"]
    assert unit_key(units[0]) == "runA|a"


def test_report_only_writes_report(tmp_path):
    rows = [_row("q1", ["SUPPORTED"], ["SUPPORTED"])]
    (tmp_path / "results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert main(["--report-only", "--out-dir", str(tmp_path), "--runs", "r1"]) == 0
    assert "| **all** | 1 | 1 | 0 | 0 | 0 |" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_on_units_have_their_own_keys_and_report_section(tmp_path, monkeypatch):
    import eval.run_second_judge as mod

    run_dir = tmp_path / "eval" / "runs" / "runA"
    run_dir.mkdir(parents=True)
    ranked = [{"chunk_id": f"c{i}"} for i in range(5)]
    rec = {"id": "a", "language": "en", "answerable": True, "retrieval_ranked": ranked,
           "delivered_claim_details": [{"claim": "x", "verdict": "SUPPORTED"}]}
    data = {"meta": {"top_k": 5}, "records": {"off": [rec], "on": [rec]}}
    (run_dir / "raw_results.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    units = load_units(["runA"], seed=0, conditions=("off", "on"))
    # OFF keeps the old key so earlier checkpoints still resume; ON gets its own.
    assert [unit_key(u) for u in units] == ["runA|a", "runA|on|a"]

    off_row = {**units[0], "second_verdicts": ["SUPPORTED"]}
    on_row = {**units[1], "second_verdicts": ["NOT_SUPPORTED"]}
    report = build_report([off_row, on_row], {"date": "d", "first_model": "a", "second_model": "b",
                                              "seed": 0, "runs": ["runA"]})
    assert "| **all** | 1 | 1 | 0 | 0 | 0 |" in report  # agreement table: OFF only
    assert "Independent audit of answers delivered with the guardrail ON" in report
    assert "| **all** | 1 | 1 | 1/1" in report
    assert "`a` (runA, answerable): *x*" in report
