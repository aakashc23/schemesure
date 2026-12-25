"""
Tests for the human-labelling kit, its scorer, the NLI report helpers and the
malformed-item classifier for the number test. No model, no network.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_annotation_set as kit  # noqa: E402
from eval import score_human_labels as score  # noqa: E402
from eval.run_nli_verifier import load_judged_claims, max_over_passages  # noqa: E402
from eval.run_numeric_judge import has_devanagari_digits, malformed_reason  # noqa: E402


def _judge_file(tmp_path: Path) -> Path:
    units = [
        {"run": "r", "id": "q1-en", "language": "en", "category": "c", "answerable": True,
         "evidence_ids": ["a#b#0"], "claims": ["x", "y", "z"],
         "first_verdicts": ["SUPPORTED", "SUPPORTED", "NOT_SUPPORTED"],
         "second_verdicts": ["SUPPORTED", "NOT_SUPPORTED", "NOT_SUPPORTED"]},
        {"run": "r", "condition": "on", "id": "q2-hi", "language": "hi", "category": "c",
         "answerable": False, "evidence_ids": ["a#b#1"], "claims": ["w"],
         "first_verdicts": ["SUPPORTED"], "second_verdicts": ["SUPPORTED"]},
    ]
    path = tmp_path / "judge.jsonl"
    path.write_text("\n".join(json.dumps(u) for u in units), encoding="utf-8")
    return path


class TestSampling:
    def _rows(self, n_dis=5, n_rej=50, n_sup=80):
        rows = []
        for stratum, count in (("disagree", n_dis), ("both_reject", n_rej), ("both_support", n_sup)):
            for i in range(count):
                rows.append({"source_key": f"{stratum}{i:03d}", "stratum": stratum,
                             "claim": "c", "evidence_ids": []})
        return rows

    def test_strata_from_the_judge_verdicts(self, tmp_path):
        rows = kit.load_claims(_judge_file(tmp_path))
        assert [r["stratum"] for r in rows] == ["both_support", "disagree", "both_reject", "both_support"]
        assert rows[3]["source_key"] == "r|on|q2-hi|0"

    def test_all_disagreements_then_an_even_split(self):
        sample = kit.sample_claims(self._rows(), n=45, seed=1)
        counts = {s: sum(r["stratum"] == s for r in sample) for s in ("disagree", "both_reject", "both_support")}
        assert counts == {"disagree": 5, "both_reject": 20, "both_support": 20}
        weights = {r["stratum"]: r["weight"] for r in sample}
        assert weights == {"disagree": 1.0, "both_reject": 2.5, "both_support": 4.0}
        assert sorted(r["item_id"] for r in sample) == [f"c{i:03d}" for i in range(1, 46)]

    def test_a_small_stratum_gives_its_share_to_the_other(self):
        sample = kit.sample_claims(self._rows(n_rej=3), n=45, seed=1)
        assert sum(r["stratum"] == "both_reject" for r in sample) == 3
        assert sum(r["stratum"] == "both_support" for r in sample) == 37

    def test_the_sample_is_reproducible(self):
        first = [r["source_key"] for r in kit.sample_claims(self._rows(), 40, seed=7)]
        second = [r["source_key"] for r in kit.sample_claims(self._rows(), 40, seed=7)]
        assert first == second

    def test_annotator_sheet_hides_model_verdicts(self):
        item = {"item_id": "c001", "language": "hi", "claim": "c", "evidence_ids": ["a#b#0"],
                "qwen_supported": True, "gptoss_supported": False, "stratum": "disagree"}
        row = kit.annotator_rows([item], lambda cid: "text")[0]
        assert row["passage_1"] == "[a#b#0] text"
        assert not {"qwen_supported", "gptoss_supported", "stratum"} & set(row)

    def test_review_rows_put_the_three_languages_side_by_side(self):
        qs = [{"pair_id": "p1", "category": "c", "answerable": True, "language": lang,
               "question": f"q-{lang}"} for lang in ("en", "hi", "hinglish")]
        assert kit.review_rows(qs) == [{"pair_id": "p1", "category": "c", "answerable": "yes",
                                        "english": "q-en", "hindi": "q-hi", "hinglish": "q-hinglish"}]


class TestScoring:
    def test_label_spellings(self):
        assert score.normalise_label(" not supported ") == "NOT_SUPPORTED"
        assert score.normalise_label("s") == "SUPPORTED"
        assert score.normalise_label("?") == "UNCLEAR"
        assert score.normalise_label("maybe") is None

    def test_combine_uses_agreement_then_adjudication(self):
        a = {"c1": "SUPPORTED", "c2": "SUPPORTED", "c3": "NOT_SUPPORTED", "c4": "UNCLEAR", "c5": None}
        b = {"c1": "SUPPORTED", "c2": "NOT_SUPPORTED", "c3": "SUPPORTED", "c4": "UNCLEAR", "c5": "SUPPORTED"}
        final, counts = score.combine(a, b, {"c2": "NOT_SUPPORTED"})
        assert final == {"c1": "SUPPORTED", "c2": "NOT_SUPPORTED"}
        assert counts == {"agreed": 2, "adjudicated": 1, "unresolved": 1, "unclear": 1, "missing": 1}

    def test_binary_metrics(self):
        pairs = [(True, True), (True, False), (False, True), (False, False), (False, False)]
        m = score.binary_metrics(pairs)
        assert m["accuracy"] == 0.6 and m["precision"] == 0.5 and m["recall"] == 0.5
        weighted = score.binary_metrics(pairs, [1, 1, 1, 1, 6])
        assert weighted["accuracy"] == 0.8

    def test_two_judge_rules(self):
        key = {"qwen_supported": False, "gptoss_supported": True, "source_key": "k"}
        flags = score.verifier_flags(key, {"k": 0.9})
        assert flags == {"qwen": True, "gpt-oss": False, "either judge": True,
                         "both judges": False, "nli": False}

    def test_end_to_end_report_from_filled_sheets(self, tmp_path):
        def sheet(path, labels):
            with io.open(path, "w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["item_id", "label"])
                w.writeheader()
                for item_id, label in labels.items():
                    w.writerow({"item_id": item_id, "label": label})
        sheet(tmp_path / "a.csv", {"c1": "SUPPORTED", "c2": "NOT_SUPPORTED"})
        sheet(tmp_path / "b.csv", {"c1": "SUPPORTED", "c2": "NOT_SUPPORTED"})
        keys = [{"item_id": "c1", "source_key": "k1", "qwen_supported": True, "gptoss_supported": True,
                 "weight": 1.0, "language": "en"},
                {"item_id": "c2", "source_key": "k2", "qwen_supported": True, "gptoss_supported": False,
                 "weight": 2.0, "language": "hi"}]
        lines = score.claims_report(score.read_labels(tmp_path / "a.csv"),
                                    score.read_labels(tmp_path / "b.csv"), {}, keys, {})
        text = "\n".join(lines)
        assert "raw agreement 100.0%" in text
        assert "| qwen | 2 | 50.0% |" in text
        assert "| gpt-oss | 2 | 100.0% |" in text


class TestNumericItemQuality:
    def test_devanagari_detection(self):
        assert has_devanagari_digits("₹६०००") and not has_devanagari_digits("₹6,000")

    def test_malformed_items(self):
        base = {"kind": "faithful_format", "original": "Rs. 2 lakhs", "value": "200000"}
        assert malformed_reason({**base, "claim": "Rs. २०००००s"}) == "suffix"
        assert malformed_reason({**base, "claim": "Rs. 2,00,000s"}) == "suffix"
        assert malformed_reason({**base, "claim": "Rs. २,००,०००"}) is None
        assert malformed_reason({"kind": "faithful_format", "original": "Class 10th",
                                 "value": "10", "claim": "Class १०th"}) == "suffix"
        assert malformed_reason({"kind": "faithful_format", "original": "Call 1800111979",
                                 "value": "1800111979", "claim": "Call 1,80,01,11,979"}) == "phone_number"
        assert malformed_reason({**base, "kind": "perturbed_in", "claim": "Rs. 5s"}) is None


class TestNLIHelpers:
    def test_claims_carry_both_verdicts(self, tmp_path):
        rows = load_judged_claims(_judge_file(tmp_path))
        assert len(rows) == 4
        assert rows[1]["qwen_supported"] and not rows[1]["gptoss_supported"]
        assert rows[3]["key"] == "r|on|q2-hi|0"

    def test_max_over_passages(self):
        class Fake:
            def entailment(self, pairs):
                return [0.1, 0.8, 0.3][: len(pairs)]
        assert max_over_passages(Fake(), "claim", ["p1", "p2", "p3"]) == (0.8, 1)


def test_latex_macros_for_the_paper():
    a = {"c1": "SUPPORTED", "c2": "NOT_SUPPORTED"}
    keys = [{"item_id": "c1", "source_key": "k1", "qwen_supported": True, "gptoss_supported": True,
             "weight": 1.0, "language": "en"},
            {"item_id": "c2", "source_key": "k2", "qwen_supported": False, "gptoss_supported": True,
             "weight": 2.0, "language": "hi"}]
    tex = score.latex_macros(a, dict(a), {}, keys, {})
    assert "\\renewcommand{\\HLdone}{1}" in tex
    assert "\\renewcommand{\\HLitems}{2}" in tex
    assert "qwen & 2 & 100.0 & 100.0 & 100.0 & 100.0 & 1.00 \\\\" in tex
