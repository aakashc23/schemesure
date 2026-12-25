"""Tests for eval/e2e_breakdown.py: pairing, exclusions and the McNemar inputs."""

from eval.e2e_breakdown import build_report, paired_refusals, question_type


def _rec(qid, refused, answerable=True, category="benefit_amount", lang="en",
         undetermined=False, unsupported=0, claims=1):
    return {
        "id": qid, "refused": refused, "answerable": answerable, "category": category,
        "language": lang, "refusal_undetermined": undetermined, "question": f"q {qid}",
        "answer": f"a {qid}", "delivered_unsupported": unsupported,
        "delivered_claims": claims, "guardrail_decision": "PASS",
    }


def test_question_type_uses_category_only_for_unanswerable():
    assert question_type(_rec("a", False)) == "answerable"
    assert question_type(_rec("f", True, answerable=False, category="fake_scheme")) == "fake_scheme"


def test_paired_refusals_counts_discordant_pairs():
    off = {"1": _rec("1", False), "2": _rec("2", True), "3": _rec("3", False)}
    on = {"1": _rec("1", True), "2": _rec("2", True), "3": _rec("3", True)}
    s = paired_refusals(off, on, ["1", "2", "3"])
    assert (s["n"], s["off"], s["on"]) == (3, 1, 3)
    assert (s["on_only"], s["off_only"]) == (2, 0)
    assert s["p"] == 0.5  # two discordant pairs, both one way: 2 * (1/4)


def test_undetermined_in_either_condition_is_excluded():
    off = {"1": _rec("1", False, undetermined=True), "2": _rec("2", False)}
    on = {"1": _rec("1", True), "2": _rec("2", False)}
    s = paired_refusals(off, on, ["1", "2"])
    assert s["n"] == 1 and s["on_only"] == 0


def test_report_lists_guardrail_only_overblock_and_unrefused_unanswerable():
    raw = {"records": {
        "off": [_rec("a1", False), _rec("u1", False, answerable=False, category="fake_scheme")],
        "on": [_rec("a1", True), _rec("u1", False, answerable=False, category="fake_scheme")],
    }}
    report = build_report(raw)
    section_3a = report.split("### 3a.")[1].split("### 3b.")[0]
    section_3b = report.split("### 3b.")[1].split("### 3c.")[0]
    assert "`a1`" in section_3a
    assert "`u1`" in section_3b
