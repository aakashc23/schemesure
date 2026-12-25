"""Tests for eval/rescore_facts.py (Hindi / Hinglish key-fact re-scoring, no LLM)."""

import json

from eval.common import normalize
from eval.rescore_facts import VARIANTS_PATH, fact_found, load_variants, main, rescore


def test_variants_file_covers_every_word_fact_in_paper_set():
    """Every key fact that is not a plain number needs Hindi wordings."""
    variants = load_variants()
    rows = [json.loads(line) for line in open("eval/paper_set.jsonl", encoding="utf-8")]
    facts = {f for row in rows for f in (row.get("key_facts") or [])}
    plain_numbers = {f for f in facts if f.replace(",", "").isdigit()}
    missing = [f for f in facts - plain_numbers if normalize(f) not in variants]
    assert missing == []


def test_variants_file_has_no_stray_keys():
    rows = [json.loads(line) for line in open("eval/paper_set.jsonl", encoding="utf-8")]
    facts = {normalize(f) for row in rows for f in (row.get("key_facts") or [])}
    raw = json.loads(VARIANTS_PATH.read_text(encoding="utf-8"))
    assert [k for k in raw if not k.startswith("_") and normalize(k) not in facts] == []


def test_fact_found_accepts_hindi_and_keeps_digit_boundaries():
    variants = load_variants()
    assert fact_found("adult woman", "परिवार की वयस्क महिला के नाम पर", variants)
    assert fact_found("60 years", "60 वर्ष की आयु के बाद", variants)
    assert fact_found("10,000", "दस हजार रुपये तक", variants)
    assert fact_found("10 Lakhs", "₹10 लाख तक", variants)
    # A variant must not weaken the digit boundary: 110 lakh is not 10 lakh.
    assert not fact_found("10 Lakhs", "₹110 लाख तक", variants)
    assert not fact_found("adult woman", "परिवार के मुखिया के नाम पर", variants)


def test_rescore_counts_only_answered_answerable_questions():
    variants = load_variants()
    facts_by_id = {"q-hi": ["adult woman"], "q-en": ["6000"], "q-ref": ["6000"],
                   "q-un": []}
    records = [
        {"id": "q-hi", "language": "hi", "answerable": True, "refused": False,
         "answer": "वयस्क महिला", "key_facts_found": 0},
        {"id": "q-en", "language": "en", "answerable": True, "refused": False,
         "answer": "Rs 6,000 a year", "key_facts_found": 1},
        {"id": "q-ref", "language": "en", "answerable": True, "refused": True,
         "answer": "I do not have official information on this.", "key_facts_found": 0},
        {"id": "q-un", "language": "en", "answerable": False, "refused": False,
         "answer": "x", "key_facts_found": 0},
    ]
    out = rescore(records, facts_by_id, variants)
    assert out["hi"]["found_stored"] == 0 and out["hi"]["found_en"] == 0
    assert out["hi"]["found_any"] == 1 and out["hi"]["complete_any"] == 1
    assert out["en"]["answers"] == 1 and out["en"]["found_any"] == 1
    assert out["hinglish"]["answers"] == 0


def test_main_writes_report(tmp_path):
    raw = {"records": {"off": [{"id": "pa01-hi", "language": "hi", "answerable": True,
                                "refused": False, "answer": "साल में ₹६००० मिलते हैं",
                                "key_facts_found": 1}]}}
    (tmp_path / "raw_results.json").write_text(json.dumps(raw), encoding="utf-8")
    assert main(["--run-dir", str(tmp_path)]) == 0
    text = (tmp_path / "facts_rescored.md").read_text(encoding="utf-8")
    assert "| OFF | hi | 1 | 1/1 (100.0%)" in text
