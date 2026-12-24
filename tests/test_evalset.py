import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import evalset

NEW, OLD = "0000019617-26-000001", "0000019617-25-000001"


def fact(val, end, accn=NEW, start=None, fy=2025):
    f = {"val": val, "end": end, "accn": accn, "fy": fy, "form": "10-K"}
    return {**f, "start": start} if start else f


def facts(tag, rows, unit="USD"):
    return {"facts": {"us-gaap": {tag: {"units": {unit: rows}}}}}


def test_picks_this_years_figure_although_older_years_share_the_same_fy():
    data = facts("NetIncomeLoss", [fact(57_048e6, "2025-12-31", start="2025-01-01"),
                                   fact(58_471e6, "2024-12-31", start="2024-01-01")])
    assert evalset.reported_figure(data, NEW, ["NetIncomeLoss"], "year")["value"] == 57_048e6


def test_uses_the_figure_in_this_filing_not_a_restated_one():
    data = facts("EarningsPerShareDiluted", [fact(11.93, "2024-01-28", OLD, "2023-01-30"), fact(1.19, "2024-01-28", NEW, "2023-01-30")], "USD/shares")
    assert evalset.reported_figure(data, OLD, ["EarningsPerShareDiluted"], "year")["value"] == 11.93


def test_skips_quarters_and_falls_through_to_the_next_tag():
    data = facts("Revenues", [fact(10e9, "2025-12-31", start="2025-10-01"), fact(40e9, "2025-12-31", start="2025-01-01")])
    assert evalset.reported_figure(data, NEW, ["Other", "Revenues"], "year")["value"] == 40e9
    assert evalset.reported_figure(data, "unknown", ["Revenues"], "year") is None


@pytest.mark.parametrize("text,value", [
    ("$416.2 billion", 416.2e9), ("$416,161 million", 416_161e6), ("416161000000", 416_161e6), ("$4.42 trillion", 4.42e12),
    ("-$147.8 billion", -147.8e9), ("$(147,782) million", -147_782e6), ("($147.8 billion)", -147.8e9), ("negative $147.8 billion", -147.8e9),
    ("$7.46", 7.46), ("$7.46 per diluted share", 7.46), ("$26.4bn", 26.4e9), ("no figure", None),
])
def test_parse_number(text, value):
    got = evalset.parse_number(text)
    assert got == (None if value is None else pytest.approx(value))


NUM = {"type": "number", "expected": -147_782e6, "unit": "USD"}
EPS = {"type": "number", "expected": 7.46, "unit": "USD/shares"}
TXT = {"type": "text", "expected": ["Compute & Networking", "Graphics"]}
NONE = {"type": "unanswerable", "expected": None}


@pytest.mark.parametrize("q,answer,result", [
    (NUM, "Cash was used.\n**FINAL: -$147.8 billion**", "correct"),
    (NUM, "FINAL: $147.8 billion", "wrong"),              # lost the minus sign
    (NUM, "FINAL: -$147.8 million", "wrong"),             # wrong scale
    (NUM, "FINAL: -147,782", "wrong"),                    # no scale given
    (NUM, "FINAL: NOT FOUND", "not_found"),
    (NUM, "It was -$147.8 billion.", "no_final_line"),
    (EPS, "FINAL: $7.46", "correct"), (EPS, "FINAL: $7.49", "wrong"),
    (TXT, "FINAL: Compute and Networking; Graphics", "correct"), (TXT, "FINAL: Graphics", "wrong"),
    (NONE, "FINAL: NOT FOUND", "correct"), (NONE, "FINAL: $900 billion", "wrong"),
])
def test_score(q, answer, result):
    assert evalset.score(q, answer) == result


def filing_text(ticker):
    return " ".join(evalset.SEGMENTS[ticker]) + f" audited by {evalset.AUDITORS[ticker]} LLP total 1,234 and 5.67"


def test_full_set_has_50_questions_and_drops_what_the_filing_lacks():
    tags = {t for m in evalset.METRICS.values() for t in m[1]}
    data = {"facts": {"us-gaap": {t: {"units": {"USD/shares": [fact(5.67, "2025-12-31", start="2025-01-01")]} if "PerShare" in t
                                      else {"USD": [fact(1_234e6, "2025-12-31", start="2025-01-01")]}} for t in tags}}}
    filings = {t: {"text": filing_text(t), "accession": NEW} for t in evalset.NAMES}
    qs = evalset.build(filings, {t: data for t in evalset.NAMES})
    assert [sum(q["type"] == k for q in qs) for k in ("number", "text", "unanswerable")] == [35, 10, 5]
    filings["NVDA"]["text"] = "unrelated text about antarctica"
    assert len(evalset.build(filings, {t: data for t in evalset.NAMES})) == 50 - 7 - 2 - 1


def test_retrieval_is_judged_separately_from_the_answer():
    q = {"evidence": ["1,234"]}
    assert evalset.answer_was_retrieved(q, ["Total assets 1,234"]) is True
    assert evalset.answer_was_retrieved(q, ["Total assets 9"]) is False
    assert evalset.answer_was_retrieved({"evidence": []}, []) is None


def test_the_grounded_prompts_own_refusal_counts_without_a_final_line():
    refusal = "Step 1: [MSFT]\nStep 2: Not found in provided filings."
    assert evalset.score({"type": "unanswerable", "expected": None}, refusal) == "correct"
    assert evalset.score({"type": "number", "expected": 1.0, "unit": "USD"}, refusal) == "not_found"
