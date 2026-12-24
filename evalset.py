"""Fifty scored questions. The number answers come from the SEC, not from me.

35 numbers       7 figures x 5 companies, checked against each company's own SEC data
10 text facts    reporting segments and auditor, checked by required phrases
 5 unanswerable  the right answer is "NOT FOUND"

Three things go wrong easily with SEC data, so they are handled here:
- The API's `fy` field is the year of the filing, not of the figure. A 10-K repeats
  two earlier years under the same `fy`. Figures are picked by filing number and end date.
- Older figures get restated (for example after a share split). Only the figure printed
  in the filing being searched counts.
- Companies tag the same thing differently, so each figure has a list of tags to try.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Dict, List, Optional

NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "JPM": "JPMorgan Chase", "XOM": "ExxonMobil"}

# wording, tags to try in order, measured over the year or on one day
METRICS = {
    "revenue": ("total revenue",
                ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"], "year"),
    "net_income": ("net income attributable to the company", ["NetIncomeLoss"], "year"),
    "eps": ("diluted earnings per share", ["EarningsPerShareDiluted"], "year"),
    "income_tax": ("income tax expense", ["IncomeTaxExpenseBenefit"], "year"),
    "op_cash_flow": ("net cash from operating activities (negative if cash was used)",
                     ["NetCashProvidedByUsedInOperatingActivities"], "year"),
    "assets": ("total assets", ["Assets"], "day"),
    "equity": ("total shareholders' equity attributable to the company", ["StockholdersEquity"], "day"),
}
# JPMorgan and ExxonMobil also tag part of their sales as customer-contract revenue; their total is `Revenues`.
TAG_OVERRIDES = {("JPM", "revenue"): ["Revenues"], ("XOM", "revenue"): ["Revenues"], ("NVDA", "revenue"): ["Revenues"]}

SEGMENTS = {
    "AAPL": ["Americas", "Europe", "Greater China", "Japan", "Rest of Asia Pacific"],
    "MSFT": ["Productivity and Business Processes", "Intelligent Cloud", "More Personal Computing"],
    "NVDA": ["Compute & Networking", "Graphics"],
    "JPM": ["Consumer & Community Banking", "Commercial & Investment Bank", "Asset & Wealth Management"],
    "XOM": ["Upstream", "Energy Products", "Chemical Products", "Specialty Products"],
}
AUDITORS = {"AAPL": "Ernst & Young", "MSFT": "Deloitte", "NVDA": "PricewaterhouseCoopers",
            "JPM": "PricewaterhouseCoopers", "XOM": "PricewaterhouseCoopers"}

# question, words that would mean the filing does discuss it after all
UNANSWERABLE = [
    ("AAPL", "How many iPhones did Apple sell this year, in units?", r"million iphones|iphone unit sales|iphone units"),
    ("MSFT", "What was Microsoft's Net Promoter Score this year?", r"net promoter"),
    ("NVDA", "How many people does Nvidia employ in Antarctica?", r"antarctica"),
    ("JPM", "What was JPMorgan Chase's Net Promoter Score this year?", r"net promoter score (was|of)"),
    ("XOM", "What average pump price per litre does ExxonMobil forecast for next year?", r"pump price|price per lit(re|er)"),
]

FINAL_LINE = ("\n\nEnd your answer with one line in exactly this form:\n"
              "FINAL: <the answer. For money, include the sign and the scale, e.g. $12.3 billion>\n"
              "If the context does not contain the answer, write FINAL: NOT FOUND")

TOLERANCE = 0.005  # 0.5%, so "$416.2 billion" matches 416,161 million


def reported_figure(companyfacts: Dict, accession: str, tags: List[str], kind: str) -> Optional[Dict]:
    """The latest-period figure printed in this exact filing."""
    for tag in tags:
        best = None
        for unit, facts in companyfacts["facts"].get("us-gaap", {}).get(tag, {}).get("units", {}).items():
            for f in facts:
                if f.get("accn") != accession:
                    continue
                if kind == "year":
                    if "start" not in f:
                        continue
                    days = (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days
                    if not 350 <= days <= 380:  # skip quarters
                        continue
                if best is None or f["end"] > best["end"]:
                    best = {"value": f["val"], "end": f["end"], "unit": unit, "tag": tag}
        if best:
            return best
    return None


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'").replace("\u00a0", " ").replace("&amp;", "&")
                  .replace(" and ", " & ")).lower()


def printed_forms(value: float, unit: str) -> List[str]:
    """How the figure can appear in the filing's tables."""
    if unit == "USD/shares":
        return [f"{abs(value):.2f}"]
    return [f"{round(abs(value) / 1e6):,}"]


def build(filings: Dict[str, Dict], companyfacts: Dict[str, Dict]) -> List[Dict]:
    """filings: ticker -> {text, accession}. A question is dropped, loudly, if its answer isn't in the filing."""
    questions, dropped = [], []
    for ticker, name in NAMES.items():
        text = _squash(filings[ticker]["text"])
        for metric, (words, tags, kind) in METRICS.items():
            fig = reported_figure(companyfacts[ticker], filings[ticker]["accession"], TAG_OVERRIDES.get((ticker, metric), tags), kind)
            if fig is None or not any(p in text for p in printed_forms(fig["value"], fig["unit"])):
                dropped.append(f"{ticker} {metric}: {'no SEC figure' if fig is None else 'figure not in the text'}")
                continue
            if (ticker, metric) == ("JPM", "revenue"):
                words = "total net revenue as reported (not the managed-basis figure)"
            when = f"for the fiscal year ended {fig['end']}" if kind == "year" else f"on {fig['end']}"
            questions.append({"type": "number", "ticker": ticker, "metric": metric, "expected": fig["value"], "unit": fig["unit"],
                              "evidence": printed_forms(fig["value"], fig["unit"]),
                              "q": f"What was {name}'s {words} {when}?"})
        for metric, phrases, q in (
            ("segments", SEGMENTS[ticker], f"Which reportable segments does {name} report? List all of them."),
            ("auditor", [AUDITORS[ticker]], f"Which accounting firm audited {name}'s financial statements?"),
        ):
            missing = [p for p in phrases if _squash(p) not in text]
            if missing:
                dropped.append(f"{ticker} {metric}: not in the text: {missing}")
                continue
            questions.append({"type": "text", "ticker": ticker, "metric": metric, "expected": phrases, "evidence": phrases, "q": q})
    for ticker, q, pattern in UNANSWERABLE:
        if re.search(pattern, _squash(filings[ticker]["text"])):
            dropped.append(f"{ticker} unanswerable: the filing does mention it")
            continue
        questions.append({"type": "unanswerable", "ticker": ticker, "metric": "none", "expected": None, "evidence": [], "q": q})
    print(f"{len(questions)} questions ready, {len(dropped)} dropped")
    for d in dropped:
        print("  dropped:", d)
    return questions


def final_line(answer: str) -> Optional[str]:
    lines = [l for l in answer.replace("*", "").splitlines() if re.match(r"\s*FINAL\s*:", l, re.I)]
    return lines[-1].split(":", 1)[1].strip() if lines else None


SCALES = {"trillion": 1e12, "tn": 1e12, "billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "mn": 1e6, "m": 1e6, "thousand": 1e3}


def parse_number(s: str) -> Optional[float]:
    m = re.search(r"(?P<neg>[-\u2212\u2013(]?)\s*(?:US)?\$?\s*(?P<neg2>[-\u2212(]?)\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*\)?\s*"
                  r"(?P<scale>trillion|billion|million|thousand|tn|bn|mn|b|m)?\b", s, re.I)
    if not m:
        return None
    value = float(m["num"].replace(",", "")) * SCALES.get((m["scale"] or "").lower(), 1)
    return -value if m["neg"] or m["neg2"] or re.search(r"\b(negative|minus)\b", s[:m.start("num")], re.I) else value


def score(question: Dict, answer: str) -> str:
    """'correct', 'wrong', 'not_found' (said it couldn't find it) or 'no_final_line'."""
    final = final_line(answer)
    if final is None:
        # The grounded prompt also asks for this exact sentence, so accept it without a FINAL line.
        if not re.search(r"not found in (the )?provided filings", answer, re.I):
            return "no_final_line"
        final = "NOT FOUND"
    if re.search(r"not found", final, re.I):
        return "correct" if question["type"] == "unanswerable" else "not_found"
    if question["type"] == "unanswerable":
        return "wrong"
    if question["type"] == "text":
        return "correct" if all(_squash(p) in _squash(final) for p in question["expected"]) else "wrong"
    got, want = parse_number(final), question["expected"]
    if got is None:
        return "wrong"
    allowed = 0.005 if question["unit"] == "USD/shares" else abs(want) * TOLERANCE
    return "correct" if abs(got - want) <= allowed + 1e-9 else "wrong"


def answer_was_retrieved(question: Dict, passages: List[str]) -> Optional[bool]:
    """Did the retrieved text from the right company contain the answer? Separates search misses from reading mistakes."""
    if not question["evidence"]:
        return None
    text = _squash(" ".join(passages))
    return all(_squash(p) in text for p in question["evidence"])
