"""Split the plain text of a 10-K into its named sections."""
import re
from typing import List, Tuple

# (item number, label, first words of the title), in the order the form requires.
ITEMS = [
    ("1", "Business", "business"),
    ("1a", "Risk Factors", "risk factors"),
    ("1b", "Staff Comments", "unresolved"),
    ("1c", "Cybersecurity", "cybersecurity"),
    ("2", "Properties", "properties"),
    ("3", "Legal", "legal proceedings"),
    ("4", "Mine Safety", "mine safety"),
    ("5", "Market for Stock", "market for"),
    ("6", "Reserved", "reserved"),
    ("7", "MDA", "management"),
    ("7a", "Quantitative", "quantitative"),
    ("8", "Financials", "financial statements"),
    ("9", "Accountant Changes", "changes in"),
    ("9a", "Controls", "controls and"),
    ("9b", "Other Information", "other information"),
    ("9c", "Foreign Inspections", "disclosure"),
    ("10", "Directors", "directors"),
    ("11", "Executive Pay", "executive compensation"),
    ("12", "Share Ownership", "security ownership"),
    ("13", "Related Transactions", "certain relationships"),
    ("14", "Accountant Fees", "principal account"),
    ("15", "Exhibits", "exhibit"),
    ("16", "Form Summary", "form 10-k summary"),
]
REQUIRED = {"Business", "Risk Factors", "MDA", "Financials"}

# "see Item 7", "in Part II, Item 8", '"Item 1A. Risk Factors"': a mention, not a heading.
MENTION = re.compile(r"(\b(see|refer to|in|under|of|this|and|to|with|on|by|from|the)|\bpart\s+[iv\d]+\s*,|[\"“‘'(])\s*$", re.I)
# "Risk Factors 12 Item", "Properties. 32 Item": title, page number, next title.
CONTENTS_ENTRY = re.compile(r"[a-z.\])]\s+\d{1,3}(?:-\d{1,3})?\s+(?=[A-Z])")

DISCUSSION = re.compile(r"management.s discussion and analysis", re.I)
AUDIT_REPORT = re.compile(r"report of independent registered public accounting firm.{0,40}?to the (?:board|share|stock)", re.I)
AFTER_ACCOUNTS = [("Exhibits", re.compile(r"index to exhibits|exhibit index", re.I)),
                  ("Glossary", re.compile(r"glossary of terms", re.I))]


def _spaced(words: str) -> str:
    """Allow spaces inside words: Microsoft's filing reads 'B USINESS' and 'RIS K FACTORS'."""
    return r"\s*".join(re.escape(c) for c in words if c != " ")


def _is_contents(text: str, pos: int) -> bool:
    return len(CONTENTS_ENTRY.findall(text[pos:pos + 400])) >= 4


def _first_heading(pattern, text: str, start: int, end: int, skip_contents: bool = True):
    for m in pattern.finditer(text, start, end):
        pos = m.start()
        if MENTION.search(text[max(0, pos - 25):pos]) or (skip_contents and _is_contents(text, pos)):
            continue
        return pos
    return None


def _item_pattern(number: str, title: str):
    num = r"\s*".join(number)
    extra = r"(?:\s*(?:and|&)\s*7\s*a)?" if number == "7" else ""
    return re.compile(rf"\bitems?\s*{num}{extra}\s*[.:\-\u2010-\u2015]?\s*\[?\s*{_spaced(title)}", re.I)


def find_sections(text: str) -> List[Tuple[str, str]]:
    """(label, text) pairs that cover the whole filing in order."""
    marks, after = [(0, "Cover")], 0
    for number, label, title in ITEMS:
        # The contents page comes before Item 1, so only the first heading has to avoid it.
        pos = _first_heading(_item_pattern(number, title), text, after, len(text), skip_contents=not after)
        if pos is not None:
            marks.append((pos, label))
            after = pos + 1

    # Some filings only point to the discussion and the accounts from Items 7 and 8,
    # and print them after Item 15 (Nvidia's accounts; both for JPMorgan and ExxonMobil).
    tail = next((p for p, label in marks if label == "Exhibits"), None)
    if tail is not None:
        audit = _first_heading(AUDIT_REPORT, text, tail, len(text))
        if audit is not None:
            marks.append((audit, "Financials"))
            for label, pattern in AFTER_ACCOUNTS:
                pos = _first_heading(pattern, text, audit, len(text))
                if pos is not None:
                    marks.append((pos, label))
        discussion = _first_heading(DISCUSSION, text, tail, audit or len(text))
        if discussion is not None:
            marks.append((discussion, "MDA"))
        marks.sort()

    if not REQUIRED <= {label for _, label in marks}:
        return [("Full Document", text)]
    ends = [p for p, _ in marks[1:]] + [len(text)]
    return [(label, text[p:e].strip()) for (p, label), e in zip(marks, ends) if text[p:e].strip()]
