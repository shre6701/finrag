import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from sections import find_sections

FILL = "The company sells products and services to customers around the world. " * 8
CONTENTS = ("PART I Item 1. Business 3 Item 1A. Risk Factors 14 Item 2. Properties 31 Item 3. Legal Proceedings 31 "
            "PART II Item 7. Management\u2019s Discussion and Analysis 34 Item 7A. Quantitative Disclosures 49 "
            "Item 8. Financial Statements 50 Item 9A. Controls and Procedures 89 Item 15. Exhibits 93 ")


def filing(headings, contents=CONTENTS):
    return "FORM 10-K cover page. " + contents + " ".join(f"{h} BODY{i} {FILL}" for i, h in enumerate(headings))


def labels_of(text):
    """Which label each BODYn marker ended up under."""
    return {f"BODY{i}": label for label, part in find_sections(text) for i in range(20) if f"BODY{i} " in part}


def test_headings_with_stray_spaces_like_microsofts():
    got = labels_of(filing(["ITEM 1. B USINESS", "ITEM 1A. RIS K FACTORS", "ITEM 7. MANAGEMENT\u2019S DISCUSSION",
                            "ITEM 8. FINANCIAL STATE MENTS", "ITEM 9A. CONTROLS AND PROCEDURES"]))
    assert list(got.values()) == ["Business", "Risk Factors", "MDA", "Financials", "Controls"]


def test_contents_page_is_not_read_as_headings():
    sections = find_sections(filing(["Item 1. Business", "Item 1A. Risk Factors", "Item 7. Management's Discussion",
                                     "Item 8. Financial Statements"]))
    assert [label for label, _ in sections] == ["Cover", "Business", "Risk Factors", "MDA", "Financials"]
    assert CONTENTS.strip() in sections[0][1]


@pytest.mark.parametrize("mention", ["Refer to \u201cItem 7. Management\u2019s Discussion\u201d for more.",
                                     "See Item 7. Management\u2019s Discussion for more.",
                                     "as described in Part II, Item 7: Management\u2019s Discussion for more."])
def test_a_mention_is_not_a_heading(mention):
    got = labels_of(filing(["Item 1. Business", f"Item 1A. Risk Factors {mention}", "Item 7. Management\u2019s Discussion",
                            "Item 8. Financial Statements"]))
    assert got["BODY1"] == "Risk Factors"


def test_accounts_and_discussion_printed_after_item_15():
    """JPMorgan and ExxonMobil only point to these from Items 7 and 8."""
    got = labels_of(filing(["Item 1. Business", "Item 1A. Risk Factors", "Item 7. Management\u2019s Discussion",
                            "Item 8. Financial Statements", "Item 15. Exhibits",
                            "Management\u2019s discussion and analysis",
                            "Report of Independent Registered Public Accounting Firm To the Board of Directors",
                            "INDEX TO EXHIBITS"]))
    assert [got[f"BODY{i}"] for i in range(4, 8)] == ["Exhibits", "MDA", "Financials", "Exhibits"]


def test_no_text_is_lost():
    text = filing(["ITEM 1. B USINESS", "Item 1A. Risk Factors", "Item 7. Management's Discussion",
                   "Item 8. Financial Statements"])
    assert "".join(p for _, p in find_sections(text)).replace(" ", "") == text.replace(" ", "")


def test_falls_back_when_a_main_section_is_missing():
    text = filing(["Item 1. Business", "Item 7. Management's Discussion", "Item 8. Financial Statements"], contents="")
    assert find_sections(text) == [("Full Document", text)]
