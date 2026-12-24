import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import edgar

META = {"filings": {"recent": {
    "form": ["8-K", "10-K", "10-K"],
    "accessionNumber": ["0000000000-25-000009", "0000950170-25-100235", "0000950170-24-087843"],
    "filingDate": ["2025-08-01", "2025-07-30", "2024-07-30"],
    "primaryDocument": ["news.htm", "msft-20250630.htm", "msft-20240630.htm"],
}}}
FILING = ("<html><ix:header>HIDDEN XBRL</ix:header><p>FORM 10-K</p><p>ITEM 1A. RISK FACTORS</p><p>"
          + "Azure and other cloud services revenue grew. " * 1500
          + "</p><p>ITEM 7. MANAGEMENT\u2019S DISCUSSION</p></html>")


def fake_sec(document_html):
    seen = []

    def get(url):
        seen.append(url)
        return json.dumps(META) if "submissions" in url else document_html
    return get, seen


def test_opens_the_document_sec_names_as_primary():
    get, seen = fake_sec(FILING)
    f = edgar.fetch_10k("789019", get)
    assert (f["date"], f["document"], f["accession"]) == ("2025-07-30", "msft-20250630.htm", "0000950170-25-100235")
    assert seen[1] == "https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm"
    assert "Azure" in f["text"]


def test_never_opens_the_viewer_or_an_exhibit():
    """The old fetcher opened /ix?doc=..., got a viewer shell, then fell through to an exhibit."""
    get, seen = fake_sec(FILING)
    edgar.fetch_10k("789019", get)
    assert len(seen) == 2 and not any("ix?doc=" in u or "ex10" in u for u in seen)


def test_long_exhibit_is_rejected():
    get, _ = fake_sec("<p>" + "deferred compensation plan terms " * 2500 + "</p>")
    with pytest.raises(ValueError, match="does not look like a 10-K"):
        edgar.fetch_10k("789019", get)


def test_viewer_shell_is_rejected():
    get, _ = fake_sec("<div>Inline XBRL Viewer Loading</div>")
    with pytest.raises(ValueError, match="too short"):
        edgar.fetch_10k("789019", get)


def test_hidden_xbrl_header_is_dropped():
    assert "HIDDEN XBRL" not in edgar.html_to_text(FILING)


def test_missing_10k_raises():
    with pytest.raises(ValueError, match="no 10-K"):
        edgar.latest_10k({"filings": {"recent": {"form": ["8-K"]}}})


@pytest.mark.parametrize("heads", [("FORM 10\u2011K", "Item 1A \u2014 Risk Factors", "Items 7 and 7A. Management\u2019s Discussion"),
                                   ("Form 10-K", "ITEM 1A: RISK FACTORS", "Item 7. Management's Discussion")])
def test_heading_styles_of_real_filings_are_accepted(heads):
    edgar.check_is_10k(" ".join(heads) + " text" * 12_000, "x.htm")
