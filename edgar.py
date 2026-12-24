"""Fetch the main 10-K document (not exhibits or data files) from SEC EDGAR."""
import json
import os
import re
import time
from typing import Callable, Dict

import requests
from bs4 import BeautifulSoup

# SEC asks every client to identify itself with a name and email.
USER_AGENT = os.environ.get("SEC_USER_AGENT", "finrag your-name your-email@example.com")
MIN_CHARS = 50_000


def sec_get(url: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
            r.raise_for_status()
            return r.text
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def html_to_text(html: str) -> str:
    """Visible text only. Drops scripts and the hidden inline-XBRL header."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "ix:header"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def latest_10k(submissions: Dict) -> Dict[str, str]:
    """Newest 10-K in EDGAR's submissions JSON, using the main document SEC names."""
    recent = submissions["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            return {
                "accession": recent["accessionNumber"][i],
                "date": recent["filingDate"][i],
                "document": recent["primaryDocument"][i],
            }
    raise ValueError("no 10-K in recent filings")


def check_is_10k(text: str, source: str) -> None:
    """Fail loudly instead of indexing the wrong file."""
    if len(text) < MIN_CHARS:
        raise ValueError(f"{source}: only {len(text):,} characters, too short for a 10-K")
    low = re.sub("[\u2010-\u2015]", "-", text.lower())  # filings use several kinds of dash
    missing = [n for n, p in {
        "Form 10-K cover": r"form\s*10-k",
        "Item 1A Risk Factors": r"items?\s*1a[\s.:\-]*risk\s+factors",
        "Item 7 MD&A": r"items?\s*7(\s*(and|&)\s*7a)?[\s.:\-]*management",
    }.items() if not re.search(p, low)]
    if missing:
        raise ValueError(f"{source}: does not look like a 10-K, missing {', '.join(missing)}")


def fetch_10k(cik: str, get: Callable[[str], str] = sec_get) -> Dict[str, str]:
    """A company's latest 10-K: text, filing date, document name and SEC filing number."""
    meta = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"))
    filing = latest_10k(meta)
    folder = filing["accession"].replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{folder}/{filing['document']}"
    text = html_to_text(get(url))
    check_is_10k(text, filing["document"])
    return {"text": text, **filing}


def company_facts(cik: str, get: Callable[[str], str] = sec_get) -> Dict:
    """Every figure the company has reported to the SEC in tagged form. Free, no key."""
    return json.loads(get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"))
