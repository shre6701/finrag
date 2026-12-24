import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
pd = pytest.importorskip("pandas")
import run_scored


def test_summary_splits_search_misses_from_reading_mistakes_and_skips_unfinished_pipelines():
    row = lambda p, t, r, f: {"Pipeline": p, "Type": t, "Result": r, "Answer_retrieved": f}
    df = pd.DataFrame([row("A", "number", "correct", True), row("A", "number", "wrong", True),
                       row("A", "text", "not_found", False), row("A", "unanswerable", "correct", None),
                       row("B", "number", "correct", True)])
    lines = run_scored.summarise(df, total=4).splitlines()
    assert lines[2] == "| A | **2 of 4** | 1 of 2 | 0 of 1 | 1 of 1 | 1 | 1 |"
    assert len(lines) == 3
