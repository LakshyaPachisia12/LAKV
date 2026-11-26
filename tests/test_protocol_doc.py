"""docs/PROTOCOL_V2.md stays in sync with the tests it describes."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.xfail_map import collect_xfails, render_table, uncovered  # noqa: E402

DOC = ROOT / "docs" / "PROTOCOL_V2.md"
PARITY_TESTS = ROOT / "tests" / "test_arm_parity.py"


def section_5_table(text: str) -> str:
    start = text.index("## 5. The 21 strict xfails")
    table_start = text.index("| Test | Runs |", start)
    table_end = text.index("\n\nCount of xfails that no decision covers", table_start)
    return text[table_start:table_end].strip()


def test_xfail_table_in_the_doc_equals_the_generated_table():
    rows = collect_xfails(PARITY_TESTS)
    assert section_5_table(DOC.read_text(encoding="utf-8")) == render_table(rows).strip()


def test_every_decision_and_the_flag_are_in_the_doc():
    text = DOC.read_text(encoding="utf-8")
    for number in range(1, 12):
        assert re.search(rf"\*\*D{number}\.", text) or f"D{number}" in text, number
    assert "`--protocol v2`" in text and "default is `--protocol v1`" in text


def test_no_xfail_is_left_without_a_decision():
    assert uncovered(collect_xfails(PARITY_TESTS)) == []
    assert "Count of xfails that no decision covers: none." in DOC.read_text(encoding="utf-8")


def test_every_step_row_names_its_gates():
    text = DOC.read_text(encoding="utf-8")
    section = text[text.index("## 3. Implementation order"):text.index("## 4. A1 under v2")]
    rows = [line for line in section.splitlines() if re.match(r"\| [1-9] \|", line)]
    assert len(rows) == 9
    for row in rows:
        assert row.count("|") == 6
