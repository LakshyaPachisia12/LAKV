"""CPU tests for harness/xfail_map.py."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.xfail_map import (  # noqa: E402
    FLIPS,
    PERMANENT,
    RETARGET,
    TEST_PLAN,
    collect_xfails,
    decision_number,
    outcome_totals,
    render_table,
    uncovered,
    xfail_reason,
)

PARITY_TESTS = ROOT / "tests" / "test_arm_parity.py"

SAMPLE = '''
import pytest

@pytest.mark.xfail(strict=True, reason="D3: something")
def test_a(chain):
    pass

@pytest.mark.xfail(strict=True, reason="no tag here")
def test_b():
    pass

def test_c():
    pass

@pytest.mark.xfail(strict=True, reason="D10: other")
def test_d():
    pass
'''


def test_xfail_reason_and_collect(tmp_path):
    path = tmp_path / "t.py"
    path.write_text(SAMPLE)
    rows = collect_xfails(path)
    assert [(r["test"], r["decision"], r["runs"]) for r in rows] == [
        ("test_a", "D3", 2), ("test_d", "D10", 1), ("test_b", None, 1)]
    import ast
    body = ast.parse(SAMPLE).body          # [import, test_a, test_b, test_c, test_d]
    assert xfail_reason(body[1]) == "D3: something"
    assert xfail_reason(body[3]) is None


def test_decision_number():
    assert decision_number("D7") == 7 and decision_number("D11") == 11 and decision_number(None) > 100


def test_uncovered_and_totals(tmp_path):
    path = tmp_path / "t.py"
    path.write_text(SAMPLE)
    rows = collect_xfails(path)
    assert {r["test"] for r in uncovered(rows)} == {"test_a", "test_b", "test_d"}   # none are in TEST_PLAN
    assert outcome_totals(rows) == {FLIPS: 0, RETARGET: 0, PERMANENT: 0}
    assert "(no plan)" in render_table(rows)


def test_every_xfail_in_the_real_parity_tests_is_mapped():
    rows = collect_xfails(PARITY_TESTS)
    assert uncovered(rows) == []
    assert sum(r["runs"] for r in rows) == 21
    assert set(TEST_PLAN) == {r["test"] for r in rows}


def test_totals_for_the_real_parity_tests():
    totals = outcome_totals(collect_xfails(PARITY_TESTS))
    assert totals == {FLIPS: 13, RETARGET: 3, PERMANENT: 5}


def test_rendered_table_has_one_row_per_test_and_a_total_line():
    rows = collect_xfails(PARITY_TESTS)
    table = render_table(rows)
    assert table.count("\n| `test_") == len(rows) - 1 or table.count("| `test_") == len(rows)
    assert "Total 21 strict xfail runs: 13 flip" in table
