"""Prints the xfail-to-decision table for docs/PROTOCOL_V2.md (CPU only).

  python scripts/xfail_map.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.xfail_map import collect_xfails, render_table, uncovered  # noqa: E402


def main():
    rows = collect_xfails(REPO / "tests" / "test_arm_parity.py")
    print(render_table(rows))
    missing = uncovered(rows)
    print()
    print("xfails no decision covers:", [row["test"] for row in missing] or "none")


if __name__ == "__main__":
    main()
