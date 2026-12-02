"""Paired test of the wrong arm against the none arm, from the saved matrix results (read only).

  python scripts/check_wrong_vs_none.py
  python scripts/check_wrong_vs_none.py --cell chain_qwen25_2wiki
  python scripts/check_wrong_vs_none.py --dir <path to results/matrix/<cell>>

Pairs the rows by qid. Two views, as in search/plot_results.py: limit hits counted as wrong, and limit hits excluded
(a question is dropped when either arm hit its token limit). The stats are harness/stats.py::compare_arms.
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "search"))

from harness.stats import compare_arms  # noqa: E402
from hp_common import load_rows  # noqa: E402
from plot_results import hit_any_limit  # noqa: E402

MATRIX_RESULTS = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix"
DEFAULT_CELL = "chain_qwen25_hotpot"


def outcomes_and_limit_hits(rows):
    """({qid: correct}, {qids where any agent hit its limit}) over the scored rows."""
    outcomes = {}
    limit_hits = set()
    for row in rows:
        if row["correct"] is None:
            continue
        outcomes[row["qid"]] = row["correct"]
        if hit_any_limit(row):
            limit_hits.add(row["qid"])
    return outcomes, limit_hits


def print_view(title, view):
    low_high = f"[{view['ci']['low']:+.1f}, {view['ci']['high']:+.1f}]"
    print(title)
    print(f"  n paired                  {view['n']}")
    print(f"  wrong accuracy            {view['acc_a']:.1f} %")
    print(f"  none accuracy             {view['acc_b']:.1f} %")
    print(f"  wrong right, none wrong   {view['a_only']}")
    print(f"  none right, wrong wrong   {view['b_only']}")
    print(f"  exact McNemar p           {view['p_exact_mcnemar']:.4f}")
    print(f"  wrong - none, 95% CI      {view['ci']['diff']:+.1f} points {low_high}  (paired bootstrap)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default=DEFAULT_CELL, help="a cell id, for example chain_qwen25_2wiki")
    parser.add_argument("--dir", default=None, help="the folder of the arm files; overrides --cell")
    args = parser.parse_args()
    if args.dir is None:
        args.dir = os.path.join(MATRIX_RESULTS, args.cell)

    wrong, wrong_hits = outcomes_and_limit_hits(load_rows(os.path.join(args.dir, "wrong.jsonl")))
    none, none_hits = outcomes_and_limit_hits(load_rows(os.path.join(args.dir, "none.jsonl")))
    result = compare_arms(wrong, none, wrong_hits, none_hits)

    print(f"{args.dir}")
    print(f"questions scored: wrong {len(wrong)}, none {len(none)}")
    print(f"questions with a limit hit: wrong {result['timeouts_a']}, none {result['timeouts_b']}\n")
    print_view("View 1: limit hits counted as wrong", result["as_wrong"])
    print()
    print_view("View 2: limit hits excluded", result["excluded"])
    dropped = result["as_wrong"]["n"] - result["excluded"]["n"]
    print(f"  rows dropped vs view 1    {dropped} (either arm hit a limit)")


if __name__ == "__main__":
    main()
