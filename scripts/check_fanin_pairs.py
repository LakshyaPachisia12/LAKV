"""Paired tests on the fan-in cell (read only, no model): wrong vs none, real vs real_text, real vs none, real vs wrong.

  python scripts/check_fanin_pairs.py
  python scripts/check_fanin_pairs.py --cell fanin_qwen25_hotpot

Rows are paired by qid, only on questions scored in both arms. Both views of harness/stats.py::compare_arms are printed:
limit hits counted as wrong, and limit hits excluded. Also lists the questions the wrong arm could not score (no donor
within the length tolerance) with the skip reason from the full per-question log.
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "search"))

from check_null_arms import read_jsonl  # noqa: E402
from check_wrong_vs_none import outcomes_and_limit_hits  # noqa: E402
from harness.stats import compare_arms  # noqa: E402

MATRIX_RESULTS = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix"
LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition\Qwen2.5-7B-Instruct_0311af"
WRONG_LOG = "hotpotqa_fanin_cache_wrong_b1_explicit_tok448_seed0.jsonl"
PAIRS = (("wrong", "none"), ("real", "real_text"), ("real", "none"), ("real", "wrong"))


def print_pair(name_a, name_b, view_name, view):
    ci = view["ci"]
    print(f"  {view_name:<22} n={view['n']}  {name_a} {view['acc_a']:.1f}  {name_b} {view['acc_b']:.1f}  "
          f"only-{name_a} {view['a_only']}  only-{name_b} {view['b_only']}  discordant {view['a_only'] + view['b_only']}  "
          f"p={view['p_exact_mcnemar']:.4f}  diff {ci['diff']:+.1f} [{ci['low']:+.1f}, {ci['high']:+.1f}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default="fanin_qwen25_hotpot")
    args = parser.parse_args()
    cell_dir = os.path.join(MATRIX_RESULTS, args.cell)
    rows = {arm: read_jsonl(os.path.join(cell_dir, arm + ".jsonl"))
            for arm in ("real", "real_text", "none", "wrong", "zeroed", "random")}
    scored = {arm: outcomes_and_limit_hits(r) for arm, r in rows.items()}
    print(f"cell {args.cell}; questions scored: " + ", ".join(f"{arm} {len(s[0])}" for arm, s in scored.items()))
    for name_a, name_b in PAIRS:
        result = compare_arms(scored[name_a][0], scored[name_b][0], scored[name_a][1], scored[name_b][1])
        print(f"\n{name_a} vs {name_b}   (limit hits: {name_a} {result['timeouts_a']}, {name_b} {result['timeouts_b']})")
        print_pair(name_a, name_b, "limit hits as wrong", result["as_wrong"])
        print_pair(name_a, name_b, "limit hits excluded", result["excluded"])

    nulls = [r["qid"] for r in rows["wrong"] if r["correct"] is None]
    print(f"\nunscored rows in wrong.jsonl: {len(nulls)}  qids {sorted(nulls)}")
    log = {int(r["qid"]): r for r in read_jsonl(os.path.join(LOG_DIR, WRONG_LOG))}
    for qid in sorted(nulls):
        skip = log[qid]["skip_log"]
        print(f"  qid {qid}: {log[qid]['skip_reason']} | {dict((k, skip[k]) for k in skip if k != 'candidates')}")


if __name__ == "__main__":
    main()
