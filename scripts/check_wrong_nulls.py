"""The wrong arm has questions with correct = null. Why, and what do the paired numbers look like without them? Read only.

  python scripts/check_wrong_nulls.py

Reads results/matrix/<cell>/*.jsonl for the scores, and the full per-question logs of logs/run_condition for the skip
reasons and the cache lengths (the matrix rows keep neither).

Where a null comes from (this repository):
  lakv/b1.py                 build_donor_record (line ~98-105): a hop with no donor in the pool within the tolerance of the
                             real cache length, in both the cache and the re-encoded text length, gets {"unavailable": ...}
  lakv/b1.py                 two_channel_eligible (lines 72-84) and LENGTH_MATCH_TOLERANCE = 0.05 (lakv/causal_audit.py:247)
  lakv/evaluator.py          line ~573-574: first_unavailable(record) -> raise DonorUnavailable
  harness/condition_runner.py  lines 271-273: DonorUnavailable -> row["skip_reason"], and the question keeps score None
  harness/condition_plan.py  line 31: the arm "wrong" is the config suffix _audit_length_matched
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "search"))

from check_null_arms import read_jsonl  # noqa: E402
from harness.stats import compare_arms  # noqa: E402

MATRIX_RESULTS = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix"
LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition\Qwen2.5-7B-Instruct_0311af"
DEFAULT_CELL = "chain_qwen25_hotpot"
# the prefix of the log file names, by dataset
LOG_PREFIX = {"hotpot": "hotpotqa", "2wiki": "2wikimultihopqa"}


def hit_any_limit(row):
    return any(row[f"hit_limit_agent{agent}"] for agent in range(3))


def outcomes_and_limit_hits(rows, keep_qids):
    outcomes = {}
    limit_hits = set()
    for row in rows:
        if row["qid"] in keep_qids and row["correct"] is not None:
            outcomes[row["qid"]] = row["correct"]
            if hit_any_limit(row):
                limit_hits.add(row["qid"])
    return outcomes, limit_hits


def mean(values):
    return sum(values) / len(values)


def describe(log_rows):
    """Plain numbers of a group of full log rows: question length, answer type, cache length of hops 1 and 2."""
    return {"n": len(log_rows),
            "question chars": mean([len(r["question"]) for r in log_rows]),
            "gold is yes/no": sum(1 for r in log_rows if r["gold"].lower() in ("yes", "no")),
            "gold words": mean([len(r["gold"].split()) for r in log_rows]),
            "real cache len hop 1": mean([r["relay_cache_lens"][1] for r in log_rows]),
            "real cache len hop 2": mean([r["relay_cache_lens"][2] for r in log_rows])}


def print_pair(title, name_a, name_b, outcomes_a, hits_a, outcomes_b, hits_b):
    view = compare_arms(outcomes_a, outcomes_b, hits_a, hits_b)["as_wrong"]
    ci = view["ci"]
    print(f"  {title:<18} n={view['n']}  {name_a} {view['acc_a']:.1f} %  {name_b} {view['acc_b']:.1f} %  "
          f"only-{name_a}={view['a_only']}  only-{name_b}={view['b_only']}  p={view['p_exact_mcnemar']:.4f}  "
          f"diff {ci['diff']:+.1f} [{ci['low']:+.1f}, {ci['high']:+.1f}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default=DEFAULT_CELL, help="a chain cell id, for example chain_qwen25_2wiki")
    args = parser.parse_args()
    prefix = LOG_PREFIX["2wiki" if "2wiki" in args.cell else "hotpot"]
    matrix_dir = os.path.join(MATRIX_RESULTS, args.cell)
    wrong_log_name = f"{prefix}_A_nopass_audit_length_matched_b1_explicit_tok448_seed0.jsonl"
    real_log_name = f"{prefix}_A_nopass_b1_explicit_tok448_seed0.jsonl"

    arms = {arm: read_jsonl(os.path.join(matrix_dir, arm + ".jsonl")) for arm in ("real", "none", "wrong")}
    wrong_log = {int(r["qid"]): r for r in read_jsonl(os.path.join(LOG_DIR, wrong_log_name))}
    real_log = {int(r["qid"]): r for r in read_jsonl(os.path.join(LOG_DIR, real_log_name))}
    print(f"cell {args.cell}\n")

    nulls = [row for row in arms["wrong"] if row["correct"] is None]
    null_ids = {row["qid"] for row in nulls}
    print(f"{len(nulls)} rows of wrong.jsonl have correct = null. Their ids: {sorted(null_ids)}\n")

    print("Fields of each null row (matrix file), and the skip reason from the full log")
    for row in nulls:
        fields = {key: row[key] for key in ("qid", "correct", "hit_limit_agent0", "hit_limit_agent1", "hit_limit_agent2")}
        log = wrong_log[row["qid"]]
        skip = log["skip_log"]
        print(f"  {fields}")
        print(f"      skip_reason={log['skip_reason']!r}  hop={skip['agent_idx']}  target_cache_len={skip['target_cache_len']}  "
              f"nearest_donor_cache_len={skip['nearest_donor_cache_len']}  pool_size={skip['pool_size']}")

    print("\nSkipped questions against the others (full logs of the real arm; the donor match depends on these lengths)")
    skipped = [real_log[q] for q in sorted(null_ids)]
    # the real log also holds the 100 donor-pool questions (qids up to 7289); only the 300 matrix questions count
    matrix_ids = {row["qid"] for row in arms["real"]}
    others = [real_log[q] for q in sorted(matrix_ids) if q not in null_ids]
    for name, group in (("skipped", skipped), ("others", others)):
        numbers = describe(group)
        print(f"  {name:<8}" + "  ".join(f"{key}={value:.1f}" if isinstance(value, float) else f"{key}={value}"
                                         for key, value in numbers.items()))
    longest_others = max(r["relay_cache_lens"][1] for r in others)
    print(f"  longest hop-1 cache among the others: {longest_others}; skipped hop-1 caches: "
          f"{sorted(r['relay_cache_lens'][1] for r in skipped)}")

    print("\nPaired comparisons on the same questions (limit hits counted as wrong; no arm has any limit hit here)")
    keep = {row["qid"] for row in arms["wrong"] if row["correct"] is not None}
    scored = {arm: outcomes_and_limit_hits(rows, keep) for arm, rows in arms.items()}
    print_pair("wrong vs none", "wrong", "none", *scored["wrong"], *scored["none"])
    print_pair("real vs none", "real", "none", *scored["real"], *scored["none"])
    print_pair("real vs wrong", "real", "wrong", *scored["real"], *scored["wrong"])
    keep_all = {row["qid"] for row in arms["real"]}
    print("  for reference, real vs none on all 300 questions:")
    all_scored = {arm: outcomes_and_limit_hits(rows, keep_all) for arm, rows in arms.items()}
    print_pair("real vs none (300)", "real", "none", *all_scored["real"], *all_scored["none"])


if __name__ == "__main__":
    main()
