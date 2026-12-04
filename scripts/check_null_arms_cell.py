"""check_null_arms.py for any cell, plus the unscored rows of the wrong arm. Read only, CPU only, no model.

  python scripts/check_null_arms_cell.py --cell chain_mistral_hotpot --log_dir <logs/run_condition/<model folder>> --tag b1_tok128

--tag is the part of the log file name between the arm and `_seed0`: the Mistral cell used template v2_neutral_b at 128 tokens,
so its logs are hotpotqa_A_nopass_audit_zeroed_b1_tok128_seed0.jsonl (Qwen's were ..._b1_explicit_tok448_seed0.jsonl).

Prints:
  1. the wrong arm's rows with correct = null: skip reason and the donor search that failed (lakv/b1.py, DonorUnavailable)
  2. zeroed and random: the log against the matrix file, counts, 3 example outputs, and every row whose output contains the gold
     answer (these would be correct answers scored 0 by mistake)
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from check_null_arms import agrees_with_matrix, counts, final_output, hit_limit, read_jsonl  # noqa: E402

MATRIX_RESULTS = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix"
DEFAULT_LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition\Mistral-7B-Instruct-v0.3_32191a"
SHOWN_CHARS = 300
SEED = 0


def log_name(arm_suffix, tag):
    return f"hotpotqa_A_nopass_{arm_suffix}_{tag}_seed0.jsonl"


def unscored_wrong_rows(matrix_dir, log_dir, tag):
    matrix = read_jsonl(os.path.join(matrix_dir, "wrong.jsonl"))
    log = {int(r["qid"]): r for r in read_jsonl(os.path.join(log_dir, log_name("audit_length_matched", tag)))}
    nulls = [r for r in matrix if r["correct"] is None]
    print(f"1. wrong arm: {len(nulls)} of {len(matrix)} matrix rows have correct = null")
    for row in nulls:
        entry = log[row["qid"]]
        skip = entry.get("skip_log") or {}
        print(f"   qid {row['qid']:>3}  skip_reason={entry['skip_reason']!r}  hop={skip.get('agent_idx')}  "
              f"target_cache_len={skip.get('target_cache_len')}  nearest_donor_cache_len={skip.get('nearest_donor_cache_len')}  "
              f"pool_size={skip.get('pool_size')}")
    reasons = {log[r["qid"]]["skip_reason"] for r in nulls}
    print(f"   distinct skip reasons: {sorted(reasons)}")


def show(row):
    text = final_output(row)
    print(f"   qid {row['qid']}  gold={row['gold']!r}  predicted={row['predicted']!r}  score={row['score']}  "
          f"limit_hit={hit_limit(row)}")
    print(f"     output: {text[:SHOWN_CHARS]!r}{'...' if len(text) > SHOWN_CHARS else ''}")


def null_arm(arm, matrix_dir, log_dir, tag):
    from lakv.qa_scoring import normalize_answer
    name = log_name(f"audit_{arm}", tag)
    rows = read_jsonl(os.path.join(log_dir, name))
    matrix_rows = read_jsonl(os.path.join(matrix_dir, arm + ".jsonl"))
    print(f"\n   {arm}: {name}")
    print(f"   log agrees with the matrix file on {agrees_with_matrix(rows, matrix_rows)} of {len(rows)} questions")
    for key, value in counts(rows).items():
        print(f"     {key:<30}{value:>5}")
    holds_gold = [r for r in rows if normalize_answer(r["gold"]) in normalize_answer(final_output(r))]
    print(f"     rows whose final output contains the gold answer: {len(holds_gold)}"
          f" (scored correct: {sum(r['score'] == 1 for r in holds_gold)})")
    for row in holds_gold[:3]:
        show(row)
    print(f"   3 example outputs, random.Random({SEED}).sample (test questions only, qid < 300):")
    test_rows = [r for r in rows if int(r["qid"]) < 300 and r["skip_reason"] is None]
    for row in random.Random(SEED).sample(test_rows, 3):
        show(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default="chain_mistral_hotpot")
    parser.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--tag", default="b1_tok128")
    args = parser.parse_args()
    matrix_dir = os.path.join(MATRIX_RESULTS, args.cell)
    unscored_wrong_rows(matrix_dir, args.log_dir, args.tag)
    print("\n2. zeroed and random")
    for arm in ("zeroed", "random"):
        null_arm(arm, matrix_dir, args.log_dir, args.tag)


if __name__ == "__main__":
    main()
