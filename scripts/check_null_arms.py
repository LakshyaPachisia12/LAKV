"""Is the 0.0 of the zeroed and random arms a real result or a scoring bug? Read only.

  python scripts/check_null_arms.py
  python scripts/check_null_arms.py --log_dir <logs/run_condition/<model folder>>

The matrix files (results/matrix/<cell>/<arm>.jsonl) keep only the score and the limit-hit flags. The model text is in the
full per-question logs of logs/run_condition, so those are read, and each log is first checked against the matrix file
(same score and same limit-hit flags on every question).

Scoring code that decides the outcome (this repository):
  harness/condition_runner.py  score_final_answer -> text_to_score (no thinking mode: the whole output is scored)
  lakv/evaluator.py            score_sample: extract_qa_answer, exact_match_score, f1_score
  lakv/qa_scoring.py           extract_qa_answer (None only for empty text), exact_match_score (None -> False), normalize_answer
A limit hit does not change the score. The matrix summary counts it as wrong or leaves it out (search/plot_results.py).
"""
import argparse
import json
import os
import random

DEFAULT_LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition\Qwen2.5-7B-Instruct_0311af"
DEFAULT_MATRIX_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix\chain_qwen25_hotpot"
LOG_NAMES = {"zeroed": "hotpotqa_A_nopass_audit_zeroed_b1_explicit_tok448_seed0.jsonl",
             "random": "hotpotqa_A_nopass_audit_random_b1_explicit_tok448_seed0.jsonl"}
SHOWN_CHARS = 300
SEED = 0


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def hit_limit(row):
    return any(row[f"hit_limit_agent{agent}"] for agent in range(3))


def final_output(row):
    return row["agents"][-1]["output"]


def counts(rows):
    """How many rows, limit hits, rows without an extracted answer, rows with a non-empty extracted answer, correct."""
    no_answer = sum(1 for row in rows if row["predicted"] is None)
    return {"rows": len(rows),
            "limit hits (any agent)": sum(1 for row in rows if hit_limit(row)),
            "final agent hit its limit": sum(1 for row in rows if row["hit_limit_agent2"]),
            "no extracted answer": no_answer,
            "non-empty extracted answer": sum(1 for row in rows if row["predicted"]),
            "empty final output": sum(1 for row in rows if not final_output(row).strip()),
            "correct": sum(1 for row in rows if row["score"] == 1)}


def agrees_with_matrix(log_rows, matrix_rows):
    """Number of questions whose score and limit flags are the same in the log and in the matrix file."""
    matrix = {row["qid"]: row for row in matrix_rows}
    same = 0
    for row in log_rows:
        other = matrix.get(int(row["qid"]))
        if other is None:
            continue
        same_flags = all(row[f"hit_limit_agent{a}"] == other[f"hit_limit_agent{a}"] for a in range(3))
        if row["score"] == other["correct"] and same_flags:
            same += 1
    return same


def pick_samples(rows):
    """The first 10 rows, then 10 more from the rest chosen with a fixed seed."""
    first = rows[:10]
    rest = rows[10:]
    chosen = random.Random(SEED).sample(rest, 10)
    return first, chosen


def show(row):
    text = final_output(row).replace("\n", "\n")
    print(f"  qid {row['qid']}  gold={row['gold']!r}  predicted={row['predicted']!r}  score={row['score']}  "
          f"limit_hit={hit_limit(row)}")
    print(f"    output: {text[:SHOWN_CHARS]}{'...' if len(text) > SHOWN_CHARS else ''}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--matrix_dir", default=DEFAULT_MATRIX_DIR)
    args = parser.parse_args()

    for arm, log_name in LOG_NAMES.items():
        rows = read_jsonl(os.path.join(args.log_dir, log_name))
        matrix_rows = read_jsonl(os.path.join(args.matrix_dir, arm + ".jsonl"))
        print("=" * 100)
        print(f"{arm}: {log_name}")
        print(f"log agrees with the matrix file on {agrees_with_matrix(rows, matrix_rows)} of {len(rows)} questions")
        for name, value in counts(rows).items():
            print(f"  {name:<30}{value:>5}")
        first, chosen = pick_samples(rows)
        print(f"\nfirst 10 rows:")
        for row in first:
            show(row)
        print(f"\n10 more, random.Random({SEED}).sample of rows 10 onwards:")
        for row in chosen:
            show(row)
        print()


if __name__ == "__main__":
    main()
