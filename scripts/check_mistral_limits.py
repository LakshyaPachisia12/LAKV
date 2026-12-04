"""Does max_new_tokens=128 truncate Mistral's answers, and did the tuning objective hide it? Read only, CPU only, no model.

  python scripts/check_mistral_limits.py
  python scripts/check_mistral_limits.py --cell chain_mistral_hotpot

Reads results/matrix/<cell>/<arm>.jsonl (score, limit flags) and the full per-question logs of logs/run_condition (the agents'
outputs). Sections:
  A. the tuning objective: what it counts, and the dev limit-hit rate of the real arm at each token budget (from the tuning logs)
  B. limit hits per agent position, per arm, in the cell
  C. real arm, limit-hit questions: is the gold answer inside the final agent's output?
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from lakv.qa_scoring import normalize_answer  # noqa: E402

MATRIX_RESULTS = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix"
LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition\Mistral-7B-Instruct-v0.3_32191a"
TEST_SIZE = 300          # search/hp_common.py: test ids are 0..299, donor ids 300..399, dev ids 400 and up
DEV_FIRST_ID = 400
TOKEN_GRID = (128, 192, 256, 320, 384, 448, 512)
ARMS = ("real", "real_text", "none", "wrong")
SHOWN_CHARS = 300
SEED = 0


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def hit_flags(row):
    return [bool(row[f"hit_limit_agent{agent}"]) for agent in range(3)]


def section_a():
    print("A. Tuning objective, real arm, cache relay, template v2_neutral_b, dev questions (qid >= 400), seed 0")
    print("   objective = mean of the 0/1 `score` of every dev question (search/search_optuna.py:69-81); the limit flags are dropped")
    print(f"   {'tokens':>6}{'dev n':>7}{'acc as tuned':>14}{'any agent hit limit':>21}{'acc, hits = wrong':>19}{'acc, hits excluded':>20}")
    for tokens in TOKEN_GRID:
        path = os.path.join(LOG_DIR, f"hotpotqa_A_nopass_b1_tok{tokens}_seed0.jsonl")
        rows = [r for r in read_jsonl(path) if int(r["qid"]) >= DEV_FIRST_ID and r["skip_reason"] is None]
        n = len(rows)
        hits = [r for r in rows if any(hit_flags(r))]
        kept = [r for r in rows if not any(hit_flags(r))]
        as_tuned = sum(r["score"] == 1 for r in rows) / n
        hits_wrong = sum(r["score"] == 1 and not any(hit_flags(r)) for r in rows) / n
        excluded = sum(r["score"] == 1 for r in kept) / len(kept)
        print(f"   {tokens:>6}{n:>7}{100 * as_tuned:>13.1f}%{len(hits):>21}{100 * hits_wrong:>18.1f}%{100 * excluded:>19.1f}%")


def section_b(cell_dir):
    print("\nB. Limit hits per agent position (rows of results/matrix/<cell>/<arm>.jsonl; None = agent did not run)")
    print(f"   {'arm':<10}{'rows':>5}{'scored':>8}{'agent 1':>9}{'agent 2':>9}{'agent 3':>9}{'any':>6}{'acc %':>7}"
          f"{'acc, hits=wrong':>17}{'acc, hits excluded':>20}")
    for arm in ARMS:
        rows = read_jsonl(os.path.join(cell_dir, arm + ".jsonl"))
        scored = [r for r in rows if r["correct"] is not None]
        per_agent = [sum(1 for r in scored if r[f"hit_limit_agent{a}"]) for a in range(3)]
        any_hit = sum(1 for r in scored if any(hit_flags(r)))
        kept = [r for r in scored if not any(hit_flags(r))]
        acc = 100 * sum(r["correct"] == 1 for r in scored) / len(scored)
        strict = 100 * sum(r["correct"] == 1 and not any(hit_flags(r)) for r in scored) / len(scored)
        excluded = 100 * sum(r["correct"] == 1 for r in kept) / len(kept)
        print(f"   {arm:<10}{len(rows):>5}{len(scored):>8}{per_agent[0]:>9}{per_agent[1]:>9}{per_agent[2]:>9}{any_hit:>6}"
              f"{acc:>7.1f}{strict:>17.1f}{excluded:>20.1f}")
    print("   (a row with correct = null is not scored: the wrong arm has questions with no donor within 5% of the length)")


def final_output(row):
    return row["agents"][-1]["output"]


def section_c(cell_dir):
    print("\nC. Real arm, questions where some agent hit its token limit: is the gold answer inside the final agent's output?")
    matrix = {r["qid"]: r for r in read_jsonl(os.path.join(cell_dir, "real.jsonl"))}
    log = {int(r["qid"]): r for r in read_jsonl(os.path.join(LOG_DIR, "hotpotqa_A_nopass_b1_tok128_seed0.jsonl"))}
    hit_ids = [q for q, r in matrix.items() if r["correct"] is not None and any(hit_flags(r))]
    contains = lambda q: normalize_answer(log[q]["gold"]) in normalize_answer(final_output(log[q]))
    inside = [q for q in hit_ids if contains(q)]
    print(f"   limit-hit questions: {len(hit_ids)}")
    print(f"   gold (normalized) is a substring of the final agent's output: {len(inside)}")
    print(f"     of those, scored correct {sum(matrix[q]['correct'] == 1 for q in inside)}, "
          f"scored wrong {sum(matrix[q]['correct'] == 0 for q in inside)}")
    print(f"   gold NOT in the final output: {len(hit_ids) - len(inside)}, scored correct "
          f"{sum(matrix[q]['correct'] == 1 for q in hit_ids if q not in inside)}")
    by_final = [q for q in hit_ids if matrix[q]["hit_limit_agent2"]]
    print(f"   the final agent itself hit its limit in {len(by_final)} of them; gold inside its output in "
          f"{sum(contains(q) for q in by_final)}")
    only_earlier = [q for q in hit_ids if not matrix[q]["hit_limit_agent2"]]
    print(f"   only agent 1 and/or 2 hit (final agent finished): {len(only_earlier)}; gold inside the final output in "
          f"{sum(contains(q) for q in only_earlier)}")
    print(f"   rows of the matrix file agree with the log on the score for "
          f"{sum(matrix[q]['correct'] == log[q]['score'] for q in hit_ids)} of {len(hit_ids)} of these questions")
    print(f"\n   5 limit-hit questions, random.Random({SEED}).sample:")
    for q in random.Random(SEED).sample(hit_ids, 5):
        row = log[q]
        text = final_output(row)
        print(f"   qid {q}  gold={row['gold']!r}  predicted={row['predicted']!r}  score={row['score']}  "
              f"limit flags={hit_flags(row)}  gold in output={contains(q)}")
        print(f"     final output: {text[:SHOWN_CHARS]!r}{'...' if len(text) > SHOWN_CHARS else ''}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default="chain_mistral_hotpot")
    args = parser.parse_args()
    cell_dir = os.path.join(MATRIX_RESULTS, args.cell)
    section_a()
    section_b(cell_dir)
    section_c(cell_dir)


if __name__ == "__main__":
    main()
