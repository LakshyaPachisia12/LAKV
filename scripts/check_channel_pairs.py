"""Cache relay against text relay on the same question ids, per cell. Read only, CPU only, no model.

  python scripts/check_channel_pairs.py

Reads results/matrix/<cell>/<arm>.jsonl (fields: qid, correct, hit_limit_agent0/1/2). Rows with correct = null are not scored
and are left out of both arms of a pair (only questions scored in both arms are paired).

Two views per comparison:
  as scored      the final answer's `correct`; limit hits are not counted as wrong
  hits = wrong   a question where ANY agent hit its token limit counts as wrong for that arm
b = cache right and text wrong, c = cache wrong and text right. p is the exact two-sided McNemar test; the difference
(cache minus text, in points) has a paired bootstrap 95 % CI (10000 resamples, seed 0). The statistics are
harness/stats.py::compare_arms.
"""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from harness.stats import compare_arms  # noqa: E402

MATRIX_RESULTS = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix"
# (cell, cache arm, text arm)
COMPARISONS = [
    ("chain_qwen25_hotpot", "real", "real_text"),
    ("chain_qwen25_2wiki", "real", "real_text"),
    ("chain_mistral_hotpot", "real", "real_text"),
    ("b1_qwen25", "real", "real_text"),
    ("b1_qwen25_2wiki", "real", "real_text"),
    ("b1_qwen25", "wrong", "wrong_text"),
    ("b1_qwen25_2wiki", "wrong", "wrong_text"),
]


def read_rows(cell, arm):
    path = os.path.join(MATRIX_RESULTS, cell, arm + ".jsonl")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def hit_any_limit(row):
    return any(row[f"hit_limit_agent{agent}"] for agent in range(3))


def outcomes_and_hits(rows, qids):
    by_qid = {row["qid"]: row for row in rows}
    outcomes = {q: by_qid[q]["correct"] for q in qids}
    hits = {q for q in qids if hit_any_limit(by_qid[q])}
    return outcomes, hits


def one_comparison(cell, cache_arm, text_arm):
    cache_rows, text_rows = read_rows(cell, cache_arm), read_rows(cell, text_arm)
    scored_cache = {r["qid"] for r in cache_rows if r["correct"] is not None}
    scored_text = {r["qid"] for r in text_rows if r["correct"] is not None}
    qids = sorted(scored_cache & scored_text)
    cache, cache_hits = outcomes_and_hits(cache_rows, qids)
    text, text_hits = outcomes_and_hits(text_rows, qids)
    result = compare_arms(cache, text, cache_hits, text_hits)
    as_scored = compare_arms(cache, text)["as_wrong"]   # no timeout sets: the scores as they are
    return as_scored, result["as_wrong"], len(cache_rows), len(scored_cache), len(scored_text), len(cache_hits), len(text_hits)


def table_row(label, view):
    ci = view["ci"]
    return (f"{label:<10}{view['n']:>5}{view['acc_a']:>9.1f}{view['acc_b']:>9.1f}{view['a_only']:>5}{view['b_only']:>5}"
            f"{view['p_exact_mcnemar']:>9.4f}{ci['diff']:>+9.1f}   [{ci['low']:+.1f}, {ci['high']:+.1f}]")


def main():
    header = (f"{'view':<10}{'n':>5}{'cache %':>9}{'text %':>9}{'b':>5}{'c':>5}{'p':>9}{'diff':>9}   95% CI")
    for cell, cache_arm, text_arm in COMPARISONS:
        as_scored, hits_wrong, rows, scored_cache, scored_text, hits_cache, hits_text = one_comparison(cell, cache_arm, text_arm)
        print(f"\n{cell}: {cache_arm} (cache) vs {text_arm} (text)   rows {rows}, scored {scored_cache} / {scored_text}, "
              f"questions with an any-agent limit hit among the paired: {hits_cache} / {hits_text}")
        print("  " + header)
        print("  " + table_row("as scored", as_scored))
        print("  " + table_row("hits=wrong", hits_wrong))


if __name__ == "__main__":
    main()
