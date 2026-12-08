"""Summary of the delegation v2 cell (deleg2_*): per arm counts, and the paired cache comparisons. Read only, CPU only.

  python scripts/check_deleg2.py                                  # deleg2_qwen25_hotpot, the matrix-runner results and logs
  python scripts/check_deleg2.py --cell deleg2_mistral_hotpot
  python scripts/check_deleg2.py --results_root <dir with <cell>/<arm>.jsonl> --log_root <dir with the model's log folder>

Scores and unscored rows come from results/matrix/<cell>/<arm>.jsonl (correct, null = unscored). The session fields come from
the per-question logs (logs/run_condition/<model folder>/hotpotqa_delegation_v2_<channel>_<arm>_*_seed0.jsonl):
  turn-limit hits   hit_max_turns: the root used all 20 turns without answering (such a session is scored wrong)
  no llm_query      sessions that never called llm_query (invalid by the v2 design)
  nudged            sessions where the root was told once to call llm_query
Paired rows use harness/stats.py::compare_arms: diff = first arm minus second arm in points, paired bootstrap 95 % CI
(10000 resamples, seed 0), exact two-sided McNemar p, n = questions scored in both arms. "valid only" keeps the questions where
both arms' sessions called llm_query at least once.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from harness.stats import compare_arms  # noqa: E402

RUNNER = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner"
# arm name in the matrix -> (file stem in results/matrix/<cell>, channel and arm in the log file name)
ARMS = {"real": ("real", "cache_real"), "real@text": ("real_text", "text_real"), "none": ("none", "cache_none"),
        "wrong": ("wrong", "cache_wrong"), "zeroed": ("zeroed", "cache_zeroed"),
        # X4 (cell deleg2_x4_<model>_hotpot; pass it with --also_cells)
        "real_prefix": ("real_prefix", "cache_real_prefix"), "real_bare@text": ("real_bare_text", "text_real_bare")}
PAIRS = [("real", "none"), ("real", "real@text"), ("real_prefix", "real"), ("real_prefix", "real@text"),
         ("real_bare@text", "real@text"), ("real_bare@text", "real")]


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_arm(results_root, log_root, cell, arm, also_cells=(), model_dir="Qwen2.5-7B-Instruct_*"):
    """{qid: {correct, hit_max_turns, llm_query_calls, nudged}} for the questions in the arm's matrix file (looked up in
    `cell`, then in each of also_cells)."""
    stem, log_stem = ARMS[arm]
    candidates = [os.path.join(results_root, c, stem + ".jsonl") for c in (cell, *also_cells)]
    found = [path for path in candidates if os.path.exists(path)]
    if not found:
        raise FileNotFoundError(f"no {stem}.jsonl in {[cell, *also_cells]}")
    matrix = read_jsonl(found[0])
    # "_b1" right after the stem keeps cache_real from also matching cache_real_prefix; model_dir keeps models apart
    pattern = os.path.join(log_root, model_dir, f"hotpotqa_delegation_v2_{log_stem}_b1*_seed0.jsonl")
    paths = glob.glob(pattern)
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one log file for {pattern}, found {len(paths)}")
    logs = {int(row["qid"]): row for row in read_jsonl(paths[0])}
    rows = {}
    for row in matrix:
        log = logs.get(row["qid"], {})
        rows[row["qid"]] = {"correct": row["correct"], "hit_max_turns": bool(log.get("hit_max_turns")),
                            "llm_query_calls": log.get("llm_query_calls"), "nudged": bool(log.get("nudged_llm_query"))}
    return rows


def count(rows, test):
    return sum(1 for row in rows.values() if row["correct"] is not None and test(row))


def arm_line(arm, rows):
    scored = [r for r in rows.values() if r["correct"] is not None]
    accuracy = 100 * sum(r["correct"] == 1 for r in scored) / len(scored) if scored else float("nan")
    return (f"  {arm:<10}{len(rows):>6}{len(scored):>8}{accuracy:>8.1f}{count(rows, lambda r: r['hit_max_turns']):>13}"
            f"{count(rows, lambda r: not r['llm_query_calls']):>13}{count(rows, lambda r: r['nudged']):>9}"
            f"{len(rows) - len(scored):>10}")


def pair_line(label, view):
    ci = view["ci"]
    return (f"  {label:<30}{view['n']:>7}{view['acc_a']:>9.1f}{view['acc_b']:>9.1f}{view['a_only']:>6}{view['b_only']:>6}"
            f"{view['p_exact_mcnemar']:>9.4f}{ci['diff']:>+8.1f}   [{ci['low']:+.1f}, {ci['high']:+.1f}]")


def paired(first, second, valid_only):
    """compare_arms on the questions scored in both arms (and, if valid_only, with an llm_query call in both)."""
    def keep(row):
        return row["correct"] is not None and (not valid_only or row["llm_query_calls"])
    qids = sorted(q for q in first if q in second and keep(first[q]) and keep(second[q]))
    if not qids:
        return None
    return compare_arms({q: first[q]["correct"] for q in qids}, {q: second[q]["correct"] for q in qids})["as_wrong"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default="deleg2_qwen25_hotpot")
    parser.add_argument("--results_root", default=os.path.join(RUNNER, "results", "matrix"))
    parser.add_argument("--log_root", default=os.path.join(RUNNER, "logs", "run_condition"))
    parser.add_argument("--also_cells", nargs="*", default=[], help="more cells to look for arm files in (X4)")
    parser.add_argument("--model_dir", default="Qwen2.5-7B-Instruct_*", help="the model's log folder (glob)")
    args = parser.parse_args()

    arms = {}
    for arm in ARMS:
        try:
            arms[arm] = load_arm(args.results_root, args.log_root, args.cell, arm, args.also_cells, args.model_dir)
        except FileNotFoundError as error:
            print(f"  {arm}: not available ({error})")
    print(f"\n{args.cell}")
    print(f"  {'arm':<10}{'rows':>6}{'scored':>8}{'acc %':>8}{'turn limit':>13}{'no llm_query':>13}{'nudged':>9}{'unscored':>10}")
    print("  (turn limit, no llm_query and nudged are counted over scored rows)")
    for arm, rows in arms.items():
        print(arm_line(arm, rows))

    print(f"\n  {'comparison':<30}{'n pairs':>7}{'first %':>9}{'second %':>9}{'b':>6}{'c':>6}{'p':>9}{'diff':>8}   95% CI")
    print("  (b = first right and second wrong, c = first wrong and second right; diff = first minus second)")
    for first, second in PAIRS:
        if first not in arms or second not in arms:
            continue
        for valid_only in (False, True):
            view = paired(arms[first], arms[second], valid_only)
            label = f"{first} vs {second}" + (", valid only" if valid_only else "")
            print(pair_line(label, view) if view else f"  {label:<30} no paired questions")


if __name__ == "__main__":
    main()
