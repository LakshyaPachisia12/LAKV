"""Plots and quick summaries.

  python search/plot_results.py grid --file results/grids/c1_dose_qwen25.jsonl --x frac_zeroed --series mask_damaged
  python search/plot_results.py optuna --study tune_Qwen2.5-7B-Instruct_hotpotqa_chain_text_full
  python search/plot_results.py matrix --cell chain_qwen25_hotpot

The matrix summary is a quick look. Paper numbers come from harness/stats.py.
"""
import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict

import sys  # noqa: E402

# The repo root, for harness/ and lakv/, whatever directory the script is run from.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from harness.clusters import clusters_for  # noqa: E402
from harness.stats import cluster_bootstrap_accuracy_ci, cluster_bootstrap_diff_ci  # noqa: E402
from hp_common import load_rows, scored_only  # noqa: E402


def bootstrap_ci(values, rounds=1000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(rounds):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def exact_mcnemar(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = 0.0
    for i in range(k + 1):
        tail += math.comb(n, i) * 0.5 ** n
    return min(1.0, 2 * tail)


def plot_grid(path, x_name, series_name, out_png):
    pooled = defaultdict(list)
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            p = row["params"]
            pooled[(str(p[series_name]), p[x_name])] += scored_only(row["correct"])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for series in sorted({k[0] for k in pooled}):
        xs = sorted({k[1] for k in pooled if k[0] == series}, key=str)
        means, lows, highs = [], [], []
        for x in xs:
            values = pooled[(series, x)]
            low, high = bootstrap_ci(values)
            means.append(100 * sum(values) / len(values))
            lows.append(100 * low)
            highs.append(100 * high)
        labels = [str(x) for x in xs]
        ax.plot(labels, means, marker="o", label=series)
        ax.fill_between(labels, lows, highs, alpha=0.2)
    ax.set_xlabel(x_name)
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"Accuracy vs {x_name} (95% bootstrap CI)")
    ax.legend(title=series_name)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    print("saved", out_png)


def plot_optuna(study_name):
    import optuna
    from optuna.visualization import matplotlib as ovm
    study = optuna.load_study(study_name=study_name,
                              storage=f"sqlite:///search/studies/{study_name}.db")
    jobs = [("history", ovm.plot_optimization_history),
            ("importance", ovm.plot_param_importances),
            ("slice", ovm.plot_slice)]
    for label, fn in jobs:
        try:
            fn(study)
            out = f"search/studies/{study_name}_{label}.png"
            plt.gcf().savefig(out, dpi=200, bbox_inches="tight")
            plt.close("all")
            print("saved", out)
        except Exception as e:
            print("could not make", label, "-", e)


def hit_any_limit(row):
    """True if any agent reached its token limit on this question."""
    return any(row[f"hit_limit_agent{agent}"] for agent in range(3))


def scores_by_question(rows, limit_hits):
    """{qid: score} over the scored questions of one arm.

    limit_hits="wrong" scores every limit hit 0. limit_hits="excluded" leaves them out.
    """
    if limit_hits not in ("wrong", "excluded"):
        raise ValueError("limit_hits must be 'wrong' or 'excluded'")
    scores = {}
    for row in rows:
        if row["correct"] is None:  # could not be scored
            continue
        if not hit_any_limit(row):
            scores[row["qid"]] = row["correct"]
        elif limit_hits == "wrong":
            scores[row["qid"]] = 0
    return scores


def summarize_matrix(cell, smoke):
    folder = os.path.join("results", "matrix_smoke" if smoke else "matrix", cell)
    arm_rows = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        arm_rows[os.path.basename(path)[:-6]] = load_rows(path)

    if "real" not in arm_rows:
        print("no real arm yet in", folder)
        return
    print("questions where any agent hit its token limit:")
    for arm, rows in arm_rows.items():
        hits = sum(1 for row in rows if row["correct"] is not None and hit_any_limit(row))
        print(f"  {arm:<16}{hits:>5}")
    dataset = cell_dataset(arm_rows)
    all_rows = [row for rows in arm_rows.values() for row in rows]
    clusters = clusters_for(dataset, all_rows) if dataset else None
    titles = {"wrong": "limit hits counted as wrong:", "excluded": "limit hits excluded:"}
    for limit_hits, title in titles.items():
        print("\n" + title)
        arms = {arm: scores_by_question(rows, limit_hits) for arm, rows in arm_rows.items()}
        print_arm_table(arms, clusters)
    if clusters:
        print("\nQuALITY questions share articles. Read the plain CI and every McNemar p-value together with the")
        print("cluster CI (articles resampled): the plain ones assume independent questions.")


def cell_dataset(arm_rows):
    """The dataset name stored in the rows' params, or None if there are no rows."""
    for rows in arm_rows.values():
        for row in rows:
            return row.get("params", {}).get("dataset")
    return None


def print_arm_table(arms, clusters=None):
    """Accuracy of each arm, and its paired comparison with the real arm on the questions both have.

    clusters ({qid: article id}) adds the cluster-bootstrap CI of the accuracy and of the difference from real."""
    real = arms["real"]
    header = f"{'arm':<18}{'n':>5}{'acc %':>8}{'95% CI':>16}{'b':>5}{'c':>5}{'p vs real':>11}"
    if clusters:
        header += f"{'cluster CI':>16}{'diff cluster CI':>24}"
    print(header)
    for arm, scores in arms.items():
        values = list(scores.values())
        if not values:
            print(f"{arm:<18}{0:>5}  no scored questions")
            continue
        low, high = bootstrap_ci(values)
        acc = 100 * sum(values) / len(values)
        shared = [q for q in scores if q in real]
        b = sum(1 for q in shared if real[q] == 1 and scores[q] == 0)
        c = sum(1 for q in shared if real[q] == 0 and scores[q] == 1)
        p = exact_mcnemar(b, c) if arm != "real" else float("nan")
        line = f"{arm:<18}{len(values):>5}{acc:>8.1f}   [{100*low:5.1f},{100*high:5.1f}]{b:>5}{c:>5}{p:>11.4f}"
        if clusters:
            line += cluster_columns(arm, scores, real, clusters)
        print(line)


def cluster_columns(arm, scores, real, clusters):
    """The two cluster-CI columns of one table row."""
    ci = cluster_bootstrap_accuracy_ci(scores, clusters)
    text = f"   [{ci['low']:5.1f},{ci['high']:5.1f}]"
    if arm == "real":
        return text
    diff = cluster_bootstrap_diff_ci(real, scores, clusters)
    return text + f"   real-arm {diff['diff']:+5.1f} [{diff['low']:+5.1f},{diff['high']:+5.1f}]"


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--file", required=True)
    g.add_argument("--x", required=True)
    g.add_argument("--series", required=True)
    g.add_argument("--out", default=None)
    o = sub.add_parser("optuna")
    o.add_argument("--study", required=True)
    m = sub.add_parser("matrix")
    m.add_argument("--cell", required=True)
    m.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.mode == "grid":
        out = args.out or args.file.replace(".jsonl", ".png")
        plot_grid(args.file, args.x, args.series, out)
    elif args.mode == "optuna":
        plot_optuna(args.study)
    else:
        summarize_matrix(args.cell, args.smoke)


if __name__ == "__main__":
    main()
