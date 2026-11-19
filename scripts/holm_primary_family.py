"""Holm-adjusted p-values for the paper's primary family of 8 comparisons.

Reads ONLY saved per-question result JSONs (no model, no GPU). For each of the
8 comparisons it computes the exact two-sided McNemar p-value with
lakv.stats.mcnemar_test (pairs matched by idx, so only questions completed by
both arms count), then applies Holm over the 8 p-values.

Run (from the repo root):

    python scripts/holm_primary_family.py [--results-root PATH]

results/ is gitignored, so on a fresh checkout pass --results-root pointing at
a directory that holds the run folders below. Without the flag the script tries
<repo>/results, then <repo>/../LAKV/results (the main checkout).

Primary family (paper: docs/latex/main_v9.tex ~lines 308-313 and 669-700):
real vs mismatched and dropped vs mismatched, for Qwen2.5 chain, Qwen2.5
fan-in, Mistral chain, Qwen3-8B chain. All runs are n=100.

Run folders used (paths relative to the results root):

  Qwen2.5 chain   run_20261009_113254/experiment_results.json
                  arms: A (real), A_audit_dropped, A_audit_mismatched   (28 layers)
  Mistral chain   run_20261011_141020/experiment_results.json
                  arms: A, A_audit_dropped, A_audit_mismatched          (32 layers)
  Qwen3-8B chain  run_20261011_221317/experiment_results.json
                  arms: A, A_audit_dropped, A_audit_mismatched          (36 layers)
  Qwen2.5 fan-in  recursive_poc_check/run_20261009_125426/transcripts.json
                  arms: kv (real), kv_audit_dropped, kv_audit_mismatched
                  (model_name Qwen/Qwen2.5-7B-Instruct, n_children=2,
                   causal_audit_child_idx="all")

How the chain runs were identified: the chain JSONs of runs this old carry no
model name, so the model is read from hop_stats n_layers_total (28 = Qwen2.5-7B,
32 = Mistral-7B-v0.3, 36 = Qwen3-8B) and cross-checked against the accuracies
and p-values reported in the paper (e.g. Qwen2.5 chain 59% dropped vs 29%
mismatched). Other n=100 mismatched-only reruns (run_20261011_150444, _184238,
_234807, run_20261012_093630) are donor-seed checks and are not used here.

The paper's own numbers are listed in PAPER below. Any comparison whose
unadjusted p differs from the paper's by more than a factor of 1.5 (or whose
run file is missing) is flagged in the output, never forced to match.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lakv.stats import mcnemar_test  # noqa: E402

MISMATCH_FACTOR = 1.5

# (label, run file relative to results root, kind, [first arm, second arm])
# kind "chain": per_sample records with "correct"; "fanin": records with "em".
COMPARISONS = [
    ("Qwen2.5 fan-in  real vs mismatched",     "recursive_poc_check/run_20261009_125426/transcripts.json", "fanin", ["kv", "kv_audit_mismatched"]),
    ("Qwen2.5 chain   dropped vs mismatched",  "run_20261009_113254/experiment_results.json",              "chain", ["A_audit_dropped", "A_audit_mismatched"]),
    ("Mistral chain   real vs mismatched",     "run_20261011_141020/experiment_results.json",              "chain", ["A", "A_audit_mismatched"]),
    ("Qwen2.5 chain   real vs mismatched",     "run_20261009_113254/experiment_results.json",              "chain", ["A", "A_audit_mismatched"]),
    ("Qwen2.5 fan-in  dropped vs mismatched",  "recursive_poc_check/run_20261009_125426/transcripts.json", "fanin", ["kv_audit_dropped", "kv_audit_mismatched"]),
    ("Mistral chain   dropped vs mismatched",  "run_20261011_141020/experiment_results.json",              "chain", ["A_audit_dropped", "A_audit_mismatched"]),
    ("Qwen3-8B chain  real vs mismatched",     "run_20261011_221317/experiment_results.json",              "chain", ["A", "A_audit_mismatched"]),
    ("Qwen3-8B chain  dropped vs mismatched",  "run_20261011_221317/experiment_results.json",              "chain", ["A_audit_dropped", "A_audit_mismatched"]),
]

# Paper appendix (main_v9.tex): label -> (unadjusted, Holm-adjusted)
PAPER = {
    "Qwen2.5 fan-in  real vs mismatched":    (3.0e-8, 2.4e-7),
    "Qwen2.5 chain   dropped vs mismatched": (6.9e-8, 4.8e-7),
    "Mistral chain   real vs mismatched":    (1.4e-6, 8.4e-6),
    "Qwen2.5 chain   real vs mismatched":    (2.5e-5, 1.3e-4),
    "Qwen2.5 fan-in  dropped vs mismatched": (7.6e-5, 3.0e-4),
    "Mistral chain   dropped vs mismatched": (1.9e-4, 5.7e-4),
    "Qwen3-8B chain  real vs mismatched":    (1.0, 1.0),
    "Qwen3-8B chain  dropped vs mismatched": (1.0, 1.0),
}


def holm_adjust(p_values):
    """Holm step-down adjustment. Returns adjusted p-values in the INPUT order.

    Formula (m = number of tests, p sorted ascending as p(1) <= ... <= p(m)):
        p_adj(i) = max over j <= i of min(1, (m - j + 1) * p(j))
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])  # indices, smallest p first
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):  # rank 0 is j = 1
        multiplier = m - rank           # = m - j + 1
        candidate = min(1.0, multiplier * p_values[idx])
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return adjusted


def load_arm(path, kind, arm):
    """Return [{'idx', 'correct'}] for one arm, dropping records with no verdict."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if kind == "chain":
        records = data[arm]["per_sample"]
        key = "correct"
    else:
        records = data["records"][arm]
        key = "em"
    return [{"idx": r["idx"], "correct": bool(r[key])}
            for r in records if r.get(key) is not None and not r.get("skipped")]


def find_root(arg_root):
    candidates = [Path(arg_root)] if arg_root else [REPO / "results", REPO.parent / "LAKV" / "results"]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def fmt_p(p):
    return f"{p:.2g}" if p < 0.001 else f"{p:.4g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--out-dir", default=str(REPO / "results"))
    args = ap.parse_args()

    root = find_root(args.results_root)
    if root is None:
        print("ERROR: no results root found; pass --results-root.")
        return 1
    print(f"results root: {root}\n")

    rows, problems = [], []
    for label, rel, kind, (arm_a, arm_b) in COMPARISONS:
        path = root / rel
        if not path.exists():
            problems.append(f"MISSING run file for '{label}': {path}")
            continue
        res = mcnemar_test(load_arm(path, kind, arm_a), load_arm(path, kind, arm_b))
        n_pairs = res.n_a_only + res.n_b_only + res.n_both_correct + res.n_both_wrong
        rows.append({"comparison": label, "run": rel, "n_pairs": n_pairs,
                     "b": res.n_a_only, "c": res.n_b_only, "p": res.p_value})

    if len(rows) != len(COMPARISONS):
        for msg in problems:
            print(msg)
        print("Holm NOT computed: the family needs all 8 comparisons.")
        return 1

    adjusted = holm_adjust([r["p"] for r in rows])
    for r, adj in zip(rows, adjusted):
        paper_p, paper_adj = PAPER[r["comparison"]]
        ratio = max(r["p"], paper_p) / max(min(r["p"], paper_p), 1e-300)
        r["holm_p"] = adj
        r["paper_p"], r["paper_holm_p"], r["ratio"] = paper_p, paper_adj, ratio
        r["flag"] = "MISMATCH" if ratio > MISMATCH_FACTOR else ""
        if r["flag"]:
            problems.append(f"MISMATCH '{r['comparison']}': computed p={r['p']:.3g} vs paper {paper_p:.3g} (x{ratio:.2f})")

    header = ["comparison", "n_pairs", "b", "c", "p_unadjusted", "p_holm",
              "paper_p_unadjusted", "paper_p_holm", "ratio_vs_paper", "flag", "run_file"]
    table = [[r["comparison"].replace("  ", " "), r["n_pairs"], r["b"], r["c"], f"{r['p']:.3g}", f"{r['holm_p']:.3g}",
              f"{r['paper_p']:.3g}", f"{r['paper_holm_p']:.3g}", f"{r['ratio']:.2f}", r["flag"], r["run"]]
             for r in rows]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "holm_primary_family.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)

    lines = [
        "# Holm-adjusted primary family (8 comparisons)", "",
        "b = questions only the FIRST-named arm answered correctly, c = only the second. "
        "Exact two-sided McNemar (lakv/stats.py), Holm over 8 tests.", "",
        "| " + " | ".join(header[:-1]) + " |", "|" + "---|" * (len(header) - 1),
    ]
    lines += ["| " + " | ".join(str(x) for x in row[:-1]) + " |" for row in table]
    lines += ["", "Run files (relative to the results root):", ""]
    lines += [f"- {row[0]}: `{row[-1]}`" for row in table]
    lines += ["", "Comparison with the paper: " + ("all unadjusted p-values within a factor of %.1f." % MISMATCH_FACTOR
              if not problems else "PROBLEMS - " + "; ".join(problems))]
    (out / "holm_primary_family.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{'comparison':40s} {'n':>4s} {'b':>3s} {'c':>3s} {'p':>9s} {'Holm p':>9s} | {'paper p':>9s} {'paper Holm':>10s}")
    for r in rows:
        print(f"{r['comparison']:40s} {r['n_pairs']:4d} {r['b']:3d} {r['c']:3d} {r['p']:9.3g} {r['holm_p']:9.3g} | "
              f"{r['paper_p']:9.3g} {r['paper_holm_p']:10.3g} {r['flag']}")
    print()
    if problems:
        for msg in problems:
            print(msg)
    else:
        print(f"All 8 unadjusted p-values are within a factor of {MISMATCH_FACTOR} of the paper's.")
    print(f"\nwrote {out / 'holm_primary_family.csv'}\nwrote {out / 'holm_primary_family.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
