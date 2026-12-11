"""Analysis of Wave A (docs/reassessment/RESULTS_LOG.md R-064). Reads finished cells; loads no model.

  python scripts/analyze_wave_a.py select                 # stage 1: apply the pre-registered rule, write results/wave_a/selected_p.json
  python scripts/analyze_wave_a.py confirm                # stage 2, K=4: primary, key secondaries, specificity, Qwen3-8B check
  python scripts/analyze_wave_a.py k3                     # K=3 at the selected p (descriptive)

The tests and their roles are fixed in R-064; this script only computes them.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.acl_io import outcomes  # noqa: E402
from lakv.acl_stats import compare_paired, holm  # noqa: E402

PERCENTS = (10, 20, 30)
DEV_CELL = "wavea_dev_k4_qwen25"
DEV_N = 100
CONFIRM_N = 300
MODELS = (("qwen25", "Qwen2.5-7B (primary model)"), ("qwen3_8b", "Qwen3-8B (secondary cross-model check)"))


def selected_path(root):
    return Path(root) / "results" / "wave_a" / "selected_p.json"


def accuracy(data):
    scored = [v for v in data.values() if v is not None]
    return sum(scored) / len(scored)


def choose_p(accuracies):
    """R-064: the p with the highest right_aligned accuracy; a tie goes to the smaller p. accuracies is {p: accuracy}."""
    return min(accuracies, key=lambda p: (-round(accuracies[p], 10), p))


def load_cell(root, cell, arms, n):
    """{arm: outcomes}, refusing a cell that is not complete (the selection and the tests need every question)."""
    data = {arm: outcomes(root, cell, arm) for arm in arms}
    short = {arm: 0 if v is None else len(v) for arm, v in data.items() if v is None or len(v) != n}
    if short:
        raise SystemExit(f"{cell} is not complete (rows per arm, want {n}): {short}")
    return data


def select(args):
    arms = ["merge_concat", "merge_right_aligned"]
    arms += [f"merge_pruned{p}_{s}" for p in PERCENTS for s in ("concat", "right_aligned")]
    data = load_cell(args.root, DEV_CELL, arms, DEV_N)
    print(f"stage 1 (selection only, not evidence): {DEV_CELL}")
    for arm in arms:
        print(f"  {arm:<34} {100 * accuracy(data[arm]):5.1f}%")
    accs = {p: accuracy(data[f"merge_pruned{p}_right_aligned"]) for p in PERCENTS}
    chosen = choose_p(accs)
    print(f"selected p = {chosen}% (highest pruned right_aligned accuracy, tie to the smaller p)")
    out = selected_path(args.root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"p": chosen, "accuracy_by_p": accs, "cell": DEV_CELL}, indent=2), encoding="utf-8")
    print(f"written to {out}")


def read_p(args):
    if args.p:
        return args.p
    path = selected_path(args.root)
    if not path.exists():
        raise SystemExit(f"no {path}: run `select` first")
    return json.loads(path.read_text(encoding="utf-8"))["p"]


def contrasts(p):
    """(role, name, arm A, arm B). The difference is A - B."""
    pruned_ra, pruned_cc = f"merge_pruned{p}_right_aligned", f"merge_pruned{p}_concat"
    return [("PRIMARY", "pruned vs full right_aligned", pruned_ra, "merge_right_aligned"),
            ("key secondary", "S1 pruned concat vs pruned right_aligned", pruned_cc, pruned_ra),
            ("key secondary", "S2 pruned concat vs full concat", pruned_cc, "merge_concat"),
            ("specificity", "pruned vs random right_aligned", pruned_ra, f"merge_random{p}_right_aligned"),
            ("descriptive", "pruned right_aligned vs text", pruned_ra, "real@text"),
            ("descriptive", "pruned right_aligned vs none", pruned_ra, "none"),
            ("descriptive", "full right_aligned vs text (headroom)", "merge_right_aligned", "real@text")]


def report(args, cell, n, label, p, confirmatory):
    arms = ["real", "merge_concat", "merge_right_aligned", f"merge_pruned{p}_concat", f"merge_pruned{p}_right_aligned",
            f"merge_random{p}_right_aligned", "real@text", "none"]
    data = load_cell(args.root, cell, arms, n)
    print("=" * 110)
    print(f"{label}: {cell}, p = {p}%")
    print("=" * 110)
    for arm in arms:
        print(f"  {arm:<34} {100 * accuracy(data[arm]):5.1f}%")
    family = {}
    for role, name, a, b in contrasts(p):
        c = compare_paired(data[a], data[b], seed=args.seed)
        tag = role if confirmatory else "descriptive"
        print(f"\n  [{tag}] {name}:\n     " + c.line("A", "B"))
        if confirmatory and role == "key secondary":
            family[name] = c.p_mcnemar
    if family:
        print("\n  key secondaries, Holm-adjusted: " + ", ".join(f"{k}: {v:.4f}" for k, v in holm(family).items()))


def confirm(args):
    p = read_p(args)
    for key, label in MODELS:
        cell = f"wavea_confirm_p{p}_k4_{key}"
        if outcomes(args.root, cell, "none") is None:
            print(f"{label}: {cell} has not finished")
            continue
        report(args, cell, CONFIRM_N, label, p, confirmatory=key == "qwen25")


def k3(args):
    p = read_p(args)
    for key, label in MODELS:
        cell = f"wavea_k3_p{p}_{key}"
        if outcomes(args.root, cell, "none") is None:
            print(f"{label}: {cell} has not finished")
            continue
        report(args, cell, 100, f"{label}, K = 3", p, confirmatory=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["select", "confirm", "k3"])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--p", type=int, choices=PERCENTS, help="override the selected p (confirm, k3)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    {"select": select, "confirm": confirm, "k3": k3}[args.what](args)


if __name__ == "__main__":
    main()
