"""Results of the January 2027 controls (cells janctl_hidden_qwen25 and janctl_visible_qwen25). CPU only.

  python scripts/analyze_janctl.py <folder that holds results/matrix>

Predictions, written before the full runs:
  P1. The real cache helps less when the receivers can see the passages: (real - none, hidden) - (real - none, visible) > 0,
      with a 95% paired bootstrap interval above 0.
  P2. A same-length neutral filler scores like no cache: the 90% interval of none_filler - none lies inside +-5 points.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.stats import bootstrap_diff_ci, exact_mcnemar_p, paired_counts  # noqa: E402

LIMIT_KEYS = ("hit_limit_agent0", "hit_limit_agent1", "hit_limit_agent2")


def load_arm(root, cell, arm):
    """{question id: 1 or 0} for one arm. Prints its accuracy and token-limit hits."""
    path = Path(root) / "results" / "matrix" / cell / f"{arm}.jsonl"
    outcomes = {}
    limit_hits = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["correct"] is not None:
                outcomes[row["qid"]] = row["correct"]
            if any(row.get(key) for key in LIMIT_KEYS):
                limit_hits += 1
    accuracy = 100 * sum(outcomes.values()) / len(outcomes)
    print(f"{cell:<24}{arm:<12} n={len(outcomes)}  EM={accuracy:.1f}  limit hits={limit_hits}")
    return outcomes


def compare(name, first, second, alpha=0.05):
    counts = paired_counts(first, second)
    p_value = exact_mcnemar_p(counts["a_only"], counts["b_only"])
    ci = bootstrap_diff_ci(first, second, alpha=alpha)
    print(f"\n{name}  (n={counts['n']})")
    print(f"  first only {counts['a_only']}, second only {counts['b_only']}, exact McNemar p={p_value:.4g}")
    print(f"  difference and {100 - 100 * alpha:.0f}% interval: {ci}")


def interaction(real_hidden, none_hidden, real_visible, none_visible, n_boot=10000):
    """(real - none, hidden) - (real - none, visible), resampling questions."""
    shared = sorted(set(real_hidden) & set(none_hidden) & set(real_visible) & set(none_visible))
    values = []
    for qid in shared:
        gain_hidden = real_hidden[qid] - none_hidden[qid]
        gain_visible = real_visible[qid] - none_visible[qid]
        values.append(gain_hidden - gain_visible)
    rng = random.Random(0)
    means = []
    for _ in range(n_boot):
        draw = rng.choices(values, k=len(values))
        means.append(100 * sum(draw) / len(draw))
    means.sort()
    low = means[int(0.025 * n_boot)]
    high = means[int(0.975 * n_boot) - 1]
    estimate = 100 * sum(values) / len(values)
    print(f"\nP1 interaction (n={len(shared)}): {estimate:+.1f} points, 95% interval [{low:+.1f}, {high:+.1f}]")
    print("  prediction", "MET" if low > 0 else "NOT MET")


def main():
    root = sys.argv[1]
    real_hidden = load_arm(root, "janctl_hidden_qwen25", "real")
    none_hidden = load_arm(root, "janctl_hidden_qwen25", "none")
    filler = load_arm(root, "janctl_hidden_qwen25", "none_filler")
    real_visible = load_arm(root, "janctl_visible_qwen25", "real")
    none_visible = load_arm(root, "janctl_visible_qwen25", "none")

    compare("real vs none, passages hidden", real_hidden, none_hidden)
    compare("real vs none, passages visible", real_visible, none_visible)
    interaction(real_hidden, none_hidden, real_visible, none_visible)
    compare("P2: none_filler vs none (inside +-5 = equivalent)", filler, none_hidden, alpha=0.10)
    compare("real vs none_filler", real_hidden, filler)


if __name__ == "__main__":
    main()
