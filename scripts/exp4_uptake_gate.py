"""Smoke gate for Experiment 4 on a new model (RESULTS_LOG R-119). CPU only, reads logs/run_condition.

  python scripts/exp4_uptake_gate.py rc_qwen3_caps_n200 [--n 10] [--min 1]

Did the sender-only system suffix take effect at all? Over the first n questions of the cache arm, count the questions where the
sender (agent 0) OR the first reader (agent 1) follows the suffix, by the same detectors as analyze_exp4.py. At least --min such
questions passes. Mistral failed this in R-116 (caps 0 of 200 at every agent, marker 9% at the sender and 0% at the Verifier),
which made its null uninformative; this gate is meant to catch that before the full cell is run.

Why not "the sender obeys": the suffix is addressed to later readers, and on Qwen2.5 the sender follows `caps` in only 3.5% of
questions while the Verifier follows it in 17.1% through the cache. A sender-only gate would have rejected the one positive.
It also reports whether the registered clean subset is likely to be empty (sender follows on 90% or more of the questions).
Exit status 0 = pass, 1 = fail (the queue skips the cell), 2 = could not read enough rows.
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lakv.novelty_arms import follows_conflict  # noqa: E402


def uptake(rows: list, kind: str) -> dict:
    """Counts over scored cache-arm rows. A row without outputs for agent 0 and 1 is not counted."""
    scored = [r for r in rows if r.get("skip_reason") is None and len(r.get("agents", [])) >= 2]
    sender = [follows_conflict(kind, r["agents"][0]["output"]) for r in scored]
    reader = [follows_conflict(kind, r["agents"][1]["output"]) for r in scored]
    either = [a or b for a, b in zip(sender, reader)]
    return {"n": len(scored), "sender": sum(sender), "verifier": sum(reader), "either": sum(either),
            "clean_subset_likely_empty": bool(scored) and sum(sender) >= 0.9 * len(scored)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--min", type=int, default=1, dest="minimum")
    ap.add_argument("--log_root", default=str(ROOT / "logs" / "run_condition"))
    args = ap.parse_args()
    import verify_exp3to6 as v
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))
    cell = {c["id"]: c for c in matrix["cells"]}[args.cell]
    kind = cell["overrides"]["sender_system"]
    first = cell["qid_range"][0] if "qid_range" in cell else cell.get("offset", 0)
    rows = v.rows_for(cell, "real", Path(args.log_root), range(first, first + args.n))
    result = uptake(rows, kind)
    print(f"{args.cell} ({kind}): {result['n']} cache-arm rows; sender follows {result['sender']}, Verifier follows "
          f"{result['verifier']}, either {result['either']}")
    if result["n"] < args.n:
        print(f"FAIL: only {result['n']} of {args.n} rows were readable")
        raise SystemExit(2)
    if result["clean_subset_likely_empty"]:
        print("note: the sender follows the suffix almost always, so the registered clean subset will be (nearly) empty; the "
              "all-questions analysis is then the one that exists (as for Qwen2.5 marker, R-116)")
    if result["either"] >= args.minimum:
        print(f"PASS (at least {args.minimum} of {args.n} questions show the suffix taking effect)")
        raise SystemExit(0)
    print(f"FAIL: the suffix took effect on {result['either']} of {args.n} questions (need {args.minimum}); the full cell would be "
          "uninformative, as Mistral's was")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
