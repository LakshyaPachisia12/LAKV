"""Compare two run directories arm by arm, paired by question index, with exact McNemar (CPU only, read-only).

  python scripts/compare_runs.py results/<old run dir> results/<new run dir>
  python scripts/compare_runs.py OLD NEW --arms real none --output compare.json

Arms: real = A_nopass, none = A_nopass_audit_dropped, wrong = A_nopass_audit_length_matched. A directory that has only
experiment_results.partial.json is a run that has not finished and is refused (use --allow_partial to override).
Nothing is written into either run directory; --output writes one JSON file wherever you point it.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.compare_runs import ALL_ARMS, CHAIN_ARMS, RLM_ARMS, compare_runs, detect_layout, format_report, load_results  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old_dir", type=Path, help="run directory of the saved run (for example the penalty-1.05 run)")
    parser.add_argument("new_dir", type=Path, help="run directory of the new run (for example the penalty-1.0 run)")
    parser.add_argument("--arms", nargs="+", default=["real", "none", "wrong"], choices=ALL_ARMS,
                        help="chain: real none wrong zeroed random filler_a filler_b; RLM: real=kv none=kv_audit_dropped "
                             "wrong=kv_audit_length_matched zeroed random mismatched text")
    parser.add_argument("--layout", choices=["auto", "chain", "rlm"], default="auto",
                        help="chain: experiment_results.json (A_nopass ...); rlm: transcripts.json of "
                             "scripts/rlm_repl_kv_check.py (kv, kv_audit_dropped, kv_audit_length_matched ...). "
                             "auto looks at the files in the old directory.")
    parser.add_argument("--allow_partial", action="store_true",
                        help="read experiment_results.partial.json when the run has no final file")
    parser.add_argument("--output", type=Path, default=None, help="also write the report as JSON to this file")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    layout = detect_layout(args.old_dir) if args.layout == "auto" else args.layout
    arms = args.arms
    arm_configs = RLM_ARMS if layout == "rlm" else CHAIN_ARMS
    unknown = [arm for arm in arms if arm not in arm_configs]
    if unknown:
        raise SystemExit(f"arms {unknown} do not exist in a {layout} run; they are {list(arm_configs)}")
    old_results = load_results(args.old_dir, args.allow_partial)
    new_results = load_results(args.new_dir, args.allow_partial)
    report = compare_runs(old_results, new_results, arms, arm_configs)
    print(format_report(report, str(args.old_dir), str(args.new_dir)))
    if args.output is not None:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump({"old": str(args.old_dir), "new": str(args.new_dir), "arms": report}, handle, indent=2)
        print(f"\nwritten: {args.output}")


if __name__ == "__main__":
    main()
