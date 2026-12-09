"""Copy the saved-children logs the fan-in merge arms replay into this worktree (copy only, never overwrites).

The order-swap cells (p2_fanin_order_*) rebuild each question's two children from the REAL arm's per-question log of the
n=300 cells, which was written in the paper2-fanin worktree. The runner looks for it under this worktree's
logs/run_condition/, under a file name made of the model, the dataset, the arm and the settings. This script works out the
exact name the runner will look for (with the runner's own naming code), finds it in the source worktree, checks that it
has a row for every one of the first N questions, and copies it.

  python scripts/stage_fanin_logs.py            # report only
  python scripts/stage_fanin_logs.py --apply    # copy what is missing

Exit code 1 if a log is missing, incomplete, or already present but different.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))

MODELS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3-8B"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_log_name(model, arm="real", relay="cache"):
    from harness.condition_plan import make_plan
    from harness.condition_runner import condition_log_path
    from hp_common import load_frozen
    settings = {k: v for k, v in load_frozen(model, relay).items() if not k.startswith("_")}
    params = {"model": model, "dataset": "hotpotqa", "layout": "fanin", "relay": relay, "arm": arm, **settings}
    return condition_log_path(make_plan(params), 0, Path("logs") / "run_condition")


def unique_qids(path):
    qids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("skip_reason") is None:
                    qids.add(row["qid"])
    return qids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(ROOT.parent / "paper2-fanin"))
    ap.add_argument("--n", type=int, default=300, help="questions the logs must cover")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    bad = 0
    for model in MODELS:
        rel = expected_log_name(model)
        src, dst = Path(args.source) / rel, ROOT / rel
        print(f"{model}\n  runner looks for: {rel}")
        if not src.exists():
            print(f"  MISSING in source: {src}")
            bad += 1
            continue
        have = unique_qids(src)
        if len(have) < args.n:
            print(f"  INCOMPLETE: {src} has {len(have)} scored questions, need {args.n}")
            bad += 1
            continue
        if dst.exists():
            same = sha(src) == sha(dst)
            print(f"  already staged ({'identical' if same else 'DIFFERENT from source: not touching it'})")
            bad += 0 if same else 1
            continue
        if args.apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            ok = sha(src) == sha(dst)
            print(f"  copied ({len(have)} questions), checksum {'OK' if ok else 'MISMATCH'}")
            bad += 0 if ok else 1
        else:
            print(f"  would copy ({len(have)} questions) from {src}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
