"""Copy real-arm fan-in rows (the saved children) from another worktree's per-question log into this worktree's log, so
the replay cells of R-077 can rebuild those children here. CPU only, no model.

  python scripts/import_saved_children.py --dry_run   say what would be imported, change nothing
  python scripts/import_saved_children.py             import (idempotent: a question already in the destination is kept)

Every imported row must be a scored-or-skipped `fanin_cache_real` row whose params match the destination cell's settings
(model, prompt template, token cap, number of children). The destination log is backed up first to
LAKV_backup\\import_children_<stamp>\\. Replay gate: each R-077 cell also runs merge_concat, which must score exactly as the
source cell's real arm did (checked by scripts/analyze_followups2.py).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WT = ROOT.parent
BACKUP_ROOT = Path(r"C:\Users\Student5\Projects\LAKV_backup")

# (source worktree, model log folder, log file name, qids to import, expected params)
IMPORTS = [
    ("acl-next", "Qwen2.5-7B-Instruct_0311af", "hotpotqa_fanin_cache_real_b1_explicit_tok448_k4_seed0.jsonl",
     range(100, 400), {"model": "Qwen/Qwen2.5-7B-Instruct", "prompt_template": "v2_neutral_c", "max_new_tokens": 448,
                       "n_children": 4}),
    ("acl-batch3", "Mistral-7B-Instruct-v0.3_32191a", "hotpotqa_fanin_cache_real_b1_tok128_k3_seed0.jsonl",
     range(0, 100), {"model": "mistralai/Mistral-7B-Instruct-v0.3", "prompt_template": "v2_neutral_b",
                     "max_new_tokens": 128, "n_children": 3}),
    ("acl-batch3", "Mistral-7B-Instruct-v0.3_32191a", "hotpotqa_fanin_cache_real_b1_tok128_k4_seed0.jsonl",
     range(0, 100), {"model": "mistralai/Mistral-7B-Instruct-v0.3", "prompt_template": "v2_neutral_b",
                     "max_new_tokens": 128, "n_children": 4}),
]


def read_rows(path: Path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_row(row: dict, expected: dict, n_children: int) -> str:
    """Empty string if the row can be imported, else the reason it cannot."""
    if row.get("config") != "fanin_cache_real":
        return f"config {row.get('config')!r}"
    params = row.get("params", {})
    for key, value in expected.items():
        if params.get(key) != value:
            return f"params[{key!r}] = {params.get(key)!r}, want {value!r}"
    if params.get("relay") != "cache" or params.get("arm") != "real":
        return "not the real cache arm"
    if row.get("skip_reason") is None:
        roles = [a.get("role") for a in row.get("agents", [])]
        # a question with fewer passages than n_children runs with fewer children (2 at K = 3/4 happens), as in every log
        if roles[-1:] != ["aggregator"] or not 2 <= roles.count("child") <= n_children or len(roles) != roles.count("child") + 1:
            return f"agent roles {roles}, want 2..{n_children} children then one aggregator"
    return ""


def plan_import(source: Path, dest: Path, qids, expected: dict):
    """(rows to append, qids already present, problems). Raises nothing; problems are returned."""
    src = {r["qid"]: r for r in read_rows(source)}     # the last row of a qid wins, as in read_log
    have = {r["qid"] for r in read_rows(dest)}
    to_add, present, problems = [], [], []
    for qid in qids:
        if qid in have:
            present.append(qid)
            continue
        if qid not in src:
            problems.append(f"qid {qid}: not in {source}")
            continue
        reason = check_row(src[qid], expected, expected["n_children"])
        if reason:
            problems.append(f"qid {qid}: {reason}")
            continue
        to_add.append(src[qid])
    return to_add, present, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args(argv)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    failed = False
    for worktree, folder, name, qids, expected in IMPORTS:
        source = WT / worktree / "logs" / "run_condition" / folder / name
        dest = ROOT / "logs" / "run_condition" / folder / name
        to_add, present, problems = plan_import(source, dest, qids, expected)
        skipped = sum(1 for r in to_add if r.get("skip_reason") is not None)
        print(f"{folder}/{name}\n  from {worktree}: import {len(to_add)} row(s) ({skipped} skipped by the real arm), "
              f"{len(present)} already present, {len(problems)} problem(s)")
        for p in problems[:10]:
            print(f"    PROBLEM {p}")
        if problems:
            failed = True
            continue
        if args.dry_run or not to_add:
            continue
        if dest.exists():
            backup = BACKUP_ROOT / f"import_children_{stamp}" / folder / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, backup)
            print(f"  backed up the destination to {backup}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "a", encoding="utf-8") as f:
            for row in to_add:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  appended {len(to_add)} row(s) to {dest}")
    print("FAIL" if failed else ("DRY RUN OK" if args.dry_run else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
