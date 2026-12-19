"""Experiment 1 (RESULTS_LOG R-094): copy the saved real-arm fan-in children of questions 0-199 into this worktree's log, so the
replay cells x1_* can rebuild them. CPU only, no model.

  python scripts/import_exp1_children.py --dry_run    say what would be imported, change nothing
  python scripts/import_exp1_children.py              import (idempotent: a question already in the destination is kept)

K = 2 and K = 4 have all of questions 0-199 in LAKV_wt\\acl-main-upgrades. K = 3 has only 0-99 there; questions 100-199 come from
the x1_real_k3_* cells (run them after this script, before x1_*_k3_n200). Every imported row must be a scored `fanin_cache_real`
row whose params match the cell's settings. The destination log is backed up first. Reuses scripts/import_saved_children.py.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from import_saved_children import BACKUP_ROOT, ROOT, WT, check_row, read_rows  # noqa: E402

SOURCE = "acl-main-upgrades"
Q25 = ("Qwen2.5-7B-Instruct_0311af", "explicit_tok448",
       {"model": "Qwen/Qwen2.5-7B-Instruct", "prompt_template": "v2_neutral_c", "max_new_tokens": 448})
Q3 = ("Qwen3-8B_a82fd5", "tok128",
      {"model": "Qwen/Qwen3-8B", "prompt_template": "v2_neutral_b", "max_new_tokens": 128})
# (model folder, tag, params, K, questions available in the source)
IMPORTS = []
for folder, tag, params in (Q25, Q3):
    # x1_* uses questions 0-199; the full ranges (K=2: 0-299, K=4: 0-399) are what the R-081 cells' log check expects
    # (tests/test_r081_ctm.py fails on a log that holds only part of them)
    IMPORTS.append((folder, tag, params, 2, range(0, 300)))
    IMPORTS.append((folder, tag, params, 3, range(0, 100)))
    IMPORTS.append((folder, tag, params, 4, range(0, 400)))


def log_name(tag, k):
    return f"hotpotqa_fanin_cache_real_b1_{tag}{'' if k == 2 else f'_k{k}'}_seed0.jsonl"


def plan(source: Path, dest: Path, qids, params, k):
    src = {r["qid"]: r for r in read_rows(source)}      # the last row of a qid wins, as in read_log
    have = {r["qid"] for r in read_rows(dest)}
    expected = dict(params, **({} if k == 2 else {"n_children": k}))
    add, present, problems = [], [], []
    for qid in qids:
        if qid in have:
            present.append(qid)
        elif qid not in src:
            problems.append(f"qid {qid}: not in {source}")
        elif (reason := check_row(src[qid], expected, k)):
            problems.append(f"qid {qid}: {reason}")
        else:
            add.append(src[qid])
    return add, present, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args(argv)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    failed = False
    for folder, tag, params, k, qids in IMPORTS:
        name = log_name(tag, k)
        source = WT / SOURCE / "logs" / "run_condition" / folder / name
        dest = ROOT / "logs" / "run_condition" / folder / name
        add, present, problems = plan(source, dest, qids, params, k)
        print(f"{folder}/{name}  K={k}: import {len(add)}, already present {len(present)}, problems {len(problems)}")
        for p in problems[:5]:
            print(f"    PROBLEM {p}")
        failed |= bool(problems)
        if problems or args.dry_run or not add:
            continue
        if dest.exists():
            backup = BACKUP_ROOT / f"import_exp1_{stamp}" / folder / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, backup)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "a", encoding="utf-8") as f:
            for row in add:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  appended {len(add)} row(s) to {dest}")
    print("FAIL" if failed else ("DRY RUN OK" if args.dry_run else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
