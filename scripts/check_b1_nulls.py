"""Which questions are unscored in the wrong and wrong_text arms of a content-matched (b1_*) cell, and why? Read only, no model.

  python scripts/check_b1_nulls.py --cell b1_qwen25_2wiki
  python scripts/check_b1_nulls.py --cell b1_qwen25

scripts/check_wrong_nulls.py reads the logs of the CHAIN cell's wrong arm. A b1 cell has its own logs (file names end in
`_b1_seed0`), so this script reads those. The matrix rows (results/matrix/<cell>/<arm>.jsonl) give the null ids; the full
logs give skip_reason and the donor search that failed (lakv/b1.py, DonorUnavailable; tolerance 5 % of the cache length).
"""
import argparse
import json
import os

MATRIX_RESULTS = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix"
LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition\Qwen2.5-7B-Instruct_0311af"
LOG_PREFIX = {"hotpot": "hotpotqa", "2wiki": "2wikimultihopqa"}
LOG_SUFFIX = {"wrong": "A_nopass_audit_length_matched_b1_explicit_tok448_b1_seed0.jsonl",
              "wrong_text": "A_nopass_text_audit_length_matched_b1_explicit_tok448_b1_seed0.jsonl"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default="b1_qwen25_2wiki")
    args = parser.parse_args()
    prefix = LOG_PREFIX["2wiki" if "2wiki" in args.cell else "hotpot"]
    null_ids = {}
    for arm in ("wrong", "wrong_text"):
        rows = read_jsonl(os.path.join(MATRIX_RESULTS, args.cell, arm + ".jsonl"))
        null_ids[arm] = sorted(r["qid"] for r in rows if r["correct"] is None)
        log = {int(r["qid"]): r for r in read_jsonl(os.path.join(LOG_DIR, f"{prefix}_{LOG_SUFFIX[arm]}"))}
        print(f"\n{arm}: {len(rows)} matrix rows, {len(null_ids[arm])} with correct = null: {null_ids[arm]}")
        for qid in null_ids[arm]:
            entry = log[qid]
            record = (entry.get("skip_log") or {}).get("record", {})
            for hop, info in record.items():
                print(f"  qid {qid:>3}  hop {hop}: target_cache_len={info['target_cache_len']}  "
                      f"target_text_len={info['target_text_len']}  pool_size={info['pool_size']}  "
                      f"donors within {info['tolerance']:.0%}: {info['n_eligible']}")
            print(f"           skip_reason={entry['skip_reason']!r}")
    print(f"\nsame ids missing from both arms: {null_ids['wrong'] == null_ids['wrong_text']}")
    real = read_jsonl(os.path.join(MATRIX_RESULTS, args.cell, "real.jsonl"))
    print(f"real arm: {sum(r['correct'] is None for r in real)} null rows of {len(real)}")


if __name__ == "__main__":
    main()
