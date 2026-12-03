"""Are the cache arm and the text arm of the content-matched B1 cell really different runs? Read only, no model.

  python scripts/check_b1_channels.py
  python scripts/check_b1_channels.py --cell b1_qwen25

Compares wrong with wrong_text and real with real_text, row by row by qid:
  1. the matrix rows (results/matrix/<cell>/*.jsonl): byte-identical lines, same `correct`, `correct` differs
  2. the full per-question logs (logs/run_condition/...): predicted answer, each agent's prompt, each agent's output,
     the relayed cache length, the donor drawn, and the wall time.
"""
import argparse
import json
import os

from check_null_arms import read_jsonl

MATRIX_RESULTS = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix"
LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition\Qwen2.5-7B-Instruct_0311af"
# log file of each arm of the content-matched HotpotQA cell (protocol v2, b1_explicit, 448 tokens, seed 0)
LOG_FILES = {
    "real": "hotpotqa_A_nopass_b1_explicit_tok448_b1_seed0.jsonl",
    "real_text": "hotpotqa_A_nopass_text_b1_explicit_tok448_b1_seed0.jsonl",
    "wrong": "hotpotqa_A_nopass_audit_length_matched_b1_explicit_tok448_b1_seed0.jsonl",
    "wrong_text": "hotpotqa_A_nopass_text_audit_length_matched_b1_explicit_tok448_b1_seed0.jsonl",
}


def raw_lines(path):
    with open(path, encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle if line.strip()]


def compare_matrix_rows(cell_dir, cache_arm, text_arm):
    cache_lines = raw_lines(os.path.join(cell_dir, cache_arm + ".jsonl"))
    text_lines = raw_lines(os.path.join(cell_dir, text_arm + ".jsonl"))
    cache = {json.loads(line)["qid"]: (line, json.loads(line)) for line in cache_lines}
    text = {json.loads(line)["qid"]: (line, json.loads(line)) for line in text_lines}
    qids = sorted(set(cache) & set(text))
    identical_lines = sum(1 for q in qids if cache[q][0] == text[q][0])
    same_outcome = sum(1 for q in qids if cache[q][1]["correct"] == text[q][1]["correct"])
    both_null = sum(1 for q in qids if cache[q][1]["correct"] is None and text[q][1]["correct"] is None)
    differ = [q for q in qids if cache[q][1]["correct"] != text[q][1]["correct"]]
    cache_only = sum(1 for q in differ if cache[q][1]["correct"] == 1)
    text_only = sum(1 for q in differ if text[q][1]["correct"] == 1)
    print(f"  matrix rows: {cache_arm} {len(cache)}, {text_arm} {len(text)}, qids in both {len(qids)}")
    print(f"    byte-identical lines          {identical_lines}")
    print(f"    same `correct` (incl. null)   {same_outcome}   (both null: {both_null})")
    print(f"    `correct` differs             {len(differ)}   (only {cache_arm} right: {cache_only}, only {text_arm} right: {text_only})")
    return qids


def compare_logs(cache_arm, text_arm, qids):
    cache = {int(r["qid"]): r for r in read_jsonl(os.path.join(LOG_DIR, LOG_FILES[cache_arm]))}
    text = {int(r["qid"]): r for r in read_jsonl(os.path.join(LOG_DIR, LOG_FILES[text_arm]))}
    scored = [q for q in qids if cache[q]["skip_reason"] is None and text[q]["skip_reason"] is None]
    print(f"  full logs: {cache_arm} {len(cache)} rows ({cache[qids[0]]['config']}), "
          f"{text_arm} {len(text)} rows ({text[qids[0]]['config']}); {len(scored)} questions scored in both")
    count = lambda test: sum(1 for q in scored if test(cache[q], text[q]))
    print(f"    same predicted answer         {count(lambda a, b: a['predicted'] == b['predicted'])} of {len(scored)}")
    for hop in range(3):
        same_output = count(lambda a, b, h=hop: a["agents"][h]["output"] == b["agents"][h]["output"])
        same_prompt = count(lambda a, b, h=hop: a["agents"][h]["prompt_ids"] == b["agents"][h]["prompt_ids"])
        print(f"    agent {hop}: same output {same_output}, same prompt ids {same_prompt}")
    cache_len = sum(1 for q in scored if any(cache[q]["agents"][h]["relayed_cache_len"] for h in (1, 2)))
    text_len = sum(1 for q in scored if any(text[q]["agents"][h]["relayed_cache_len"] for h in (1, 2)))
    print(f"    questions with a relayed cache > 0 at hop 1 or 2: {cache_arm} {cache_len}, {text_arm} {text_len}")
    print(f"    relay_cache_lens of question {scored[0]}: {cache_arm} {cache[scored[0]]['relay_cache_lens']}, "
          f"{text_arm} {text[scored[0]]['relay_cache_lens']}")
    print(f"    params.relay: {cache_arm} {cache[scored[0]]['params']['relay']}, {text_arm} {text[scored[0]]['params']['relay']}")
    print(f"    mean wall time (s): {cache_arm} {sum(cache[q]['wall_time_s'] for q in scored) / len(scored):.1f}, "
          f"{text_arm} {sum(text[q]['wall_time_s'] for q in scored) / len(scored):.1f}")
    if cache[scored[0]].get("b1_donor"):   # only the wrong arms have a donor
        for hop in ("1", "2"):
            keys = lambda row, h=hop: (row["b1_donor"][h].get("key"), row["b1_donor"][h].get("order"))
            same_donor = count(lambda a, b, k=keys: k(a) == k(b))
            print(f"    same donor at hop {hop} (b1_donor key and pool order): {same_donor}")
    differing = [q for q in scored if cache[q]["predicted"] != text[q]["predicted"]]
    print(f"    the {len(differing)} questions with a different predicted answer (gold | cache arm | text arm | score cache, text):")
    for q in differing[:8]:
        print(f"      qid {q}: {cache[q]['gold']!r} | {cache[q]['predicted']!r} | {text[q]['predicted']!r} | "
              f"{cache[q]['score']}, {text[q]['score']}")
    n_correct = sum(1 for q in scored if cache[q]["score"] == 1)
    both_same = sum(1 for q in scored if cache[q]["score"] == 1 and cache[q]["predicted"] == text[q]["predicted"])
    print(f"    correct in the cache arm: {n_correct}; of those the text arm gave the identical predicted string: {both_same}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default="b1_qwen25")
    args = parser.parse_args()
    cell_dir = os.path.join(MATRIX_RESULTS, args.cell)
    for cache_arm, text_arm in (("wrong", "wrong_text"), ("real", "real_text")):
        print(f"\n== {cache_arm} (cache relay) against {text_arm} (text relay) ==")
        qids = compare_matrix_rows(cell_dir, cache_arm, text_arm)
        compare_logs(cache_arm, text_arm, qids)


if __name__ == "__main__":
    main()
