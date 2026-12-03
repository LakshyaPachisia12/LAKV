"""Why is fan-in cache (35.3) far below fan-in text (48.7)? Read only, no model.

  python scripts/check_fanin_gap.py                 # the table by where the gold string is, and the refusal counts
  python scripts/check_fanin_gap.py --examples 10   # also print 10 of the questions real@text gets right and real gets wrong

Groups the 300 questions by which child wrote the gold answer string in its own output (child 0 only, child 1 only,
both, neither; yes/no questions apart) and prints the accuracy of every fan-in arm in each group. Children are the same
in the cache and text arms (same prompts, greedy), so the groups are the same for every arm. Reads the full
per-question logs of logs/run_condition (utf-8).
"""
import argparse
import json
import os
import re

LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition\Qwen2.5-7B-Instruct_0311af"
TAG = "b1_explicit_tok448_seed0"
ARMS = ["cache_none", "cache_real", "cache_one_child_none_c0", "cache_one_child_none_c1", "cache_reverse_merge",
        "cache_shift_control", "cache_wrong", "text_real"]
GROUPS = ["c0only", "c1only", "both", "neither", "yesno"]
REFUSAL = re.compile(r"none of the|no direct information|does not (contain|provide|mention)|do not (contain|provide|mention)"
                     r"|not (provided|mentioned|specified)|cannot|no information|not explicitly|answer is:\s*none", re.I)


def load(arm):
    path = os.path.join(LOG_DIR, f"hotpotqa_fanin_{arm}_{TAG}.jsonl")
    with open(path, encoding="utf-8") as handle:
        return {int(r["qid"]): r for r in map(json.loads, handle) if int(r["qid"]) < 300}


def norm(text):
    return re.sub(r"[^a-z0-9 ]", "", (text or "").lower()).strip()


def group_of(row):
    gold = norm(row["gold"])
    if gold in ("yes", "no"):
        return "yesno"
    in0, in1 = gold in norm(row["agents"][0]["output"]), gold in norm(row["agents"][1]["output"])
    if in0 and in1:
        return "both"
    return "c0only" if in0 else "c1only" if in1 else "neither"


def accuracy(rows, qids):
    scored = [q for q in qids if q in rows and rows[q]["score"] is not None]
    return (100 * sum(rows[q]["score"] for q in scored) / len(scored)) if scored else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=int, default=0)
    args = parser.parse_args()
    rows = {arm: load(arm) for arm in ARMS}
    real, text, none = rows["cache_real"], rows["text_real"], rows["cache_none"]
    groups = {name: [q for q in sorted(real) if group_of(real[q]) == name] for name in GROUPS}
    print("children identical in the cache and text arms:",
          sum(1 for q in real if all(real[q]["agents"][i]["output"] == text[q]["agents"][i]["output"] for i in (0, 1))), "of 300\n")
    print("accuracy % by where the gold string is written (n of the group; arms with fewer rows use only their questions)")
    print(f"{'arm':26}" + "".join(f"{g + ' ' + str(len(groups[g])):>14}" for g in GROUPS) + f"{'all':>8}")
    for arm in ARMS:
        cells = "".join(f"{accuracy(rows[arm], groups[g]):14.0f}" for g in GROUPS)
        print(f"{arm:26}{cells}{accuracy(rows[arm], sorted(real)):8.1f}")
    print("\naggregator answers that refuse or say None (of 300):",
          {name: sum(1 for q in arm if REFUSAL.search(arm[q]["agents"][2]["output"] or "")) for name, arm in
           (("real", real), ("text", text), ("none", none))})
    failures = [q for q in sorted(real) if text[q]["score"] == 1 and real[q]["score"] == 0]
    refusals = sum(1 for q in failures if REFUSAL.search(real[q]["agents"][2]["output"] or ""))
    print(f"\nreal@text right and real wrong: {len(failures)} questions; refusal-type real answers {refusals}; "
          f"gold only in child 0: {sum(1 for q in failures if group_of(real[q]) == 'c0only')}, only in child 1: "
          f"{sum(1 for q in failures if group_of(real[q]) == 'c1only')}, both: "
          f"{sum(1 for q in failures if group_of(real[q]) == 'both')}; garbled (CJK or repeated characters): "
          f"{sum(1 for q in failures if re.search(r'[一-鿿]|(.)\1{6,}', real[q]['agents'][2]['output']))}")
    for q in failures[:args.examples]:
        print(f"\n== qid {q}  [{group_of(real[q])}]  Q: {real[q]['question']}\n   GOLD: {real[q]['gold']}")
        print(f"   cache: {real[q]['agents'][2]['output'][:160]!r}\n   text:  {text[q]['agents'][2]['output'][:160]!r}"
              f"\n   none:  {none[q]['agents'][2]['output'][:100]!r}")
        for i in (0, 1):
            print(f"   child {i}: {real[q]['agents'][i]['output'][:330]!r}")


if __name__ == "__main__":
    main()
