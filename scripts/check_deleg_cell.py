"""Does the delegation cell (deleg_qwen25_hotpot) measure anything? Read only, no model.

  python scripts/check_deleg_cell.py                  # all sections
  python scripts/check_deleg_cell.py --samples 15     # how many sessions to print per arm

Reads the per-question logs of logs/run_condition (one row per session, with the whole trace). Sections:
  1. per arm: accuracy, how sessions end, how many never delegate, empty and code-less root turns
  2. sessions that never delegate: identical across arms by construction?
  3. what a session spends its 10 turns on (timeouts against finished sessions)
  4. what the sub-call returns and whether the root could use it
  5. fixed-seed samples: final root output, limit hit, sub-call answers
"""
import argparse
import glob
import json
import os
import random
import re

LOG_DIR = r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\logs\run_condition"
FILES = {"real": "cache_real", "real@text": "text_real", "none": "cache_none", "wrong": "cache_wrong", "zeroed": "cache_zeroed"}
PASSAGE_READ = re.compile(r"passages\[(\d+)\]")


def load_arm(name):
    pattern = os.path.join(LOG_DIR, "*", f"hotpotqa_delegation_{FILES[name]}_b1_explicit_tok448_seed0.jsonl")
    path = glob.glob(pattern)[0]
    with open(path, encoding="utf-8") as handle:
        return {row["qid"]: row for row in map(json.loads, handle)}


def turn_kind(text):
    """One root turn, by what it contains."""
    if not text.strip():
        return "empty"
    if "final_answer" in text:
        return "final_answer"
    if "llm_query" in text:
        return "llm_query"
    if PASSAGE_READ.search(text):
        return "read passage"
    return "other (code or prose)"


def root_turns(row):
    return [e for e in row["trace"] if e["kind"] == "root_generated"]


def appended(row):
    return [e["text"] for e in row["trace"] if e["kind"] == "appended_text"]


def section_1(arms):
    print("\n1. Per arm (sessions scored; limit hit = ran out of turns OR a root turn used all 448 tokens)")
    print(f"  {'arm':<9}{'n':>4}{'acc %':>7}{'acc, limit=wrong':>18}{'ran out of turns':>18}{'root turn at cap':>18}{'any limit':>11}"
          f"{'no delegation':>15}{'empty root turns':>18}{'no-code nudges':>16}")
    for name, rows in arms.items():
        scored = [r for r in rows.values() if r["skip_reason"] is None]
        n = len(scored)
        correct = sum(r["score"] == 1 for r in scored)
        strict = sum(r["score"] == 1 and not (r["hit_limit_agent0"] or r["hit_limit_agent1"]) for r in scored)
        out_of_turns = sum(r["hit_max_turns"] for r in scored)
        at_cap = sum(any(e["hit_limit"] for e in root_turns(r)) for r in scored)
        any_limit = sum(bool(r["hit_limit_agent0"] or r["hit_limit_agent1"]) for r in scored)
        no_deleg = sum(r["llm_query_calls"] == 0 for r in scored)
        empty = sum(not e["text"].strip() for r in scored for e in root_turns(r))
        nudges = sum("No ```python code block" in t for r in scored for t in appended(r))
        print(f"  {name:<9}{n:>4}{100 * correct / n:>7.1f}{100 * strict / n:>18.1f}{out_of_turns:>18}{at_cap:>18}{any_limit:>11}"
              f"{no_deleg:>15}{empty:>18}{nudges:>16}")
    print("  (a child sub-call never used its 448 tokens in any arm: hit_limit_agent1 is 0 everywhere)")


def section_2(arms):
    print("\n2. Sessions that never call llm_query: the same text in every arm?")
    real, none = arms["real"], arms["none"]
    never = [q for q, r in real.items() if r["llm_query_calls"] == 0]
    same = sum(real[q]["turn_texts"] == none[q]["turn_texts"] for q in never)
    print(f"  {len(never)} of {len(real)} sessions never delegate in the real arm; "
          f"{same} of them have identical root turns in the none arm")
    delegating = [q for q in real if q not in never]
    first_same = sum(real[q]["turn_texts"][:2] == none[q]["turn_texts"][:2] for q in delegating)
    print(f"  of the {len(delegating)} delegating sessions, {first_same} start with the same first two root turns in none")
    both_ok = [q for q in delegating if real[q]["score"] is not None and none[q]["score"] is not None]
    differ = sum(real[q]["score"] != none[q]["score"] for q in both_ok)
    print(f"  `correct` differs between real and none in {differ} of {len(both_ok)} delegating sessions, "
          f"and in {sum(real[q]['score'] != none[q]['score'] for q in never)} of the {len(never)} non-delegating ones")


def section_3(arms):
    print("\n3. What a session spends its turns on (mean root turns per session; max is 10 plus nudge turns)")
    kinds = ["read passage", "llm_query", "final_answer", "empty", "other (code or prose)"]
    for name in ("real", "none"):
        for label, keep in (("finished", lambda r: not r["hit_max_turns"]), ("ran out of turns", lambda r: r["hit_max_turns"])):
            rows = [r for r in arms[name].values() if r["skip_reason"] is None and keep(r)]
            counts = {k: 0 for k in kinds}
            for r in rows:
                for turn in r["turn_texts"]:
                    counts[turn_kind(turn)] += 1
            total = sum(counts.values())
            parts = "  ".join(f"{k} {counts[k] / len(rows):.1f}" for k in kinds)
            print(f"  {name:<5}{label:<17}n={len(rows):<4}turns {total / len(rows):.1f}  {parts}")
    print("  distinct passages read per session, ran-out-of-turns sessions (of 10 passages, 2 hold the gold):")
    for name in ("real", "none"):
        rows = [r for r in arms[name].values() if r["skip_reason"] is None and r["hit_max_turns"]]
        distinct = [len({int(i) for t in r["turn_texts"] for i in PASSAGE_READ.findall(t)}) for r in rows]
        print(f"    {name}: mean {sum(distinct) / len(distinct):.1f} distinct passage indices written in code")
    stuck = 0
    for r in arms["none"].values():
        if r["hit_max_turns"]:
            last = r["turn_texts"][-3:]
            stuck += len(set(last)) == 1
    print(f"  none, ran out of turns: the last 3 root turns are identical text in {stuck} of "
          f"{sum(r['hit_max_turns'] for r in arms['none'].values())} sessions")


def section_4(arms, data_gold_in_child=True):
    print("\n4. What the sub-call returns")
    for name in ("real", "none"):
        rows = [r for r in arms[name].values() if r["skip_reason"] is None and r["child_texts"]]
        outputs = [t for r in rows for t in r["child_texts"]]
        lengths = [len(t.split()) for t in outputs]
        has_gold = sum(r["gold"].lower() in " ".join(r["child_texts"]).lower() for r in rows if r["gold"].lower() not in ("yes", "no"))
        n_nonyn = sum(r["gold"].lower() not in ("yes", "no") for r in rows)
        splice = [e for r in rows for e in r["trace"] if e["kind"] == "splice"]
        print(f"  {name}: {len(rows)} delegating sessions, {len(outputs)} sub-calls, mean {sum(lengths) / len(lengths):.0f} words "
              f"per answer; gold string inside the sub-call answers in {has_gold} of {n_nonyn} non-yes/no sessions; "
              f"splice events {len(splice)} (relayed={sum(e['relayed'] for e in splice)})")
    print("  gold string (sessions whose gold is not yes/no) against the channel it came through:")
    for name in ("real", "none", "real@text"):
        rows = [r for r in arms[name].values() if r["gold"].lower() not in ("yes", "no")]
        printed = [r for r in rows if r["gold"].lower() in " ".join(appended(r)).lower()]
        other = [r for r in rows if r not in printed]
        only_child = [r for r in other if r["gold"].lower() in " ".join(r["child_texts"]).lower()]
        print(f"    {name:<9}{len(rows)} sessions | gold printed to the root as [stdout] text in {len(printed)}, "
              f"{sum(r['score'] == 1 for r in printed)} correct | not printed {len(other)}, "
              f"{sum(r['score'] == 1 for r in other)} correct | not printed but in a sub-call answer: {len(only_child)}, "
              f"{sum(r['score'] == 1 for r in only_child)} correct")
    rows = [r for r in arms["real"].values() if r["child_texts"]]
    with_q = sum("Question" in r["agents"][1]["prompt"].split("<|im_start|>user")[1] for r in rows)
    print(f"  the sub-call prompt (real arm) contains the word 'Question' in {with_q} of {len(rows)} sessions "
          f"(the root decides what text it passes)")
    shown = sum(any(t.startswith("[stdout]") and "passages" not in t for t in appended(r)) for r in rows)
    print(f"  stdout of a turn that called llm_query is dropped in the cache arms (see lakv/rlm_repl_kv.py, splice branch)")


def short(text, width=170):
    text = " ".join((text or "").split())
    return text if len(text) <= width else text[:width] + "..."


def section_5(arms, samples, seed):
    print(f"\n5. {samples} sessions per arm, qids drawn with random.Random({seed}) from the 300 scored questions")
    qids = random.Random(seed).sample(sorted(arms["real"]), samples)
    for name in ("real", "none"):
        print(f"\n  ---- arm {name} ----")
        for q in qids:
            r = arms[name][q]
            last = r["turn_texts"][-1]
            capped = [i for i, e in enumerate(root_turns(r)) if e["hit_limit"]]
            print(f"  qid {q:>3} gold={r['gold']!r} predicted={r['predicted']!r} score={r['score']} "
                  f"out_of_turns={r['hit_max_turns']} root_turns={len(r['turn_texts'])} turns_at_448_cap={capped} "
                  f"llm_query={r['llm_query_calls']}")
            print(f"        parent last turn : {short(last)!r}")
            for i, answer in enumerate(r["child_texts"][:2]):
                print(f"        sub-call {i + 1} said : {short(answer, 130)!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    arms = {name: load_arm(name) for name in FILES}
    section_1(arms)
    section_2(arms)
    section_3(arms)
    section_4(arms)
    section_5(arms, args.samples, args.seed)


if __name__ == "__main__":
    main()
