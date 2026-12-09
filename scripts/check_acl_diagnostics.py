"""CPU-only diagnostics on SAVED runs for the ACL-main upgrades. Reads finished result files; loads no model.

  python scripts/check_acl_diagnostics.py                 # both parts
  python scripts/check_acl_diagnostics.py --part fanin
  python scripts/check_acl_diagnostics.py --part fill15

Part 1 (fanin): the n=300 fan-in cells, accuracy of `real`, `merge_right_aligned` and `real@text` split by which child
holds the gold passage(s): child 0 only, child 1 only, or both. Children get the passages round-robin
(lakv/recursive_pipeline.py::split_passages: child 0 = passages 0, 2, 4, ..., child 1 = passages 1, 3, 5, ...). The
gold titles come from HotpotQA's supporting_facts; the split is cross-checked against the children's logged prompts.

Part 2 (fill15): Qwen3-8B `A_nopass_audit_real_fill15` (zero the LAST 15% of the relayed cache) on 2Wiki versus
HotpotQA. Which part of the chain cache are those zeroed tail positions? The cache a receiver gets is
    hop 1 (Verifier):  [hop0 prompt | hop0 generated]
    hop 2 (Finalizer): [hop0 prompt | hop0 generated | hop1 prompt | hop1 generated]
and the hop0 prompt holds the passages (lakv/regions.py). These older runs did not save the per-hop trace, so the
boundaries are rebuilt from the tokenizer and the saved lengths:
    P0  = tokens of the hop-0 chat prompt (exact: the same template, system prompt and question text)
    G0  = L1 - P0                                   (exact by construction; matches tokenized hop text to +-1)
    G1  ~ tokens of the Verifier's saved text       (+-1: EOS handling), P1 = L2 - L1 - G1
Hop 2's split is therefore an estimate good to a token or two, which does not matter for shares of ~250 tokens.

Read-only. Offline (HF_HUB_OFFLINE=1): needs the cached HotpotQA validation set and the Qwen3-8B tokenizer files.
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WT = ROOT.parent                      # .../LAKV_wt
sys.path.insert(0, str(ROOT))

FANIN_CELLS = {
    "Qwen2.5-7B": "p2_fanin_merge_qwen25_n300",
    "Mistral-7B": "p2_fanin_merge_mistral_n300",
    "Qwen3-8B": "p2_fanin_merge_qwen3_8b_n300",
}
FANIN_ARMS = [("real", "real.jsonl"), ("merge_right_aligned", "merge_right_aligned.jsonl"),
              ("real@text", "real_text.jsonl")]
N_CHILDREN = 2
GROUPS = ("child0_only", "child1_only", "both")

FILL15 = {
    "HotpotQA": "matrix-runner/results/v9_q3_mask/run_20261118_115550/experiment_results.json",
    "2Wiki": "matrix-runner/results/v13_s3/run_20261119_180233/experiment_results.json",
}
FILL_CONFIG = "A_nopass_audit_real_fill15"
SEGMENTS = ("passages", "hop0_other", "reasoner_gen", "verifier_prompt", "verifier_gen")


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────

def exact_mcnemar(a_only: int, b_only: int) -> float:
    """Two-sided exact binomial McNemar p (the same test as lakv/stats.py::mcnemar_test)."""
    from scipy.stats import binomtest
    n = a_only + b_only
    return 1.0 if n == 0 else float(binomtest(a_only, n, 0.5).pvalue)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(k, n):
    return f"{100 * k / n:5.1f}" if n else "  n/a"


# ── part 1: fan-in by gold-passage child ─────────────────────────────────────────────────────────────────────────

def load_hotpot_validation():
    from datasets import load_dataset
    return load_dataset("hotpotqa/hotpot_qa", "distractor")["validation"]


def gold_group(item) -> str:
    """Which child(ren) hold the gold passages. Passage i goes to child i % N_CHILDREN."""
    titles = list(item["context"]["title"])
    gold = set(item["supporting_facts"]["title"])
    kids = {i % N_CHILDREN for i, t in enumerate(titles) if t in gold}
    if kids == {0}:
        return "child0_only"
    if kids == {1}:
        return "child1_only"
    if kids == {0, 1}:
        return "both"
    return "no_gold_in_context"


def check_split_against_logs(model_short: str, ds, n_check: int = 25) -> str:
    """Cross-check the round-robin assumption against the children's logged prompts (first n_check questions)."""
    logs = sorted((WT / "paper2-fanin" / "logs" / "run_condition").glob("*/hotpotqa_fanin_cache_real_*seed0.jsonl"))
    key = {"Qwen2.5-7B": "Qwen2.5", "Mistral-7B": "Mistral", "Qwen3-8B": "Qwen3"}[model_short]
    logs = [p for p in logs if key in p.parent.name]
    if not logs:
        return "no per-question log found (split cross-check skipped)"
    rows = read_jsonl(logs[-1])[:n_check]
    bad = 0
    for r in rows:
        item = ds[r["qid"]]
        titles = list(item["context"]["title"])
        for child in range(N_CHILDREN):
            prompt = r["agents"][child]["prompt"]
            mine = [t for i, t in enumerate(titles) if i % N_CHILDREN == child]
            theirs = [t for i, t in enumerate(titles) if i % N_CHILDREN != child]
            if not all(f"[{t}]" in prompt for t in mine) or any(f"[{t}]" in prompt for t in theirs):
                bad += 1
    return f"{len(rows)} logged questions x 2 children checked against {logs[-1].name}: {bad} mismatches"


def part_fanin():
    ds = load_hotpot_validation()
    print("=" * 112)
    print("PART 1  Fan-in, accuracy by which child holds the gold passage(s)   (n=300 cells, HotpotQA, K=2 round-robin)")
    print("=" * 112)
    for model, cell in FANIN_CELLS.items():
        folder = WT / "paper2-fanin" / "results" / "matrix" / cell
        print(f"\n--- {model}   ({cell})")
        print("    split check:", check_split_against_logs(model, ds))
        arms = {}
        for arm, fname in FANIN_ARMS:
            path = folder / fname
            if not path.exists():
                print(f"    MISSING {path}")
                break
            arms[arm] = {r["qid"]: r["correct"] for r in read_jsonl(path)}
        else:
            qids = sorted(set.intersection(*(set(a) for a in arms.values())))
            # rows with no outcome (skipped) never pair
            qids = [q for q in qids if all(arms[a][q] is not None for a in arms)]
            groups = defaultdict(list)
            for q in qids:
                groups[gold_group(ds[q])].append(q)
            print(f"    paired questions: {len(qids)}   group sizes: " +
                  ", ".join(f"{g}={len(groups[g])}" for g in list(GROUPS) + ["no_gold_in_context"] if groups[g]))
            header = f"    {'group':<13}{'n':>5}" + "".join(f"  {a:<24}" for a in arms)
            print(header)
            for g in list(GROUPS) + ["ALL"]:
                qs = qids if g == "ALL" else groups[g]
                if not qs:
                    continue
                cells = []
                for a in arms:
                    k = sum(int(arms[a][q]) for q in qs)
                    lo, hi = wilson(k, len(qs))
                    cells.append(f"{k:>3}/{len(qs):<3} {pct(k, len(qs))}% [{100*lo:4.1f},{100*hi:4.1f}]")
                print(f"    {g:<13}{len(qs):>5}" + "".join(f"  {c:<24}" for c in cells))
            print("    paired differences (A-only / B-only discordant pairs, exact McNemar p):")
            for (a, b) in [("merge_right_aligned", "real"), ("merge_right_aligned", "real@text"), ("real", "real@text")]:
                parts = []
                for g in list(GROUPS) + ["ALL"]:
                    qs = qids if g == "ALL" else groups[g]
                    ao = sum(1 for q in qs if arms[a][q] and not arms[b][q])
                    bo = sum(1 for q in qs if arms[b][q] and not arms[a][q])
                    diff = 100 * (ao - bo) / len(qs) if qs else float("nan")
                    parts.append(f"{g}: {ao}/{bo} d={diff:+.1f}pp p={exact_mcnemar(ao, bo):.3f}")
                print(f"      {a} - {b}:  " + " | ".join(parts))
            # merge_concat is the correctness gate (must equal real on every question); report if present
            cpath = folder / "merge_concat.jsonl"
            if cpath.exists():
                cc = {r["qid"]: r["correct"] for r in read_jsonl(cpath)}
                diff = sum(1 for q in qids if q in cc and cc[q] != arms["real"][q])
                print(f"    gate: merge_concat differs from real on {diff} of {len(qids)} questions (want 0)")
    print("\nCaveat: groups are not equal-sized, so small groups have wide intervals (Wilson 95% shown). The groups are"
          "\ndefined by the data, not randomised; read differences between groups as descriptive.")


# ── part 2: where the fill15 zeros land ──────────────────────────────────────────────────────────────────────────

def segment_overlap(start, end, segs):
    """Tokens of [start, end) inside each [a, b) segment of segs (dict name -> (a, b))."""
    return {name: max(0, min(end, b) - max(start, a)) for name, (a, b) in segs.items()}


def analyse_fill_cell(label, path, tok, sys0):
    from lakv.regions import passage_token_span
    j = json.load(open(path, encoding="utf-8"))
    per = j[FILL_CONFIG]["per_sample"]
    out = {1: [], 2: []}
    fails = Counter()
    exact_g0 = Counter()
    for e in per:
        logs = e.get("audit_logs") or []
        if len(logs) < 2:
            fails["fewer_than_2_audit_logs"] += 1
            continue
        text = tok.apply_chat_template([{"role": "system", "content": sys0}, {"role": "user", "content": e["question"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        P0 = len(ids)
        try:
            ps, pe = passage_token_span(tok, ids)
        except ValueError as err:
            fails[f"passage_span: {str(err)[:40]}"] += 1
            continue
        L1, L2 = logs[0]["length_before"], logs[1]["length_before"]
        G0 = L1 - P0
        g0_text = len(tok(e["hop_texts"][0], add_special_tokens=False)["input_ids"])
        exact_g0[G0 - g0_text] += 1
        G1 = len(tok(e["hop_texts"][1], add_special_tokens=False)["input_ids"])
        P1 = L2 - L1 - G1
        if G0 <= 0 or P1 <= 0:
            fails["non_positive_segment"] += 1
            continue
        # hop 1 cache: [P0 | G0]; hop 2 cache: [P0 | G0 | P1 | G1]
        seg1 = {"passages": (ps, pe), "hop0_other": (0, ps), "reasoner_gen": (P0, L1)}
        seg1["hop0_other"] = (0, P0)    # overlap with passages subtracted below
        seg2 = dict(seg1)
        seg2.update({"verifier_prompt": (L1, L1 + P1), "verifier_gen": (L1 + P1, L2)})
        for hop, logrec, segs, total in ((1, logs[0], seg1, L1), (2, logs[1], seg2, L2)):
            s, en = logrec["modified_start"], logrec["modified_end"]
            ov = segment_overlap(s, en, segs)
            ov["hop0_other"] -= ov["passages"]          # hop-0 prompt minus its passage block
            out[hop].append({"n": en - s, "len": total, **ov, "start": s,
                             "P0": P0, "G0": G0, "pass_len": pe - ps, "P1": P1, "G1": G1})
    print(f"\n--- Qwen3-8B on {label}   ({len(per)} questions in {FILL_CONFIG}; skipped: {dict(fails) or 'none'})")
    print(f"    reconstruction check: hop-0 generated length, (L1 - P0) minus tokenized Reasoner text: "
          f"{dict(sorted(exact_g0.items()))}   (0 = exact)")
    for hop, name in ((1, "hop 1 (Verifier receives [hop0 prompt | hop0 gen])"),
                      (2, "hop 2 (Finalizer receives [hop0 prompt | hop0 gen | hop1 prompt | hop1 gen])")):
        rows = out[hop]
        if not rows:
            continue
        tot = sum(r["n"] for r in rows)
        print(f"    {name}   n={len(rows)}")
        print(f"      mean cache length {statistics.mean(r['len'] for r in rows):7.1f}   mean zeroed {statistics.mean(r['n'] for r in rows):6.1f} tokens"
              f"   (hop0 prompt {statistics.mean(r['P0'] for r in rows):6.1f} of which passages {statistics.mean(r['pass_len'] for r in rows):6.1f};"
              f" hop0 gen {statistics.mean(r['G0'] for r in rows):6.1f})")
        segs = [s for s in SEGMENTS if s in rows[0]]
        share = {s: 100 * sum(r[s] for r in rows) / tot for s in segs}
        print("      share of zeroed tokens (pooled): " + "  ".join(f"{s} {share[s]:5.1f}%" for s in segs))
        print("      mean zeroed tokens per segment:  " + "  ".join(f"{s} {statistics.mean(r[s] for r in rows):6.1f}" for s in segs))
        cov = [100 * r["reasoner_gen"] / r["G0"] for r in rows]
        line = f"      coverage of the Reasoner's generated text (hop0 gen): mean {statistics.mean(cov):5.1f}%  (100% on {sum(1 for c in cov if c >= 99.9)}/{len(rows)} questions)"
        if hop == 2:
            cov1 = [100 * r["verifier_gen"] / r["G1"] for r in rows]
            line += f";  of the Verifier's generated text (hop1 gen): mean {statistics.mean(cov1):5.1f}%"
        print(line)
        per_q = {s: statistics.mean(100 * r[s] / r["n"] for r in rows) for s in segs}
        print("      per-question mean share:         " + "  ".join(f"{s} {per_q[s]:5.1f}%" for s in segs))
        hit = sum(1 for r in rows if r["passages"] > 0)
        full_gen = sum(1 for r in rows if r["reasoner_gen"] + r.get("verifier_prompt", 0) + r.get("verifier_gen", 0) == r["n"])
        print(f"      questions where ANY passage token is zeroed: {hit}/{len(rows)}   "
              f"where every zeroed token is generated/verifier text: {full_gen}/{len(rows)}")
    # context: outcomes of the arms present
    for cfg in (FILL_CONFIG, FILL_CONFIG + "_maskzero", "A_nopass", "A_nopass_audit_dropped"):
        if cfg in j:
            ps_ = j[cfg]["per_sample"]
            k = sum(1 for e in ps_ if e.get("correct"))
            print(f"      {cfg:<34} {k:>3}/{len(ps_)} correct")


def part_fill15():
    from transformers import AutoTokenizer
    from lakv.pipeline import PROMPT_SETS
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    sys0 = PROMPT_SETS["hotpotqa"][0]   # the Reasoner prompt is the same in every prompt set
    print("\n" + "=" * 112)
    print("PART 2  Qwen3-8B fill15: which part of the relayed cache are the zeroed last 15% of positions?")
    print("=" * 112)
    for label, rel in FILL15.items():
        path = WT / rel
        if not path.exists():
            print(f"MISSING {path}")
            continue
        analyse_fill_cell(label, path, tok, sys0)
    print("\nNote: fill15 zeroes the last 15% of the cache at EACH relayed hop, so the tail is the most recent text."
          "\n'passages' = the passage block inside the hop-0 prompt (lakv/regions.py rule); 'hop0_other' = system prompt,"
          "\nthe 'Context:' marker, question and template tokens of hop 0.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["fanin", "fill15", "all"], default="all")
    args = ap.parse_args()
    if args.part in ("fanin", "all"):
        part_fanin()
    if args.part in ("fill15", "all"):
        part_fill15()


if __name__ == "__main__":
    main()
