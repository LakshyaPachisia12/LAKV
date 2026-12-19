"""Wrong vs none for every local model and dataset, two ways:
  chain: chain cell's own wrong (independent per-hop donors) vs chain none
  b1:    content-matched cell's wrong (shared donor record, the AC's revision-2 donors) vs chain none
Also checks b1 real == chain real per question (the pairing assumption)."""
import json, os, sys, random
from math import comb

root = sys.argv[1]

def load(cell, arm):
    rows = {}
    for line in open(os.path.join(root, cell, arm + ".jsonl"), encoding="utf-8"):
        r = json.loads(line)
        rows[r["qid"]] = r
    return rows

def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

def boot(d, B=10000, seed=0):
    rng = random.Random(seed); n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return ms[int(0.025 * B)] * 100, ms[int(0.975 * B) - 1] * 100

def cmp(r1, r2):
    q = sorted(k for k in r1 if k in r2 and r1[k].get("correct") is not None and r2[k].get("correct") is not None)
    x = [int(r1[k]["correct"]) for k in q]; y = [int(r2[k]["correct"]) for k in q]
    b = sum(1 for i, j in zip(x, y) if i and not j); c = sum(1 for i, j in zip(x, y) if j and not i)
    d = [i - j for i, j in zip(x, y)]; lo, hi = boot(d)
    return f"n={len(q)} {100*sum(x)/len(q):.1f} vs {100*sum(y)/len(q):.1f} b/c={b}/{c} p={mcnemar(b,c):.2g} diff={100*sum(d)/len(q):+.1f} [{lo:+.1f},{hi:+.1f}]"

pairs = [("qwen25", "hotpot", "b1_qwen25", "chain_qwen25_hotpot"),
         ("qwen25", "2wiki", "b1_qwen25_2wiki", "chain_qwen25_2wiki"),
         ("mistral", "hotpot", "b1_mistral", "chain_mistral_hotpot"),
         ("mistral", "2wiki", "b1_mistral_2wiki", "chain_mistral_2wiki"),
         ("qwen3_8b", "hotpot", "b1_qwen3_8b", "chain_qwen3_8b_hotpot"),
         ("qwen3_8b", "2wiki", "b1_qwen3_8b_2wiki", "chain_qwen3_8b_2wiki")]
for model, ds, b1, ch in pairs:
    none = load(ch, "none")
    real_b1, real_ch = load(b1, "real"), load(ch, "real")
    diff_real = sum(1 for k in real_ch if k in real_b1 and real_ch[k]["correct"] != real_b1[k]["correct"])
    print(f"{model:9s} {ds:6s} b1-real vs chain-real differing flags: {diff_real}")
    print(f"    chain wrong vs none: {cmp(load(ch, 'wrong'), none)}")
    print(f"    b1    wrong vs none: {cmp(load(b1, 'wrong'), none)}")
    print(f"    b1 wrong@text vs none: {cmp(load(b1, 'wrong_text'), none)}")
