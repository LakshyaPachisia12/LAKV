import json, sys, glob, os, random
from math import comb

root = sys.argv[1]

def load(cell, arm):
    p = os.path.join(root, cell, cell, f"{arm}.jsonl")
    if not os.path.exists(p):
        p = os.path.join(root, cell, f"{arm}.jsonl")
    rows = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        rows[r["qid"]] = r
    return rows

def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)

def boot(diffs, level, B=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    a = (1 - level) / 2
    return ms[int(a * B)] * 100, ms[int((1 - a) * B) - 1] * 100

def cmp(cell, a1, a2):
    r1, r2 = load(cell, a1), load(cell, a2)
    q = sorted(k for k in r1 if k in r2 and r1[k].get("correct") is not None and r2[k].get("correct") is not None)
    x = [int(r1[k]["correct"]) for k in q]
    y = [int(r2[k]["correct"]) for k in q]
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    d = [i - j for i, j in zip(x, y)]
    lo95, hi95 = boot(d, 0.95)
    lo90, hi90 = boot(d, 0.90)
    print(f"  {a1} vs {a2}: n={len(q)} {100*sum(x)/len(q):.1f} vs {100*sum(y)/len(q):.1f}  "
          f"b/c={b}/{c} p={mcnemar(b,c):.2g}  diff={100*sum(d)/len(q):+.1f} 95%[{lo95:+.1f},{hi95:+.1f}] 90%[{lo90:+.1f},{hi90:+.1f}]")

for cell in sorted(os.listdir(root)):
    print("==", cell)
    files = glob.glob(os.path.join(root, cell, "**", "*.jsonl"), recursive=True)
    for f in sorted(files):
        arm = os.path.basename(f)[:-6]
        rows = load(cell, arm)
        scored = [r for r in rows.values() if r.get("correct") is not None]
        hits = sum(1 for r in rows.values() if any(r.get(f"hit_limit_agent{i}") for i in range(3)))
        commits = {r.get("git_commit") for r in rows.values()}
        models = {r["params"]["model"] for r in rows.values()}
        print(f"  {arm:22s} rows={len(rows)} scored={len(scored)} acc={100*sum(r['correct'] for r in scored)/max(1,len(scored)):.1f} anyhit={hits} commit={commits} model={models}")
    if cell.startswith("b1_"):
        cmp(cell, "real", "real_text")
        cmp(cell, "wrong", "wrong_text")
        cmp(cell, "real", "wrong")
        cmp(cell, "real_text", "wrong_text")
    else:
        cmp(cell, "merge_concat", "real")
        for a in ("merge_right_aligned", "merge_reencode", "real_text"):
            cmp(cell, a, "real")
        cmp(cell, "merge_reencode", "real_text")
        cmp(cell, "merge_right_aligned", "real_text")
