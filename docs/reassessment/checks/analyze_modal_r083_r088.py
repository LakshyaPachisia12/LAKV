"""R-083 (none arm, Llama-3.1-8B and Qwen2.5-14B) and R-088 (zero-key, same models) from a Modal pull.

usage: python analyze_modal_r083_r088.py <pull>/results/matrix
R-083 gate: the none cell's own real arm equals b1 real on every question.
R-083: b1 wrong (cache) and b1 wrong@text vs none, paired, with 90% CI for the equivalence reading.
R-088: intact (none cell real, q 0-99) vs zeroed10 vs masked10 vs none; primary masked10 vs zeroed10, Holm over 2 models.
Also reports how often the final agent hit the token limit in each arm (a garbage-loop check)."""
import json, os, sys, random
from math import comb

root = sys.argv[1]


def load(cell, arm):
    path = os.path.join(root, cell, arm + ".jsonl")
    if not os.path.exists(path):
        return None
    rows = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rows[r["qid"]] = r
    return rows


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def boot(d, lo_q, hi_q, B=10000, seed=0):
    rng = random.Random(seed); n = len(d)
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return ms[int(lo_q * B)] * 100, ms[int(hi_q * B) - 1] * 100


def cmp(r1, r2, qids=None):
    q = sorted(k for k in r1 if k in r2 and r1[k].get("correct") is not None and r2[k].get("correct") is not None
               and (qids is None or k in qids))
    x = [int(r1[k]["correct"]) for k in q]; y = [int(r2[k]["correct"]) for k in q]
    b = sum(1 for i, j in zip(x, y) if i and not j); c = sum(1 for i, j in zip(x, y) if j and not i)
    d = [i - j for i, j in zip(x, y)]
    lo95, hi95 = boot(d, 0.025, 0.975); lo90, hi90 = boot(d, 0.05, 0.95)
    p = mcnemar(b, c)
    s = (f"n={len(q)} {100*sum(x)/len(q):.1f} vs {100*sum(y)/len(q):.1f} b/c={b}/{c} p={p:.2g} "
         f"diff={100*sum(d)/len(q):+.1f} 95%[{lo95:+.1f},{hi95:+.1f}] 90%[{lo90:+.1f},{hi90:+.1f}]")
    return s, p


def limit_rate(rows, qids=None):
    ks = [k for k in rows if qids is None or k in qids]
    return 100 * sum(1 for k in ks if rows[k].get("hit_limit_agent2")) / len(ks)


primaries = []
for model in ("llama31", "qwen25_14b"):
    print(f"===== {model}")
    none_cell, b1_cell = f"none_{model}_hotpot", f"b1_{model}_hotpot"
    none, real_none = load(none_cell, "none"), load(none_cell, "real")
    b1 = {a: load(b1_cell, a) for a in ("real", "real_text", "wrong", "wrong_text")}
    print(f"  none arm: {0 if none is None else len(none)}/300 questions; real (none cell): {len(real_none)}")
    differ = [k for k in real_none if k in b1["real"] and real_none[k]["correct"] != b1["real"][k]["correct"]]
    print(f"  GATE none-cell real vs b1 real: {len(differ)} differing correct flags over "
          f"{sum(1 for k in real_none if k in b1['real'])} shared qids {differ[:10]}")
    if none:
        for arm in ("wrong", "wrong_text", "real"):
            s, _ = cmp(b1[arm], none)
            print(f"  R-083 b1 {arm:10s} vs none: {s}")
        print(f"  token-limit rate final agent: none {limit_rate(none):.0f}%, b1 wrong {limit_rate(b1['wrong']):.0f}%")
    q100 = set(range(100))
    zero, mask = load(f"zk_zeroed10_{model}_n100", "real"), load(f"zk_masked10_{model}_n100", "real")
    print("  R-088 (q 0-99):")
    print(f"    intact  vs zeroed10: {cmp(real_none, zero, q100)[0]}")
    print(f"    intact  vs masked10: {cmp(real_none, mask, q100)[0]}")
    s, p = cmp(mask, zero, q100)
    primaries.append((model, p))
    print(f"    masked10 vs zeroed10 (PRIMARY): {s}")
    if none:
        print(f"    zeroed10 vs none: {cmp(zero, none, q100)[0]}")
        print(f"    masked10 vs none: {cmp(mask, none, q100)[0]}")
    print(f"    token-limit rate final agent: intact {limit_rate(real_none, q100):.0f}%, zeroed {limit_rate(zero):.0f}%, "
          f"masked {limit_rate(mask):.0f}%")

ps = sorted(primaries, key=lambda t: t[1])
m = len(ps); running = 0
for i, (model, p) in enumerate(ps):
    running = max(running, min(1.0, (m - i) * p))
    print(f"Holm R-088 primary {model}: raw p={p:.2g} adj p={running:.2g}")
