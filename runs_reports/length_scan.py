"""CPU length scan: expected skip rate of strict-5% length-matched donors for fan-in and RLM+KV delegation.
Run from the matched-donor worktree. ESTIMATES: fan-in child cache length = exact prompt tokens (from the real
pipeline template and dataset) + generated tokens; generated lengths of scored questions come from the saved
child_texts (re-tokenised), held-out donors' generated lengths are resampled from that empirical distribution."""
import json, os, random, statistics as st, sys
sys.path.insert(0, ".")
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["HF_DATASETS_OFFLINE"] = "1"
from transformers import AutoTokenizer
from lakv.recursive_pipeline import load_hotpotqa_structured, split_passages, CHILD_SYSTEM_PROMPT

RES = "C:/Users/Student5/Projects/LAKV/results/"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
random.seed(0)
POOLS = (50, 75, 100, 150)
out = []

# ---------------- fan-in ----------------
data = load_hotpotqa_structured("validation", n=100 + 150)
def child_prompt_len(item, ci):
    g = split_passages(item["passages"], 2)[ci]
    user = "Passages:\n" + "\n\n".join(g) + f"\n\nQuestion: {item['question']}"
    t = tok.apply_chat_template([{"role": "system", "content": CHILD_SYSTEM_PROMPT}, {"role": "user", "content": user}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return len(tok(t, add_special_tokens=False)["input_ids"])
tr = json.load(open(RES + "recursive_poc_check/run_20261009_125426/transcripts.json", encoding="utf-8"))
recs = tr["records"]["kv"]
gens = [[len(tok(t, add_special_tokens=False)["input_ids"]) for t in r["child_texts"]] for r in recs]
allg = [g for gg in gens for g in gg]
P = [[child_prompt_len(it, ci) for ci in (0, 1)] for it in data]
# scored target lengths (exact prompt + gen of the saved run)
tgt = [[P[i][ci] + gens[i][ci] for ci in (0, 1)] for i in range(100)]
out.append("FAN-IN (Qwen2.5-7B, HotpotQA, 2 children, strict 5%: donor length within [0.95, 1.05] x target, both children need a donor)")
out.append(f"child cache length: target mean child0 {st.mean(t[0] for t in tgt):.0f}, child1 {st.mean(t[1] for t in tgt):.0f}; min {min(min(t) for t in tgt)}, max {max(max(t) for t in tgt)}; generated tokens mean {st.mean(allg):.0f}")
def ok(ld, lt): return abs(ld - lt) <= 0.05 * lt
rows = []
for Psz in POOLS:
    miss_q, miss_c = [], [0, 0]
    for trial in range(200):
        pool = [[P[100 + j][ci] + random.choice(allg) for ci in (0, 1)] for j in range(Psz)]
        for i in range(100):
            m = [not any(ok(pool[j][ci], tgt[i][ci]) for j in range(Psz)) for ci in (0, 1)]
            miss_q.append(any(m)); miss_c[0] += m[0]; miss_c[1] += m[1]
    n = len(miss_q)
    rows.append((Psz, sum(miss_q) / n, miss_c[0] / n, miss_c[1] / n))
out.append("| held-out pool size (questions; 2 children each) | expected question skip rate (any child unmatched) | child0 miss | child1 miss |")
out.append("|---|---|---|---|")
for r in rows: out.append(f"| {r[0]} | {r[1]:.1%} | {r[2]:.1%} | {r[3]:.1%} |")

# ---------------- RLM+KV delegation ----------------
e = json.load(open(RES + "rlm_kv_check/run_20260916_203322/transcripts.json", encoding="utf-8"))
sess = [[len(tok(t, add_special_tokens=False)["input_ids"]) for t in (r.get("child_texts") or [])] for r in e["records"]["kv"]]
calls = [l for s in sess for l in s]
per = [len(s) for s in sess]
out.append("")
out.append("RLM+KV DELEGATION (answer-region matching, strict 5%: donor answer length within 5% of the real child's answer length)")
out.append(f"scored `kv` sessions n=50: {len(calls)} child calls, mean {st.mean(calls):.1f}, median {st.median(calls)}, p10/p90 {sorted(calls)[len(calls)//10]}/{sorted(calls)[9*len(calls)//10]}; calls per session: {dict((k, per.count(k)) for k in sorted(set(per)))}")
out.append(f"fraction of calls with answer length <20 tokens (5% window = exact match only): {sum(c < 20 for c in calls)/len(calls):.0%}")
rows = []
mean_calls = st.mean(per)
for Psz in POOLS:   # pool size = donor ANSWER REGIONS
    cm, sm = 0, 0; trials = 3000
    for _ in range(trials):
        pool = [random.choice(calls) for _ in range(Psz)]
        # per-call
        t = random.choice(calls)
        cm += not any(ok(p, t) for p in pool)
        # per-session: sample a session's number of calls from the empirical distribution, any miss => skipped
        k = random.choice(per)
        ts = [random.choice(calls) for _ in range(k)]
        sm += any(not any(ok(p, t2) for p in pool) for t2 in ts)
    rows.append((Psz, cm / trials, sm / trials, Psz / mean_calls))
out.append("| donor answer regions in pool | held-out sessions needed (at 1.38 calls/session) | per-call miss | per-session skip (any call unmatched; sessions with 0 calls never skip) |")
out.append("|---|---|---|---|")
for r in rows: out.append(f"| {r[0]} | {r[3]:.0f} | {r[1]:.1%} | {r[2]:.1%} |")
txt = "\n".join(out); print(txt)
open("C:/Users/Student5/Projects/LAKV_runs/length_scan.md", "w", encoding="utf-8").write(txt + "\n")
