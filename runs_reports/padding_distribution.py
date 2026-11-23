"""Distribution of the fraction of target positions the old mismatched arm had to pad or truncate.
Run from the matched-donor worktree (needs lakv + tokenizers, CPU only). Reuses the extraction logic of
scripts/analyze_mismatched_padding.py. ESTIMATES: donor generated length is not stored; donor length =
exact donor prompt length + median generated length (point), bounded by the p5-p95 generated lengths."""
import json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, ".")
from transformers import AutoTokenizer
from lakv.pipeline import PROMPT_SETS

RES = Path("C:/Users/Student5/Projects/LAKV/results")
MODELS = {28: ("Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", 4, 128),
          32: ("Mistral-7B-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", 8, 128),
          36: ("Qwen3-8B", "Qwen/Qwen3-8B", 8, 128)}
RUNS = [("20261009_113254", "primary"), ("20261011_150444", "donor draw"), ("20261011_184238", "donor draw"),
        ("20261011_141020", "primary"), ("20261011_234807", "donor draw"), ("20261012_093630", "donor draw"),
        ("20261011_221317", "primary")]
prompts = PROMPT_SETS["hotpotqa"]
toks = {}


def plen(tok, i, blob):
    sp = prompts[i] if i < len(prompts) else prompts[-1]
    t = tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": blob}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return len(tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"][0])


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


BINS = [(0, .10), (.10, .25), (.25, .50), (.50, 9e9)]


def binshare(fr):
    return [sum(1 for f in fr if a <= f < b) / len(fr) for a, b in BINS]


out = ["| model | run | hop | share modified, point estimate: <10% / 10-25% / 25-50% / >50% | median frac | p90 frac | share >=25% (lo-hi over plausible gen range) | pad:trunc (est) |", "|---|---|---|---|---|---|---|---|"]
agg = {}
for run, kind in RUNS:
    d = json.loads((RES / f"run_{run}" / "experiment_results.json").read_text(encoding="utf-8"))
    cfg = next(c for c in d if c.endswith("_audit_mismatched"))
    ps = d[cfg]["per_sample"]
    layers = int(d[cfg]["summary"]["mean_layers_transmitted"])
    label, repo, kvh, hd = MODELS[layers]
    bpp = layers * 2 * kvh * hd * 2
    if repo not in toks:
        try:
            toks[repo] = AutoTokenizer.from_pretrained(repo, local_files_only=True)
        except Exception:
            toks[repo] = AutoTokenizer.from_pretrained(repo, local_files_only=True, use_fast=False)
    tok = toks[repo]
    L0, L1, G0, G1 = [], [], [], []
    for s in ps:
        l0 = round(s["hop_stats"][0]["original_mb"] * 1e6) // bpp
        l1 = round(s["hop_stats"][1]["original_mb"] * 1e6) // bpp
        L0.append(l0); L1.append(l1)
        G0.append(l0 - plen(tok, 0, s["question"])); G1.append(l1 - l0 - plen(tok, 1, s["question"]))
    g0m, g1m = st.median(G0), st.median(G1)
    for a in (1, 2):
        fe, flo, fhi, npad, ntr = [], [], [], 0, 0
        for s, l0, l1 in zip(ps, L0, L1):
            log = next(l for l in s["audit_logs"] if l.get("mode") == "mismatched" and l["agent_idx"] == a)
            dq = log["donor_question"]
            dp0, dp1 = plen(tok, 0, dq), plen(tok, 1, dq)
            t = l0 if a == 1 else l1
            base = dp0 if a == 1 else dp0 + dp1
            est = base + (g0m if a == 1 else g0m + g1m)
            pl = base + (pct(G0, .05) if a == 1 else pct(G0, .05) + pct(G1, .05))
            ph = base + (pct(G0, .95) if a == 1 else pct(G0, .95) + pct(G1, .95))
            fe.append(abs(t - est) / t)
            # frac range over donor length in [pl, ph]: min is 0 if t inside, else distance to nearest end
            flo.append(0 if pl <= t <= ph else min(abs(t - pl), abs(t - ph)) / t)
            fhi.append(max(abs(t - pl), abs(t - ph)) / t)
            if est < t: npad += 1
            else: ntr += 1
        sh = binshare(fe)
        lo25 = sum(f >= .25 for f in flo) / len(flo)
        hi25 = sum(f >= .25 for f in fhi) / len(fhi)
        out.append(f"| {label} | {run} ({kind}) | {a} | {sh[0]:.0%} / {sh[1]:.0%} / {sh[2]:.0%} / {sh[3]:.0%} | {st.median(fe):.1%} | {pct(fe, .9):.1%} | {sum(f >= .25 for f in fe)/len(fe):.0%} ({lo25:.0%}-{hi25:.0%}) | {npad}:{ntr} |")
        agg.setdefault((label, a), []).extend(fe)
out += ["", "Pooled over all runs of a model (point estimate):", "", "| model | hop | n | <10% | 10-25% | 25-50% | >50% | median | p90 | max |", "|---|---|---|---|---|---|---|---|---|---|"]
for (label, a), fe in sorted(agg.items()):
    sh = binshare(fe)
    out.append(f"| {label} | {a} | {len(fe)} | {sh[0]:.0%} | {sh[1]:.0%} | {sh[2]:.0%} | {sh[3]:.0%} | {st.median(fe):.1%} | {pct(fe,.9):.1%} | {max(fe):.0%} |")
text = "\n".join(out)
print(text)
Path("C:/Users/Student5/Projects/LAKV_runs/padding_distribution.md").write_text(text + "\n", encoding="utf-8")
