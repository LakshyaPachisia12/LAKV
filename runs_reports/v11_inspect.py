import os, json, collections, statistics as st
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["HF_DATASETS_OFFLINE"] = "1"
import pandas as pd, glob
H = os.path.expanduser("~/.cache/huggingface/hub")
# ---- 2Wiki
p = glob.glob(H + "/datasets--framolfese--2WikiMultihopQA/snapshots/*/data/validation-*.parquet")[0]
df = pd.read_parquet(p)
print("2wiki validation rows", len(df), "columns", list(df.columns))
r = df.iloc[0]
for c in df.columns:
    v = r[c]; print("  ", c, type(v).__name__, str(v)[:200].replace("\n", " "))
npas, ngold, nuniq = [], [], []
for _, r in df.iterrows():
    titles = list(r["context"]["title"]); npas.append(len(titles))
    sf = r["supporting_facts"]; st_ = list(sf["title"]) if hasattr(sf, "keys") else []
    u = set(st_); nuniq.append(len(u)); ngold.append(len(u & set(titles)))
print("2wiki passages/q: min/mean/max", min(npas), round(st.mean(npas), 2), max(npas))
print("2wiki gold passages/q distribution", collections.Counter(ngold))
print("2wiki supporting titles all in context:", sum(a == b for a, b in zip(nuniq, ngold)), "/", len(ngold))
print("2wiki type", collections.Counter(df["type"]) if "type" in df else "n/a")
print("2wiki answer len words mean", round(st.mean(len(str(a).split()) for a in df["answer"]), 2))
# ---- MuSiQue
q = glob.glob(H + "/datasets--dgslibisey--MuSiQue/snapshots/*/musique_ans_v1.0_dev.jsonl")[0]
rows = [json.loads(l) for l in open(q, encoding="utf-8")]
print("musique dev rows", len(rows), "keys", list(rows[0].keys()))
print({k: str(v)[:150] for k, v in rows[0].items() if k != "paragraphs"})
print("para keys", list(rows[0]["paragraphs"][0].keys()))
np_ = [len(r["paragraphs"]) for r in rows]
ng = [sum(p["is_supporting"] for p in r["paragraphs"]) for r in rows]
print("musique passages/q min/mean/max", min(np_), round(st.mean(np_), 2), max(np_))
print("musique gold/q", collections.Counter(ng))
tok = [len((p["title"] + " " + p["paragraph_text"]).split()) for r in rows[:200] for p in r["paragraphs"]]
print("musique words/passage mean", round(st.mean(tok), 1), " words/question context mean", round(st.mean(tok) * st.mean(np_), 0))
print("musique answerable", collections.Counter(r["answerable"] for r in rows))
# 2wiki context words
w = [sum(len(" ".join(s).split()) for s in r["context"]["sentences"]) for _, r in df.head(200).iterrows()]
print("2wiki words/question context mean", round(st.mean(w), 0))
hp = glob.glob(H + "/datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")
if hp:
    d2 = pd.read_parquet(hp[0]); w = [sum(len(" ".join(s).split()) for s in r["context"]["sentences"]) for _, r in d2.head(200).iterrows()]
    print("hotpot words/question context mean", round(st.mean(w), 0), "passages", d2["context"].iloc[0]["title"].shape)
