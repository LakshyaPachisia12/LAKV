import os  # paths are relative to this file (docs/reassessment/phase0/)
import os,sys
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_DATASETS_OFFLINE"]="1"
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))); sys.path.insert(0,"."); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from lakv.pipeline import PROMPT_SETS
from transformers import AutoTokenizer
from scipy.stats import binomtest
S=PROMPT_SETS["hotpotqa"]
TOK={"Qwen2.5-7B":"Qwen/Qwen2.5-7B-Instruct","Mistral-7B":"mistralai/Mistral-7B-Instruct-v0.3"}
def mc(a,b):
    n10=sum(x and not y for x,y in zip(a,b)); n01=sum(y and not x for x,y in zip(a,b))
    return n10,n01,(binomtest(min(n10,n01),n10+n01).pvalue if n10+n01 else 1.0)
for run,mincfg in [("run_20261009_113254",(49,33)),("run_20261011_141020",(36,27))]:
    R=load_run(run); mis={p["idx"]:p for p in R["A_audit_mismatched"]["per_sample"]}; real={p["idx"]:p for p in R["A"]["per_sample"]}
    m=model_of(list(mis.values())); tok=AutoTokenizer.from_pretrained(TOK[m]); cache={}
    def plen(s,q): return len(tok(tok.apply_chat_template([{"role":"system","content":s},{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False)["input_ids"])
    G={}
    for i,p in mis.items():
        dq=[x for x in p["audit_logs"] if x["agent_idx"]==2][0]["donor_question"]
        if dq not in cache: cache[dq]=plen(S[0],dq)+plen(S[1],dq)
        lo,hi=cache[dq]+sum(mincfg),cache[dq]+1024; Lt=hop_len(p["hop_stats"][1])
        G.setdefault("padded" if hi<Lt else ("truncated" if lo>Lt else "ambiguous"),[]).append(i)
    print(run,m)
    for g in ["padded","ambiguous","truncated"]:
        ids=G[g]; a=[real[i]["correct"] for i in ids]; b=[mis[i]["correct"] for i in ids]; n10,n01,pv=mc(a,b)
        print(f"   {g:9s} n={len(ids):3d} real={sum(a)/len(ids):.2f} mism={sum(b)/len(ids):.2f} b/c={n10}/{n01} p={pv:.2g}")
