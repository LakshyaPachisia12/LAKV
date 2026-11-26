import os  # paths are relative to this file (docs/reassessment/phase0/)
import os,sys,json,random
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_DATASETS_OFFLINE"]="1"
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))); sys.path.insert(0,"."); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from run import load_dataset_samples
from lakv.pipeline import PROMPT_SETS
from transformers import AutoTokenizer
from scipy.stats import binomtest
tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct"); S=PROMPT_SETS["hotpotqa"]
def plen(s,q): return len(tok(tok.apply_chat_template([{"role":"system","content":s},{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False)["input_ids"])
def mc(a,b):
    n10=sum(x and not y for x,y in zip(a,b)); n01=sum(y and not x for x,y in zip(a,b))
    return n10,n01,(binomtest(min(n10,n01),n10+n01).pvalue if n10+n01 else 1.0)
R=load_run("run_20261009_113254"); mis={p["idx"]:p for p in R["A_audit_mismatched"]["per_sample"]}; drop={p["idx"]:p for p in R["A_audit_dropped"]["per_sample"]}
T=load_run("run_20261011_202231"); tm={p["idx"]:p for p in T["text_agent_audit_mismatched"]["per_sample"]}; td={p["idx"]:p for p in T["text_agent_audit_dropped"]["per_sample"]}
grp={}; donor={}
for i,p in mis.items():
    dq=[x for x in p["audit_logs"] if x["agent_idx"]==2][0]["donor_question"]; donor[i]=dq
    lo=plen(S[0],dq)+plen(S[1],dq)+33+49; hi=plen(S[0],dq)+plen(S[1],dq)+1024
    Lt=hop_len(p["hop_stats"][1])
    grp[i]="padded" if hi<Lt else ("truncated" if lo>Lt else "ambiguous")
json.dump({"group":grp,"donor":donor},open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen_n100_groups.json'),"w"))
print("Qwen2.5 chain n=100, same donors per example in KV and text arms")
for g in ["padded","ambiguous","truncated"]:
    ids=[i for i in grp if grp[i]==g]
    for name,D,M in [("KV  ",drop,mis),("TEXT",td,tm)]:
        d=[D[i]["correct"] for i in ids]; m=[M[i]["correct"] for i in ids]; b,c,pv=mc(d,m)
        print(f"  {g:9s} {name} n={len(ids):3d} dropped={sum(d)/len(ids):.2f} mism={sum(m)/len(ids):.2f} harm={100*(sum(d)-sum(m))/len(ids):+5.0f}  b={b} c={c} p={pv:.2g}")
