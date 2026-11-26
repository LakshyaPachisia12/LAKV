import os  # paths are relative to this file (docs/reassessment/phase0/)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))); sys.path.insert(0, ".")
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_DATASETS_OFFLINE"]="1"
from common import *
from run import load_dataset_samples
from lakv.pipeline import PROMPT_SETS
from transformers import AutoTokenizer
from scipy.stats import binomtest
TOK = {"Qwen2.5-7B":"Qwen/Qwen2.5-7B-Instruct","Mistral-7B":"mistralai/Mistral-7B-Instruct-v0.3","Qwen3-8B":"Qwen/Qwen3-8B"}
ds = load_dataset_samples("hotpotqa","validation",n=120)
qtext = [e["question"] for e in ds]
def plen(tok, sysp, q):
    msgs=[{"role":"system","content":sysp},{"role":"user","content":q}]
    try: t=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    except Exception: raise
    return len(tok(t,add_special_tokens=False)["input_ids"])
def mc(a,b):
    n10=sum(x and not y for x,y in zip(a,b)); n01=sum(y and not x for x,y in zip(a,b))
    return n10,n01,(binomtest(min(n10,n01),n10+n01).pvalue if n10+n01 else 1.0)
S=PROMPT_SETS["hotpotqa"]
for run in ["run_20261009_113254","run_20261011_141020","run_20261011_221317"]:
    R=load_run(run); mis=R["A_audit_mismatched"]["per_sample"]; m=model_of(mis)
    tok=AutoTokenizer.from_pretrained(TOK[m])
    # validate formula on scored items of the real A arm: g1=L1-Rp, g2=L2-L1-Vp must be in [1,512]
    g1s=[];g2s=[]
    for p in R["A"]["per_sample"]:
        L1,L2=hop_len(p["hop_stats"][0]),hop_len(p["hop_stats"][1])
        Rp,Vp=plen(tok,S[0],p["question"]),plen(tok,S[1],p["question"])
        g1s.append(L1-Rp); g2s.append(L2-L1-Vp)
    print(run,m,"validation gen1 range",min(g1s),max(g1s),"gen2 range",min(g2s),max(g2s))
    drop={p["idx"]:p for p in R["A_audit_dropped"]["per_sample"]}
    cache={}
    G={"surely_padded":[], "surely_truncated":[], "ambiguous":[]}
    for p in mis:
        lg=[x for x in p["audit_logs"] if x["agent_idx"]==2][0]
        dq=lg["donor_question"]
        if dq not in cache:
            cache[dq]=(plen(tok,S[0],dq),plen(tok,S[1],dq))
        Rp,Vp=cache[dq]
        lo,hi=Rp+Vp+min(g1s)+min(g2s), Rp+Vp+512+512
        Lt=hop_len(p["hop_stats"][1])
        k="surely_padded" if hi<Lt else ("surely_truncated" if lo>Lt else "ambiguous")
        G[k].append((drop[p["idx"]]["correct"],p["correct"]))
    for k,v in G.items():
        if not v: continue
        d=[a for a,_ in v]; mm=[b for _,b in v]; n=len(v); b,c,pv=mc(d,mm)
        print(f"   {k:17s} n={n:3d} dropped={sum(d)/n:.2f} mism={sum(mm)/n:.2f} harm={100*(sum(d)-sum(mm))/n:+.0f} b={b} c={c} p={pv:.2g}")
