import os  # paths are relative to this file (docs/reassessment/phase0/)
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import binomtest
runs = all_runs()
real = {}
for run, cfg, ps in runs:
    if "audit" in cfg or not ps[0].get("hop_stats"): continue
    m = model_of(ps)
    for p in ps:
        hs=p["hop_stats"]
        if len(hs)>=2: real.setdefault((m,cfg,p["question"]),(hop_len(hs[0]),hop_len(hs[1])))
def mc(a,b):
    n10=sum(x and not y for x,y in zip(a,b)); n01=sum(y and not x for x,y in zip(a,b))
    return n10,n01,(binomtest(min(n10,n01),n10+n01).pvalue if n10+n01 else 1.0)
for run in ["run_20261008_215649","run_20261008_225127","run_20261008_233123"]:
    R=load_run(run); mis=R["A_audit_mismatched"]["per_sample"]; drop={p["idx"]:p for p in R["A_audit_dropped"]["per_sample"]}
    realr={p["idx"]:p for p in R["A"]["per_sample"]} if "A" in R else {}
    m=model_of(mis); groups={}
    for p in mis:
        lg=[x for x in p["audit_logs"] if x["agent_idx"]==2][0]
        Ld=real[(m,"A",lg["donor_question"])][1]; Lt=hop_len(p["hop_stats"][1])
        delta=Lt-Ld  # >0 => zero pad of delta tokens; <0 => truncated
        k = "pad>500" if delta>500 else ("pad 1-500" if delta>0 else ("trunc" if delta<0 else "natural"))
        groups.setdefault(k,[]).append((drop[p["idx"]]["correct"], p["correct"], realr.get(p["idx"],{}).get("correct")))
    print(run, m)
    for k in ["pad>500","pad 1-500","trunc","natural"]:
        if k not in groups: continue
        v=groups[k]; d=[a for a,_,_ in v]; mm=[b for _,b,_ in v]; n=len(v)
        b,c,pv=mc(d,mm)
        rr=[r for *_,r in v if r is not None]
        print(f"   {k:10s} n={n:2d} real={sum(rr)/len(rr) if rr else float('nan'):.2f} dropped={sum(d)/n:.2f} mism={sum(mm)/n:.2f} harm={100*(sum(d)-sum(mm))/n:+.0f}  b={b} c={c} p={pv:.2g}")
