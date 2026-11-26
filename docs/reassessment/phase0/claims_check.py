import os  # paths are relative to this file (docs/reassessment/phase0/)
import os,sys,json,random
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import load_run
from scipy.stats import binomtest
def mcp(a,b):
    n10=sum(x and not y for x,y in zip(a,b)); n01=sum(y and not x for x,y in zip(a,b))
    return n10,n01,(binomtest(min(n10,n01),n10+n01).pvalue if n10+n01 else 1.0)
def arm(run,cfg,key="correct"):
    R=load_run(run); return {p["idx"]:bool(p[key]) for p in R[cfg]["per_sample"]}
def fan(run,ch):
    d=json.load(open(f"results/{run}/transcripts.json"))["records"][ch]; return {x["idx"]:bool(x["em"]) for x in d}
def donors(run,cfg):
    R=load_run(run); return {p["idx"]:[x for x in p["audit_logs"] if x.get("agent_idx")==2 or x.get("agent_idx") is None][-1].get("donor_question") for p in R[cfg]["per_sample"]}
def cmp(label, A, B, paper_p=None, clusters=None, B_=10000):
    ids=sorted(set(A)&set(B)); a=[A[i] for i in ids]; b=[B[i] for i in ids]
    n10,n01,p=mcp(a,b); diff=100*(sum(a)-sum(b))/len(ids)
    s=f"{label:55s} n={len(ids)} {100*sum(a)/len(ids):5.1f} vs {100*sum(b)/len(ids):5.1f} diff={diff:+5.1f} b/c={n10}/{n01} p={p:.2g}"
    if paper_p is not None: s+=f"  paper p={paper_p}"
    if clusters:
        rng=random.Random(0); keys=sorted(set(clusters[i] for i in ids)); by={k:[i for i in ids if clusters[i]==k] for k in keys}
        bs=[]
        for _ in range(B_):
            samp=[i for k in (rng.choice(keys) for _ in keys) for i in by[k]]
            bs.append(100*(sum(A[i] for i in samp)-sum(B[i] for i in samp))/len(samp))
        bs.sort(); s+=f"  donor-cluster 95%CI [{bs[int(.025*B_)]:+.1f},{bs[int(.975*B_)]:+.1f}] ({len(keys)} donors)"
    print(s)
print("== Table 2 (dropped control) ==")
for model,run,pp in [("Qwen2.5 chain","run_20261009_113254",("0.68","0.000025","<0.0001")),("Mistral chain","run_20261011_141020",("0.45","0.0000014","0.0002")),("Qwen3 chain","run_20261011_221317",("1.0","1.0","1.0"))]:
    R=load_run(run); real=arm(run,"A") if "A" in R else None
    dr=arm(run,"A_audit_dropped"); mi=arm(run,"A_audit_mismatched"); cl=donors(run,"A_audit_mismatched")
    if real: cmp(f"{model}: real vs dropped",real,dr,pp[0]); cmp(f"{model}: real vs mismatched",real,mi,pp[1],cl)
    cmp(f"{model}: dropped vs mismatched",dr,mi,pp[2],cl)
fr="recursive_poc_check/run_20261009_125426"
fd=json.load(open(f"results/{fr}/transcripts.json"))["records"]; fcl={x["idx"]:x["audit_logs"][1]["donor_question"] for x in fd["kv_audit_mismatched"]}
cmp("Qwen2.5 fan-in: real vs dropped",fan(fr,"kv"),fan(fr,"kv_audit_dropped"),"0.050")
cmp("Qwen2.5 fan-in: real vs mismatched",fan(fr,"kv"),fan(fr,"kv_audit_mismatched"),"<0.0001",fcl)
cmp("Qwen2.5 fan-in: dropped vs mismatched",fan(fr,"kv_audit_dropped"),fan(fr,"kv_audit_mismatched"),"0.000076",fcl)
print("== Table 3 (text control) ==")
T="run_20261011_202231"; TR=load_run(T); print("   text run configs:",list(TR.keys()))
q=load_run("run_20261009_113254"); qcl=donors("run_20261009_113254","A_audit_mismatched")
cmp("text: dropped vs mismatched",arm(T,"text_agent_audit_dropped"),arm(T,"text_agent_audit_mismatched"),"0.0005",qcl)
cmp("wrong KV vs wrong text (paper p=0.002)",arm(T,"text_agent_audit_mismatched"),arm("run_20261009_113254","A_audit_mismatched"),"0.002",qcl)
