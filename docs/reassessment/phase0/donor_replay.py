import os  # paths are relative to this file (docs/reassessment/phase0/)
import os,sys,random,json
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_DATASETS_OFFLINE"]="1"
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))); sys.path.insert(0,".")
from run import load_dataset_samples
def replay(n, seed=0, pool=20):
    r=random.Random(seed); out=[]
    for i in range(n):
        out.append((r.choice(range(pool)), r.choice(range(pool))))
    return out
ds=load_dataset_samples("hotpotqa","validation",n=140)
q=[e["question"] for e in ds]
# validate on every KV mismatched run that logged donors
import glob
for f in sorted(glob.glob("results/run_*/experiment_results.json")):
    R=json.load(open(f)); R=R.get("results",R)
    for cfg,v in R.items():
        if not cfg.endswith("audit_mismatched") or cfg.startswith("text"): continue
        ps=v["per_sample"]
        if "donor_question" not in ps[0]["audit_logs"][0]: continue
        n=len(ps)
        for seed in range(4):
            rp=replay(n,seed); ok=0; tot=0
            for p,(a,b) in zip(sorted(ps,key=lambda x:x["idx"]),rp):
                lg={x["agent_idx"]:x["donor_question"] for x in p["audit_logs"]}
                tot+=2; ok+=(lg[1]==q[n+a])+(lg[2]==q[n+b])
            if ok==tot: print(os.path.basename(os.path.dirname(f)),cfg,"n=",n,"MATCH seed",seed); break
        else: print(os.path.basename(os.path.dirname(f)),cfg,"n=",n,"no seed 0-3 matches")
