import os  # paths are relative to this file (docs/reassessment/phase0/)
import os, sys, json
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_DATASETS_OFFLINE"]="1"
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))); sys.path.insert(0,".")
from lakv.recursive_pipeline import load_hotpotqa_structured, split_passages, CHILD_SYSTEM_PROMPT
from transformers import AutoTokenizer
from scipy.stats import binomtest
tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
def plen(q,group):
    u="Passages:\n"+"\n\n".join(group)+f"\n\nQuestion: {q}"
    t=tok.apply_chat_template([{"role":"system","content":CHILD_SYSTEM_PROMPT},{"role":"user","content":u}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return len(tok(t,add_special_tokens=False)["input_ids"])
def mc(a,b):
    n10=sum(x and not y for x,y in zip(a,b)); n01=sum(y and not x for x,y in zip(a,b))
    return n10,n01,(binomtest(min(n10,n01),n10+n01).pvalue if n10+n01 else 1.0)
for run in sys.argv[1:]:
    d=json.load(open(f"results/{run}/transcripts.json")); A=d["args"]; n=A["n"]; nho=A.get("n_held_out",20)
    data=load_hotpotqa_structured(split=A.get("split","validation"), n=n+nho)
    byq={it["question"]:it for it in data}
    r=d["records"]; mis=r["kv_audit_mismatched"]; drop={x["idx"]:x for x in r.get("kv_audit_dropped",[])}
    G={}
    for x in mis:
        it=data[x["idx"]]; groups=split_passages(it["passages"],2)
        stat=[]
        for ci,lg in enumerate(x["audit_logs"]):
            Lt=plen(it["question"],groups[ci])+len(tok(x["child_texts"][ci],add_special_tokens=False)["input_ids"])  # approx +-1
            dit=byq[lg["donor_question"]]; dg=split_passages(dit["passages"],2)
            lo=plen(dit["question"],dg[ci])+1; hi=plen(dit["question"],dg[ci])+256
            stat.append("P" if hi<Lt-2 else ("T" if lo>Lt+2 else "?"))
        k="any child surely padded" if "P" in stat else ("both surely truncated" if stat==["T","T"] else "ambiguous")
        G.setdefault(k,[]).append((drop[x["idx"]]["em"] if drop else None, x["em"]))
    print(run, "n=",n, "aggregator_sees_passages=",A.get("aggregator_sees_passages"))
    for k,v in G.items():
        mm=[b for _,b in v]
        if drop:
            dd=[a for a,_ in v]; b,c,p=mc(dd,mm)
            print(f"   {k:26s} n={len(v):3d} dropped={sum(dd)/len(v):.2f} mism={sum(mm)/len(v):.2f} b={b} c={c} p={p:.2g}")
        else:
            print(f"   {k:26s} n={len(v):3d} mism={sum(mm)/len(v):.2f}")
