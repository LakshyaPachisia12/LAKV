import os  # paths are relative to this file (docs/reassessment/phase0/)
"""CPU mechanistic probe for H4 (zero padding). Small local models only.
Cache = forward pass over a Reasoner-style prompt (passages + question; no generation, to keep it CPU-cheap).
Receiver = Finalizer prompt with passages, as in the chain. Conditions separate the zero block from the position gap."""
import os, sys, math, torch
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_DATASETS_OFFLINE"]="1"
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))); sys.path.insert(0,".")
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
from run import load_dataset_samples
from lakv.pipeline import PROMPT_SETS
torch.manual_seed(0); torch.set_num_threads(os.cpu_count())
MODEL=sys.argv[1]; NITEMS=int(sys.argv[2]) if len(sys.argv)>2 else 6
tok=AutoTokenizer.from_pretrained(MODEL)
model=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation="eager").eval()
S=PROMPT_SETS["hotpotqa"]
def ids(sysp,q):
    t=tok.apply_chat_template([{"role":"system","content":sysp},{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return tok(t,return_tensors="pt",add_special_tokens=False)["input_ids"]
def mkcache(kv):
    c=DynamicCache()
    for i,(k,v) in enumerate(kv): c.update(k.clone(),v.clone(),i)
    return c
def legacy(pkv):
    return tuple((l.keys,l.values) for l in pkv.layers) if hasattr(pkv,"layers") else tuple((l[0],l[1]) for l in pkv)
@torch.no_grad()
def run(kv, rec, pos0, zero_span=None, ndec=20):
    kw=dict(input_ids=rec, use_cache=True, output_attentions=zero_span is not None)
    L=0
    if kv is not None:
        L=kv[0][0].shape[2]; kw["past_key_values"]=mkcache(kv)
        kw["attention_mask"]=torch.ones(1,L+rec.shape[1],dtype=torch.long)
    kw["position_ids"]=torch.arange(pos0,pos0+rec.shape[1]).unsqueeze(0)
    out=model(**kw)
    logits=out.logits[0,-1].float()
    zmass=None
    if zero_span is not None:
        a,b=zero_span
        zmass=sum(att[0,:,-1,a:b].sum(-1).mean().item() for att in out.attentions)/len(out.attentions)
    cache=out.past_key_values; cur=pos0+rec.shape[1]; toks=[]; nl=logits
    for _ in range(ndec):
        t=int(nl.argmax());
        if t in (tok.eos_token_id,): break
        toks.append(t)
        o=model(input_ids=torch.tensor([[t]]),past_key_values=cache,position_ids=torch.tensor([[cur]]),use_cache=True)
        cache=o.past_key_values; nl=o.logits[0,-1]; cur+=1
    return logits, zmass, tok.decode(toks)
def kl(p_logits,q_logits):
    p=torch.log_softmax(p_logits,-1); q=torch.log_softmax(q_logits,-1)
    return float((p.exp()*(p-q)).sum())
ds=load_dataset_samples("hotpotqa","validation",n=NITEMS)
import collections; agg=collections.defaultdict(list)
for e in ds:
    src=ids(S[0],e["question"]); rec=ids(S[2],e["question"])
    with torch.no_grad(): kv=legacy(model(input_ids=src,use_cache=True).past_key_values)
    L=kv[0][0].shape[2]
    ref,_,ref_txt=run(kv,rec,L)
    conds={"dropped":(None,0,None)}
    for Z in (64,512,2048):
        zkv=tuple((torch.cat([k,torch.zeros(k.shape[0],k.shape[1],Z,k.shape[3])],2),torch.cat([v,torch.zeros(v.shape[0],v.shape[1],Z,v.shape[3])],2)) for k,v in kv)
        conds[f"zero_tail+gap Z={Z} (as in code)"]=(zkv,L+Z,(L,L+Z))
        conds[f"zero_tail no gap Z={Z}"]=(zkv,L,(L,L+Z))
        conds[f"gap only Z={Z}"]=(kv,L+Z,None)
    for name,(ckv,p0,zs) in conds.items():
        lg,zm,txt=run(ckv,rec,p0,zs)
        agg[name].append((kl(ref,lg), zm, txt.strip()==ref_txt.strip()))
    print("item done, L=",L,"real answer:",ref_txt.strip()[:60].replace("\n"," "),flush=True)
    print("\nMODEL",MODEL,"items:",len(agg["dropped"]))
    print(f"{'condition':38s} meanKL(real||cond)  zero-block attn mass  same 20-token output as real")
    for name,v in agg.items():
        zm=[x[1] for x in v if x[1] is not None]
        print(f"{name:38s} {sum(x[0] for x in v)/len(v):10.3f}   {('%.3f'%(sum(zm)/len(zm))) if zm else '   -  ':>12s}   {sum(x[2] for x in v)}/{len(v)}", flush=True)
