import json,sys,glob,os
for root in sys.argv[1:]:
  for f in sorted(glob.glob(os.path.join(root,"**","*_A_nopass_audit_length_matched*_b1_seed0.jsonl"),recursive=True)):
    last={}
    for l in open(f,encoding="utf-8"):
        r=json.loads(l); last[r["qid"]]=r
    rec=[];inrun=[]
    for r in last.values():
        d=r.get("b1_donor") or {}
        e=d.get("2") or d.get(2)
        if e and "donor_cache_len" in e:
            rec.append(e["donor_cache_len"]/e["target_cache_len"])
        for a in r.get("audit_logs") or []:
            if isinstance(a,dict) and a.get("agent_idx")==2 and a.get("target_cache_len"):
                d2=(e or {}).get("target_cache_len")
                if d2: inrun.append(a["target_cache_len"]/d2)
    if rec:
        print(os.path.basename(os.path.dirname(f))[:14], os.path.basename(f)[:40], "hop2 donor/REAL-arm:", f"[{min(rec):.3f},{max(rec):.3f}] n={len(rec)}", " wrong-run own hop2 len / real-arm:", f"[{min(inrun):.3f},{max(inrun):.3f}]")
