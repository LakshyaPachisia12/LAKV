import os  # paths are relative to this file (docs/reassessment/phase0/)
import json,glob,os
for f in sorted(glob.glob('results/run_*/experiment_results.json')):
    try: d=json.load(open(f))
    except Exception: continue
    R=d.get('results',d)
    if not isinstance(R,dict): continue
    meta={k:v for k,v in d.items() if k!='results'}
    model=str(meta.get('model') or meta.get('args',{}).get('model','') if isinstance(meta.get('args',{}),dict) else '')
    for k,v in R.items():
        if not isinstance(v,dict): continue
        ps=v.get('per_sample') or []
        if ps and 'idx' in ps[0]:
            mx=max(p['idx'] for p in ps)
            print(os.path.basename(os.path.dirname(f)), k, len(ps), 'maxidx',mx, model[-30:])
