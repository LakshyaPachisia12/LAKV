import json, glob
from v8lib import mc, corr
WT='C:/Users/Student5/Projects/LAKV_wt/matched-donor/results/'
def tr(p): return json.load(open(p, encoding='utf-8'))['records']
def R(recs, ch): return {r['idx']: dict(correct=r['em'], skipped=r.get('skipped')) for r in recs[ch]}
f = tr(WT+'fanin_lm/run_20261117_114055/transcripts.json')
print({c: len(v) for c,v in f.items()}, [ (c,[k for k in v[0] if 'skip' in k]) for c,v in f.items()])
kv,dr,lm,sc = (R(f,c) for c in ('kv','kv_audit_dropped','kv_audit_length_matched','kv_audit_shift_control'))
ns = sorted(i for i,s in lm.items() if not s['skipped'] and lm[i] is not None)
print('R24 non-skipped', len(ns), 'skipped', sorted(set(lm)-set(ns)))
print(' LM vs real', mc(lm,kv,ns)); print(' LM vs dropped', mc(lm,dr,ns)); print(' real vs dropped (same 95)', mc(kv,dr,ns)); print(' shift vs real', mc(sc,kv,ns)); print(' shift vs dropped', mc(sc,dr,ns)); print(' LM vs shift', mc(lm,sc,ns))
print(' full100 real vs dropped', mc(kv,dr))
old = tr('C:/Users/Student5/Projects/LAKV/results/recursive_poc_check/run_20261009_125426/transcripts.json')
print(' old channels', {c: len(v) for c,v in old.items()})
okv=R(old,'kv'); od=R(old,'kv_audit_dropped'); om=R(old,'kv_audit_mismatched')
print('R22 real vs dropped', mc(okv,od)); print(' real vs padded', mc(okv,om)); print(' padded vs dropped', mc(om,od)); print(' kv new == old', all(okv[i]['correct']==kv[i]['correct'] for i in okv))
print(' LM vs old padded (95)', mc(lm,om,ns))
