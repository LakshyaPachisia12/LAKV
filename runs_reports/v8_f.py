import json
from v8lib import mc
WT='C:/Users/Student5/Projects/LAKV_wt/matched-donor/results/'
MAIN='C:/Users/Student5/Projects/LAKV/results/'
def tr(p): return json.load(open(p, encoding='utf-8'))
n = tr(WT+'rlm_lm/run_20261117_104104/transcripts.json'); print(n['args'] if 'args' in n else list(n)); recs=n['records']; print({c:len(v) for c,v in recs.items()}); print({k:v for k,v in recs[list(recs)[0]][0].items() if k not in ('turn_texts','question','raw_answer')})
b = tr(MAIN+'rlm_kv_check/run_20260916_203322/transcripts.json')['records']; print({c:len(v) for c,v in b.items()})
R = lambda recs,ch: {r['idx']: dict(correct=r['em'], skipped=r.get('skipped'), tmo=r.get('hit_max_turns', True)) for r in recs[ch]}
lm=R(recs,'kv_audit_length_matched'); kv=R(recs,'kv')
print('skipped', sorted(i for i,s in lm.items() if s['skipped']))
ns50=[i for i in range(50) if not lm[i]['skipped']]; ns=[i for i in range(100) if not lm[i]['skipped']]
print('n pairs in 0-49', len(ns50), 'all', len(ns))
for c in ('kv','text','kv_audit_zeroed','kv_audit_random','kv_audit_mismatched'):
    B=R(b,c); print('R25 LM vs', c, mc(lm,B,ns50))
print('R25 this-run real vs LM (95)', mc(lm,kv,ns))
print('new kv vs saved kv raw_answer identical 0-49:', sum(1 for i in range(50) if recs['kv'][i]['predicted']==b['kv'][i]['predicted']))
# completion
for c,B in (('kv',R(b,'kv')),('zeroed',R(b,'kv_audit_zeroed')),('random',R(b,'kv_audit_random')),('mism',R(b,'kv_audit_mismatched')),('text',R(b,'text'))):
    A2={i:dict(correct=not lm[i]['tmo']) for i in ns50}; B2={i:dict(correct=not B[i]['tmo']) for i in ns50}
    print('R25 finished LM vs',c, mc(A2,B2,ns50))
