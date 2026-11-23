import glob, json, random, sys
import numpy as np
sys.path.insert(0, '.')
from lakv.stats import mcnemar_test
d = json.load(open(sorted(glob.glob('results/v9_q3_mask/run_*/experiment_results.json'))[-1], encoding='utf-8'))
S = lambda c: {s['idx']: s for s in d[c]['per_sample']}
P = 'A_nopass'
arms = {k: S(v) for k, v in dict(real=P, drop=P+'_audit_dropped', pad=P+'_audit_real_pad10', padm=P+'_audit_real_pad10_maskzero',
        fill=P+'_audit_real_fill15', fillm=P+'_audit_real_fill15_maskzero').items()}
idxs = sorted(arms['real'])
def lst(a): return [{'idx': i, 'correct': bool(arms[a][i]['correct'])} for i in idxs]
acc = lambda a: 100*np.mean([x['correct'] for x in lst(a)])
for a in arms:
    print(f"{a:6s} n={len(arms[a])} acc={acc(a):.1f}% s/q={np.mean([arms[a][i]['latency_s'] for i in idxs]):.1f} skipped={sum(1 for i in idxs if arms[a][i].get('skipped'))}")
def cmp(a, b):
    m = mcnemar_test(lst(a), lst(b))
    print(f"  {a} vs {b}: {acc(a)-acc(b):+.1f}pp p={m.p_value:.3g} ({m.n_a_only}/{m.n_b_only})")
for a in ('pad','padm','fill','fillm'):
    cmp(a,'drop'); cmp(a,'real')
cmp('padm','pad'); cmp('fillm','fill')
cmp('drop','real')
rng = random.Random(0)
for a in ('pad','padm','fill','fillm'):
    print('==', a)
    for i in rng.sample(idxs, 8):
        print(f"  idx {i:2d} | {(arms[a][i]['raw_answer'] or '').replace(chr(10),' ')[:140]}")
