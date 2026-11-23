"""Overnight 11 analysis. usage: python v11_analysis.py <results subdir under matched-donor/results> [tag]
Prints per-arm accuracy/time, exact McNemar vs dropped and vs real (paired by idx, discordant counts), masked vs unmasked,
and the necessity curve (real minus dropped by hidden level). Works with whichever arms exist in the run."""
import sys, glob, json
import numpy as np
sys.path.insert(0, 'C:/Users/Student5/Projects/LAKV_wt/matched-donor')
from lakv.stats import mcnemar_test
sub = sys.argv[1]
d = json.load(open(sorted(glob.glob(f'C:/Users/Student5/Projects/LAKV_wt/matched-donor/results/{sub}/run_*/experiment_results.json'))[-1], encoding='utf-8'))
cfgs = [c for c in d if not c.startswith('_') and isinstance(d[c], dict) and 'per_sample' in d[c]]
S = lambda c: {int(s['idx']): s for s in d[c]['per_sample']}
ok = lambda s: bool(s['correct']) and str(s['correct']) != 'False'
def mc(a, b):
    A, B = S(a), S(b); ids = sorted(set(A) & set(B))
    la = [{'idx': i, 'correct': ok(A[i])} for i in ids]; lb = [{'idx': i, 'correct': ok(B[i])} for i in ids]
    m = mcnemar_test(la, lb); na = sum(x['correct'] for x in la); nb = sum(x['correct'] for x in lb)
    return f"{100*(na-nb)/len(ids):+.1f}pp p={m.p_value:.3g} ({m.n_a_only} vs {m.n_b_only})", 100 * (na - nb) / len(ids), m.p_value
print("== per-arm (config, n, correct, acc, s/q, skipped, status)")
for c in cfgs:
    ps = d[c]['per_sample']; n = len(ps); k = sum(ok(s) for s in ps)
    print(f"{c:42s} n={n:3d} {k:3d} {100*k/n:5.1f}%  {np.mean([s['latency_s'] for s in ps]):5.1f} s/q  skipped={sum(1 for s in ps if s.get('skipped'))}  {d[c]['summary'].get('status','')}")
P = 'A_nopass'
if P in d and P + '_audit_dropped' in d:
    print(f"\n== hidden setting ({P}); real vs dropped: {mc(P, P+'_audit_dropped')[0]}")
    for nm in ('pad10', 'pad10_maskzero', 'fill15', 'fill15_maskzero'):
        c = f'{P}_audit_real_{nm}'
        if c in d:
            print(f"{nm:16s} vs dropped {mc(c, P+'_audit_dropped')[0]:42s} | vs real {mc(c, P)[0]}")
    for u in ('pad10', 'fill15'):
        a, b = f'{P}_audit_real_{u}_maskzero', f'{P}_audit_real_{u}'
        if a in d and b in d:
            print(f"{u} masked vs unmasked {mc(a, b)[0]}")
print("\n== necessity curve (real minus dropped by hidden level; receivers' view)")
rows = []
levels = [('0 (visible A)', 'A', 'A_audit_dropped'), ('1 gold hidden', 'A_hidegold1', 'A_hidegold1_audit_dropped'),
          ('2 gold hidden', 'A_hidegold2', 'A_hidegold2_audit_dropped'), ('all hidden (A_nopass)', P, P + '_audit_dropped')]
for nm, r, dr in levels:
    if r in d and dr in d:
        A, B = S(r), S(dr); ids = sorted(set(A) & set(B))
        ra = 100 * np.mean([ok(A[i]) for i in ids]); da = 100 * np.mean([ok(B[i]) for i in ids])
        txt, diff, p = mc(r, dr)
        print(f"{nm:24s} real {ra:5.1f}%  dropped {da:5.1f}%  real-dropped {txt}")
for c in ('A_hidegold1', 'A_hidegold2'):
    if c in d:
        hs = [s['hide'] for s in d[c]['per_sample'] if s.get('hide')]
        if hs:
            ng = [h['n_gold'] for h in hs]
            print(f"{c}: questions with 2 gold {sum(1 for x in ng if x==2)}, 4 gold {sum(1 for x in ng if x==4)}; mean gold hidden {np.mean([h['n_gold_hidden'] for h in hs]):.2f}; mean passages hidden {np.mean([h['n_hidden'] for h in hs]):.2f}")
# real vs dropped identical hidden sets
for lvl in (1, 2):
    r, dr = f'A_hidegold{lvl}', f'A_hidegold{lvl}_audit_dropped'
    if r in d and dr in d:
        same = all((x.get('hide') or {}).get('hidden_idx') == (y.get('hide') or {}).get('hidden_idx')
                   for x, y in zip(sorted(d[r]['per_sample'], key=lambda s: s['idx']), sorted(d[dr]['per_sample'], key=lambda s: s['idx'])))
        print(f"hidegold{lvl}: real and dropped arms hid identical passages for every question: {same}")
