import glob, json, random, sys
import numpy as np
sys.path.insert(0, '.')
from lakv.stats import mcnemar_test

ld = lambda p: json.load(open(sorted(glob.glob(p))[-1], encoding='utf-8'))
new = ld('results/mask_p1/run_*/experiment_results.json')
unm = ld('results/dose_p1/run_*/experiment_results.json')
base = json.load(open('C:/Users/Student5/Projects/LAKV/results/run_20261011_122408/experiment_results.json', encoding='utf-8'))
S = lambda d, c: {s['idx']: s for s in d[c]['per_sample']}
real, drop = S(base, 'A_nopass'), S(base, 'A_nopass_audit_dropped')
idxs = sorted(real)
pairs = {'A_nopass_audit_real_pad10_maskzero': (unm, 'A_nopass_audit_real_pad10'),
         'A_nopass_audit_real_fill15_maskzero': (unm, 'A_nopass_audit_real_fill15'),
         'A_nopass_audit_real_fill25_maskzero': (unm, 'A_nopass_audit_real_fill25'),
         'A_nopass_audit_mismatched_maskzero': (base, 'A_nopass_audit_mismatched')}
print(f"baselines: real {100*np.mean([bool(real[i]['correct']) for i in idxs]):.1f}%  dropped {100*np.mean([bool(drop[i]['correct']) for i in idxs]):.1f}%")
hdr = f"{'arm':38s} n  acc  | " + " | ".join(f"vs {n}: diff p (arm-only/other-only)" for n in ('dropped', 'real', 'unmasked'))
print(hdr)
A_all = {}
for c, (od, on) in pairs.items():
    if c not in new:
        print(c, 'MISSING'); continue
    A = S(new, c); A_all[c] = A
    ok = [i for i in idxs if i in A and not A[i].get('skipped')]
    a = [{'idx': i, 'correct': bool(A[i]['correct'])} for i in ok]
    out = [f"{c:38s} {len(ok)} {100*np.mean([x['correct'] for x in a]):5.1f}%"]
    for B in (drop, real, S(od, on)):
        b = [{'idx': i, 'correct': bool(B[i]['correct'])} for i in ok]
        m = mcnemar_test(a, b)
        out.append(f"{100*(np.mean([x['correct'] for x in a])-np.mean([x['correct'] for x in b])):+6.1f}pp p={m.p_value:.3g} ({m.n_a_only}/{m.n_b_only})")
    lat = np.mean([A[i]['latency_s'] for i in ok])
    out.append(f"{lat:.1f} s/q")
    nh = [[l.get('mask_n_hidden') for l in A[i].get('audit_logs', []) if 'mask_n_hidden' in l] for i in ok]
    out.append(f"mask_n_hidden present for {sum(1 for x in nh if len(x)==2)}/{len(ok)} (2 hops each)")
    print(" | ".join(out))
print("\nrandom 10-answer samples (seed 0):")
rng = random.Random(0)
for c, A in A_all.items():
    print('==', c)
    for i in rng.sample(idxs, 10):
        print(f"   idx {i:2d} | {(A[i]['raw_answer'] or '').replace(chr(10), ' ')[:200]}")
