import glob, json, random, sys
import numpy as np
sys.path.insert(0, '.')
from lakv.stats import mcnemar_test

new = json.load(open(sorted(glob.glob('results/dose_p1/run_*/experiment_results.json'))[-1], encoding='utf-8'))
base = json.load(open('C:/Users/Student5/Projects/LAKV/results/run_20261011_122408/experiment_results.json', encoding='utf-8'))
S = lambda d, c: {s['idx']: s for s in d[c]['per_sample']}
real, drop = S(base, 'A_nopass'), S(base, 'A_nopass_audit_dropped')
idxs = sorted(real)
pc = lambda D: np.array([bool(D[i]['correct']) for i in idxs], float)
arms = [c for c in new if isinstance(new[c], dict) and 'per_sample' in new[c]]
print(f"baseline (saved, n={len(idxs)}): real {100*pc(real).mean():.1f}%  dropped {100*pc(drop).mean():.1f}%")
res = {}
print(f"\n{'arm':32s} {'n':>3} {'acc':>6} | vs dropped: diff  p   (arm-only/drop-only) | vs real: diff  p   (arm-only/real-only) | s/q  | oom")
for c in arms:
    A = S(new, c)
    ok = [i for i in idxs if i in A and not A[i].get('skipped')]
    a = [{'idx': i, 'correct': bool(A[i]['correct'])} for i in ok]
    rows = []
    for nm, B in (('dropped', drop), ('real', real)):
        b = [{'idx': i, 'correct': bool(B[i]['correct'])} for i in ok]
        m = mcnemar_test(a, b)
        rows.append((nm, 100 * (np.mean([x['correct'] for x in a]) - np.mean([x['correct'] for x in b])), m.p_value, m.n_a_only, m.n_b_only))
    lat = np.mean([A[i]['latency_s'] for i in ok])
    print(f"{c:32s} {len(ok):3d} {100*np.mean([x['correct'] for x in a]):5.1f}% | {rows[0][1]:+6.1f}pp p={rows[0][2]:.3g} ({rows[0][3]}/{rows[0][4]}) | {rows[1][1]:+6.1f}pp p={rows[1][2]:.3g} ({rows[1][3]}/{rows[1][4]}) | {lat:5.1f} | {new[c]['summary'].get('oom_skipped', 0)}")
    res[c] = (A, np.array([bool(A[i]['correct']) for i in idxs], float))

print("\nrandom 10-answer samples for the coherence read (seed 0), full text first 200 chars:")
rng = random.Random(0)
for c in arms:
    print("==", c)
    for i in rng.sample(idxs, 10):
        a = (res[c][0][i]['raw_answer'] or '').replace('\n', ' ')
        print(f"   idx {i:2d} len {len(a):4d} | {a[:200]}")


def curve(op, doses):
    pts = [(0, pc(real))] + [(d, res[f'A_nopass_audit_real_{op}{d}'][1]) for d in doses if f'A_nopass_audit_real_{op}{d}' in res]
    return pts


def slope_and_cross(pts, level, B=10000, seed=0):
    xs = np.array([p[0] for p in pts], float)
    Y = np.stack([p[1] for p in pts])            # [doses, questions]
    rng = np.random.default_rng(seed)
    n = Y.shape[1]
    slopes, crosses = [], []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        ys = Y[:, ix].mean(1)
        slopes.append(np.polyfit(xs, ys, 1)[0])
        crosses.append(interp_cross(xs, ys, level))
    return np.polyfit(xs, Y.mean(1), 1)[0], np.percentile(slopes, [2.5, 97.5]), interp_cross(xs, Y.mean(1), level), crosses


def interp_cross(xs, ys, level):
    for k in range(1, len(xs)):
        if ys[k - 1] > level >= ys[k]:
            return float(xs[k - 1] + (ys[k - 1] - level) / (ys[k - 1] - ys[k]) * (xs[k] - xs[k - 1]))
    return float('nan') if ys[-1] > level else float(xs[0])  # nan: never falls to level in range


level = pc(drop).mean()
print(f"\ndropped level (same idx): {100*level:.1f}%")
for op, doses in (('pad', (5, 7, 10)), ('fill', (10, 15, 25)), ('trunc', (25, 50))):
    pts = curve(op, doses)
    if len(pts) < 3:
        print(op, 'too few arms for a slope'); continue
    s, ci, cross, cr = slope_and_cross(pts, level)
    cr = np.array([c for c in cr if not np.isnan(c)])
    ys = [f"{p[0]}%:{100*p[1].mean():.1f}" for p in pts]
    print(f"{op:6s} accuracy by dose [{', '.join(ys)}]  OLS slope {100*s:+.2f} pp per +1% dose, bootstrap 95% CI [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] "
          f"| dose where accuracy reaches the dropped level (linear interp, incl. 0% = real): {cross:.1f}%"
          + (f"  boot 95% [{np.percentile(cr,2.5):.1f}, {np.percentile(cr,97.5):.1f}] ({len(cr)}/10000 resamples cross)" if len(cr) else '  (no crossing within the tested range)'))
