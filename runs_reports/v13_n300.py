"""Step 2 readout. python v13_n300.py <experiment_results.json | partial.json> [first_n_only]
Per arm: accuracy over scored questions; exact McNemar (lakv.stats) vs dropped and vs real on questions scored in both;
discordant counts (first arm only correct vs second arm only correct); bootstrap 95% CI (10000 resamples, seed 0)
of the paired accuracy difference (arm minus reference, in pp)."""
import json, sys, random
sys.path.insert(0, 'C:/Users/Student5/Projects/LAKV_wt/matched-donor')
from lakv.stats import mcnemar_test
d = json.load(open(sys.argv[1], encoding='utf-8'))
N = int(sys.argv[2]) if len(sys.argv) > 2 else None
R, D = 'A_nopass', 'A_nopass_audit_dropped'
order = [R, D, 'A_nopass_audit_length_matched', 'A_nopass_audit_real_pad10', 'A_nopass_audit_real_pad10_maskzero',
         'A_nopass_audit_real_fill15', 'A_nopass_audit_real_fill15_maskzero']
ok = lambda s: bool(s['correct']) and str(s['correct']) != 'False'
def S(c):
    out = {}
    for s in d[c]['per_sample']:
        if s.get('skipped'): continue
        if N is not None and int(s['idx']) >= N: continue
        out[int(s['idx'])] = ok(s)
    return out
def boot(a, b, ids, B=10000):
    rnd = random.Random(0); n = len(ids); diffs = []
    x = [int(a[i]) - int(b[i]) for i in ids]
    for _ in range(B):
        diffs.append(100 * sum(x[rnd.randrange(n)] for _ in range(n)) / n)
    diffs.sort(); return diffs[int(0.025 * B)], diffs[int(0.975 * B)]
def cmp(a, b, ids):
    la = [{'idx': i, 'correct': a[i]} for i in ids]; lb = [{'idx': i, 'correct': b[i]} for i in ids]
    m = mcnemar_test(la, lb); diff = 100 * (sum(a[i] for i in ids) - sum(b[i] for i in ids)) / len(ids)
    lo, hi = boot(a, b, ids)
    return f"{diff:+6.1f}pp p={m.p_value:.3g} ({m.n_a_only} vs {m.n_b_only}) CI[{lo:+.1f},{hi:+.1f}]"
base = {c: S(c) for c in order if c in d}
print(f"n questions in file: real {len(base[R])}" + (f" (first {N} only)" if N else ""))
for c in order:
    if c not in base: continue
    a = base[c]; nsk = sum(1 for s in d[c]['per_sample'] if s.get('skipped'))
    acc = 100 * sum(a.values()) / len(a)
    lat = d[c]['summary'].get('mean_latency_seconds', float('nan'))
    line = f"{c:38s} n={len(a):3d} skipped={nsk:3d} acc={acc:5.1f}% {lat:5.1f}s/q"
    if c != D and D in base:
        ids = sorted(set(a) & set(base[D])); line += f" | vs dropped: {cmp(a, base[D], ids)}"
    if c != R:
        ids = sorted(set(a) & set(base[R])); line += f" | vs real: {cmp(a, base[R], ids)}"
    print(line)
    if c == 'A_nopass_audit_length_matched':
        ids = sorted(set(a)); ra = 100 * sum(base[R][i] for i in ids) / len(ids); da = 100 * sum(base[D][i] for i in ids) / len(ids)
        print(f"   (on the {len(ids)} non-skipped questions: real {ra:.1f}%, dropped {da:.1f}%)")
