"""python v16_trunc.py NEW_JSON REF_JSON [N] : trunc15 (NEW) vs masked fill15 / real / dropped (REF), paired by idx, first N idx."""
import json, sys, random
sys.path.insert(0, 'C:/Users/Student5/Projects/LAKV_wt/matched-donor')
from lakv.stats import mcnemar_test
new = json.load(open(sys.argv[1], encoding='utf-8')); ref = json.load(open(sys.argv[2], encoding='utf-8'))
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
ok = lambda s: bool(s['correct']) and str(s['correct']) != 'False'
def S(d, c): return {int(s['idx']): ok(s) for s in d[c]['per_sample'] if not s.get('skipped') and int(s['idx']) < N}
T = S(new, 'A_nopass_audit_real_trunc15')
arms = {'fill15_maskzero': S(ref, 'A_nopass_audit_real_fill15_maskzero'), 'real': S(ref, 'A_nopass'), 'dropped': S(ref, 'A_nopass_audit_dropped')}
if 'A_nopass_audit_real_fill15' in ref: arms['fill15 (unmasked)'] = S(ref, 'A_nopass_audit_real_fill15')
def boot(x, B=10000):
    r = random.Random(0); n = len(x); v = sorted(100 * sum(x[r.randrange(n)] for _ in range(n)) / n for _ in range(B)); return v[int(.025*B)], v[int(.975*B)]
print(f"trunc15 n={len(T)} acc={100*sum(T.values())/len(T):.1f}%  skipped={sum(1 for s in new['A_nopass_audit_real_trunc15']['per_sample'] if s.get('skipped'))}")
for k, a in arms.items():
    ids = sorted(set(T) & set(a)); m = mcnemar_test([{'idx': i, 'correct': T[i]} for i in ids], [{'idx': i, 'correct': a[i]} for i in ids])
    d = 100 * (sum(T[i] for i in ids) - sum(a[i] for i in ids)) / len(ids); lo, hi = boot([int(T[i]) - int(a[i]) for i in ids])
    print(f"  trunc15 vs {k:18s} ({k} acc {100*sum(a[i] for i in ids)/len(ids):5.1f}%): {d:+6.1f}pp p={m.p_value:.3g} (trunc-only {m.n_a_only} vs other-only {m.n_b_only}) CI[{lo:+.1f},{hi:+.1f}] n={len(ids)}")
