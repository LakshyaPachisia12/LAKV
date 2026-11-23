import json, glob, sys, random
sys.path.insert(0, 'C:/Users/Student5/Projects/LAKV_wt/matched-donor')
from lakv.stats import mcnemar_test
W = 'C:/Users/Student5/Projects/LAKV_wt/matched-donor/results/'
L = lambda p: json.load(open(sorted(glob.glob(p))[-1], encoding='utf-8'))
LM = 'A_nopass_audit_length_matched'
ref = L(W + 'v12_2wiki_mistral/run_*/experiment_results.json')
runs = {0: L(W + 'v13_1d_mistral_2wiki/run_*/experiment_results.json'), 1: L(W + 'v16_s5_seed1/run_*/experiment_results.json'), 2: L(W + 'v16_s5_seed2/run_*/experiment_results.json')}
ok = lambda s: bool(s['correct']) and str(s['correct']) != 'False'
S = lambda d, c: {int(s['idx']): ok(s) for s in d[c]['per_sample'] if not s.get('skipped')}
real, drop = S(ref, 'A_nopass'), S(ref, 'A_nopass_audit_dropped')
def cmp(a, b):
    ids = sorted(set(a) & set(b)); m = mcnemar_test([{'idx': i, 'correct': a[i]} for i in ids], [{'idx': i, 'correct': b[i]} for i in ids])
    return f"{100*(sum(a[i] for i in ids)-sum(b[i] for i in ids))/len(ids):+6.1f}pp p={m.p_value:.3g} ({m.n_a_only}/{m.n_b_only}) n={len(ids)}"
print("seed | scored skipped | LM acc | vs real | vs dropped   (donor draw differs by seed; seed 0 = overnight 13 cell 1d)")
D = {}
for s, d in runs.items():
    a = S(d, LM); D[s] = a; nsk = sum(1 for x in d[LM]['per_sample'] if x.get('skipped'))
    ids = sorted(a)
    print(f" {s}   | {len(a)} {nsk} | {100*sum(a.values())/len(a):5.1f}% | {cmp(a, real)} | {cmp(a, drop)}   (real {100*sum(real[i] for i in ids)/len(ids):.1f}, dropped {100*sum(drop[i] for i in ids)/len(ids):.1f} on same qs)")
for x, y in ((0, 1), (0, 2), (1, 2)):
    ids = sorted(set(D[x]) & set(D[y])); same = sum(D[x][i] == D[y][i] for i in ids)
    print(f"seed {x} vs seed {y}: LM per-question correctness agrees on {same}/{len(ids)}; {cmp(D[x], D[y])}")
# donor draws: print donor idx per question if recorded
for s, d in runs.items():
    ps = d[LM]['per_sample'][:3]; print(f"seed {s} sample donor fields:", {k: v for k, v in ps[0].items() if 'donor' in k.lower()})
