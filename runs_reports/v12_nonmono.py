"""[POST-HOC] Real accuracy by hidden level on HotpotQA (overnight 2 saved runs) and 2Wiki (overnight 11), paired exact McNemar
between levels. The contrasts were chosen after seeing that real accuracy is not monotone in the number of hidden passages.
Both datasets: levels = visible A, hidegold1, hidegold2, all hidden (A_nopass). Real arm only, plus dropped arm for context."""
import glob, json, sys
sys.path.insert(0, 'C:/Users/Student5/Projects/LAKV_wt/matched-donor')
from lakv.stats import mcnemar_test
M = 'C:/Users/Student5/Projects/LAKV/results/'
W = 'C:/Users/Student5/Projects/LAKV_wt/'
def load(p): return json.load(open(sorted(glob.glob(p))[-1], encoding='utf-8'))
ok = lambda s: bool(s['correct']) and str(s['correct']) != 'False'
S = lambda d, c: {int(s['idx']): s for s in d[c]['per_sample']}
def levels(sets):
    out = {}
    for name, (d, c) in sets.items(): out[name] = S(d, c)
    return out
def table(title, real, drop):
    print('==', title)
    for tag, L in (('real', real), ('dropped', drop)):
        ids = sorted(set.intersection(*[set(v) for v in L.values()]))
        print(f" {tag}: n={len(ids)} acc by level: " + ', '.join(f"{k} {100*sum(ok(v[i]) for i in ids)/len(ids):.0f}%" for k, v in L.items()))
        pairs = [('all', 'gold2'), ('all', 'gold1'), ('visible', 'gold2'), ('visible', 'gold1'), ('gold1', 'gold2'), ('visible', 'all')]
        for a, b in pairs:
            la = [{'idx': i, 'correct': ok(L[a][i])} for i in ids]; lb = [{'idx': i, 'correct': ok(L[b][i])} for i in ids]
            m = mcnemar_test(la, lb); d = 100 * (sum(x['correct'] for x in la) - sum(x['correct'] for x in lb)) / len(ids)
            print(f"   {tag} {a} vs {b}: {d:+.1f}pp p={m.p_value:.3g} ({m.n_a_only} vs {m.n_b_only})")
# HotpotQA: visible A and A_audit_dropped from run_20261009_113254; all-hidden from run_20261011_122408; gold levels from necessity_gold
hv = load(M + 'run_20261009_113254/experiment_results.json'); hn = load(M + 'run_20261011_122408/experiment_results.json')
hg = load(W + 'relay-necessity-curve/results/necessity_gold/run_*/experiment_results.json')
table('HotpotQA Qwen2.5 (overnight 2 runs)',
      levels({'visible': (hv, 'A'), 'gold1': (hg, 'A_hidegold1'), 'gold2': (hg, 'A_hidegold2'), 'all': (hn, 'A_nopass')}),
      levels({'visible': (hv, 'A_audit_dropped'), 'gold1': (hg, 'A_hidegold1_audit_dropped'), 'gold2': (hg, 'A_hidegold2_audit_dropped'), 'all': (hn, 'A_nopass_audit_dropped')}))
tw = load(W + 'matched-donor/results/v11_2wiki_q25/run_*/experiment_results.json')
table('2WikiMultihopQA Qwen2.5 (overnight 11)',
      levels({'visible': (tw, 'A'), 'gold1': (tw, 'A_hidegold1'), 'gold2': (tw, 'A_hidegold2'), 'all': (tw, 'A_nopass')}),
      levels({'visible': (tw, 'A_audit_dropped'), 'gold1': (tw, 'A_hidegold1_audit_dropped'), 'gold2': (tw, 'A_hidegold2_audit_dropped'), 'all': (tw, 'A_nopass_audit_dropped')}))
