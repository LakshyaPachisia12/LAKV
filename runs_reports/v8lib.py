import glob, json, sys
sys.path.insert(0, 'C:/Users/Student5/Projects/LAKV_wt/matched-donor')
from lakv.stats import mcnemar_test
MAIN = 'C:/Users/Student5/Projects/LAKV/results/'
WT = 'C:/Users/Student5/Projects/LAKV_wt/matched-donor/results/'
def load(path):
    p = path if path.endswith('.json') else path + '/experiment_results.json'
    return json.load(open(p, encoding='utf-8'))
def run(name):
    for r in (MAIN, WT):
        g = glob.glob(r + name + '/experiment_results.json') or glob.glob(r + name + '/run_*/experiment_results.json')
        if g: return load(sorted(g)[-1])
    raise FileNotFoundError(name)
def S(d, c): return {int(s['idx']): s for s in d[c]['per_sample']}
def corr(s): return bool(s['correct']) and str(s['correct']) != 'False'
def acc(d, c): ps = d[c]['per_sample']; return sum(corr(s) for s in ps), len(ps)
def mc(a, b, idxs=None):
    idxs = sorted(set(a) & set(b)) if idxs is None else idxs
    la = [{'idx': i, 'correct': corr(a[i])} for i in idxs]; lb = [{'idx': i, 'correct': corr(b[i])} for i in idxs]
    m = mcnemar_test(la, lb)
    na = sum(x['correct'] for x in la); nb = sum(x['correct'] for x in lb)
    return f"n={len(idxs)} {na}/{len(idxs)}={100*na/len(idxs):.1f}% vs {nb}/{len(idxs)}={100*nb/len(idxs):.1f}% diff {100*(na-nb)/len(idxs):+.1f}pp p={m.p_value:.3g} ({m.n_a_only}/{m.n_b_only})"
def model_of(d):
    L = {c: d[c]['summary'].get('mean_layers_transmitted') for c in d if isinstance(d[c], dict) and 'summary' in d[c]}
    return L
