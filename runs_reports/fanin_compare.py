import glob, json, sys, statistics as st
sys.path.insert(0, '.')
from lakv.stats import mcnemar_test

new = json.load(open(sorted(glob.glob('results/fanin_lm/run_*/transcripts.json'))[-1], encoding='utf-8'))
base = json.load(open('C:/Users/Student5/Projects/LAKV/results/recursive_poc_check/run_20261009_125426/transcripts.json', encoding='utf-8'))
NR, BR = new['records'], base['records']
D = lambda recs: {r['idx']: r for r in recs}
acc = lambda rs: 100 * sum(bool(r['em']) for r in rs) / max(len(rs), 1)
for c in ('kv', 'kv_audit_dropped', 'kv_audit_length_matched', 'kv_audit_shift_control'):
    rs = NR[c]; sk = sum(1 for r in rs if r.get('skipped')); ok = [r for r in rs if not r.get('skipped')]
    lat = [r['latency_s'] for r in rs if 'latency_s' in r]
    flag = '  ** ABOVE 30% **' if sk / len(rs) > .3 else ''
    print(f"{c:26s} n={len(rs)} skipped {sk} ({100*sk/len(rs):.0f}%){flag}  EM non-skipped {acc(ok):.1f}%  full-n(skips wrong) {100*sum(bool(r['em']) for r in ok)/len(rs):.1f}%  mean F1 {st.mean(r['f1'] for r in ok):.3f}  {st.mean(lat):.1f} s/q")
kvn, dn = D(NR['kv']), D(NR['kv_audit_dropped'])
bk = D(BR['kv'])
same = sum(1 for i in bk if kvn[i]['raw_answer'] == bk[i]['raw_answer'])
print(f"\nreproducibility: new kv vs saved kv identical raw_answer on {same}/100; saved EM {acc(bk.values()):.1f}% new {acc(kvn.values()):.1f}%; saved dropped {acc(BR['kv_audit_dropped']):.1f}% new {acc(dn.values()):.1f}%")


def row(label, A, B, key='em'):
    ids = [i for i in B if i in A and not A[i].get('skipped')]
    pa = [{'idx': i, 'correct': bool(A[i][key])} for i in ids]
    pb = [{'idx': i, 'correct': bool(B[i][key])} for i in ids]
    m = mcnemar_test(pb, pa)
    a = lambda p: 100 * sum(x['correct'] for x in p) / max(len(p), 1)
    print(f"  {label:34s} n_pairs={len(ids):3d}  {a(pb):5.1f}% vs {a(pa):5.1f}%  diff {a(pa)-a(pb):+6.1f}pp  p={m.p_value:.3g}  (other-only {m.n_a_only}, this-only {m.n_b_only})")


for arm in ('kv_audit_length_matched', 'kv_audit_shift_control'):
    A = D(NR[arm])
    print(f"\n{arm} (EM, non-skipped, same idx) vs:")
    row('saved real kv (run_20261009)', A, bk)
    row('saved dropped', A, D(BR['kv_audit_dropped']))
    row('saved OLD PADDED mismatched', A, D(BR['kv_audit_mismatched']))
    row('this-run real kv', A, kvn)
    row('this-run dropped', A, dn)
A = D(NR['kv_audit_length_matched'])
print("\nlength_matched vs shift_control (same run, both non-skipped):")
row('shift_control', A, D(NR['kv_audit_shift_control']))
print("\nreference: saved padded mismatched EM %.1f%%, dropped %.1f%%, real %.1f%% (n=100)" % (acc(BR['kv_audit_mismatched']), acc(BR['kv_audit_dropped']), acc(bk.values())))
