import glob, json, sys
sys.path.insert(0, '.')
from lakv.stats import mcnemar_test

new = json.load(open(sorted(glob.glob('results/rlm_lm/run_*/transcripts.json'))[-1], encoding='utf-8'))
base = json.load(open('C:/Users/Student5/Projects/LAKV/results/rlm_kv_check/run_20260916_203322/transcripts.json', encoding='utf-8'))
NR, BR = new['records'], base['records']
lm = {r['idx']: r for r in NR['kv_audit_length_matched']}
kvn = {r['idx']: r for r in NR['kv']}
n_skip = sum(1 for r in lm.values() if r.get('skipped'))
print(f"length_matched: {len(lm)} sessions, {n_skip} skipped ({100*n_skip/len(lm):.0f}%){'  ** ABOVE 30% FLAG **' if n_skip/len(lm) > .3 else ''}")
acc = lambda rs, key='em': 100 * sum(bool(r[key]) for r in rs) / max(len(rs), 1)
ok = [r for r in lm.values() if not r.get('skipped')]
print(f"new run n=100: kv EM {acc(kvn.values()):.1f}%   length_matched full-n (skips wrong) {100*sum(bool(r['em']) for r in ok)/len(lm):.1f}%   length_matched non-skipped ({len(ok)}) {acc(ok):.1f}%")

# reproducibility: new kv vs baseline kv on idx 0-49
bk = {r['idx']: r for r in BR['kv']}
same = sum(1 for i in bk if i in kvn and kvn[i]['raw_answer'] == bk[i]['raw_answer'])
print(f"reproducibility: new `kv` vs saved `kv` raw_answer identical on {same}/{len(bk)} sessions (idx 0-49); EM new {acc([kvn[i] for i in bk]):.1f}% vs saved {acc(bk.values()):.1f}%")


def row(label, A, B, key):
    ids = [i for i in B if i in A and not A[i].get('skipped')]
    pa = [{'idx': i, 'correct': bool(A[i][key])} for i in ids]
    pb = [{'idx': i, 'correct': bool(B[i][key])} for i in ids]
    m = mcnemar_test(pb, pa)   # (baseline arm, length_matched)
    a = lambda p: 100 * sum(x['correct'] for x in p) / max(len(p), 1)
    print(f"  {label:28s} n_pairs={len(ids):3d}  {a(pb):5.1f}% vs lm {a(pa):5.1f}%  diff(lm-base) {a(pa)-a(pb):+6.1f}pp  p={m.p_value:.3g}  (base-only {m.n_a_only}, lm-only {m.n_b_only})")


print("\nEM, length_matched vs saved baseline run_20260916_203322 arms (same idx 0-49, non-skipped):")
for c in ('kv', 'text', 'kv_audit_zeroed', 'kv_audit_random', 'kv_audit_mismatched'):
    row(c + (' (real, saved)' if c == 'kv' else ''), lm, {r['idx']: r for r in BR[c]}, 'em')
print("\nEM, length_matched vs same-run real `kv` (all 100, non-skipped):")
row('kv (real, this run)', lm, kvn, 'em')
for r in list(lm.values()) + list(kvn.values()) + [x for c in BR for x in BR[c]]:
    r['finished'] = not r.get('hit_max_turns', False)
print("\nFinished-without-timeout (behavioural proxy used in the paper), length_matched vs baselines:")
for c in ('kv', 'text', 'kv_audit_zeroed', 'kv_audit_random', 'kv_audit_mismatched'):
    row(c, lm, {r['idx']: r for r in BR[c]}, 'finished')
row('kv (this run, 100)', lm, kvn, 'finished')
print("\ntimeouts: lm", sum(1 for r in ok if r['hit_max_turns']), "/", len(ok), " real(100)", sum(1 for r in kvn.values() if r['hit_max_turns']), "/100;  saved mismatched", sum(1 for r in BR['kv_audit_mismatched'] if r['hit_max_turns']), "/50")
pt = new['length_matched_pool_timing']
print("\npool:", {k: v for k, v in pt.items() if k != 'regions_per_session'})
lat = lambda rs: sum(r['latency_s'] for r in rs if 'latency_s' in r) / max(sum(1 for r in rs if 'latency_s' in r), 1)
print(f"mean s/session: kv {lat(kvn.values()):.1f}  length_matched {lat(lm.values()):.1f}")
