"""python v13_hidecheck.py "<glob>" CFG_REAL CFG_DROPPED : real and dropped hid identical passages for every question."""
import glob, json, sys
d = json.load(open(sorted(glob.glob(sys.argv[1]))[-1], encoding='utf-8'))
def H(c): return {int(s['idx']): (tuple(s['hide']['hidden_idx']), s['hide']['n_gold_hidden']) for s in d[c]['per_sample']}
a, b = H(sys.argv[2]), H(sys.argv[3])
same = sum(1 for i in a if a[i] == b.get(i))
print(f"HIDECHECK {sys.argv[2]} vs {sys.argv[3]}: identical hidden sets {same}/{len(a)}; mean gold hidden {sum(v[1] for v in a.values())/len(a):.2f}")
sys.exit(0 if same == len(a) == len(b) else 1)
