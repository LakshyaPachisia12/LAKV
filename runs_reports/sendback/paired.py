"""python paired.py "<new_results_glob>" <new_cfg> <baseline_json> <baseline_cfg> [<baseline_cfg> ...]   (run from a tree that has lakv/)"""
import glob, json, sys
sys.path.insert(0, ".")
from lakv.stats import mcnemar_test
new_glob, new_cfg, base_file, *base_cfgs = sys.argv[1:]
new = json.load(open(sorted(glob.glob(new_glob))[-1], encoding="utf-8"))[new_cfg]["per_sample"]
base = json.load(open(base_file, encoding="utf-8"))
n_skip = sum(1 for s in new if s.get("skipped"))
print(f"{new_cfg}: {len(new)} samples, {n_skip} skipped ({100*n_skip/max(len(new),1):.0f}%)")
for bc in base_cfgs:
    b = {s["idx"]: s for s in base[bc]["per_sample"]}
    pairs = [(b[s["idx"]], s) for s in new if s["idx"] in b and not s.get("skipped")]
    pa, pb = [x for x, _ in pairs], [y for _, y in pairs]
    m = mcnemar_test(pa, pb)
    acc = lambda ps: 100 * sum(bool(x["correct"]) for x in ps) / max(len(ps), 1)
    print(f"  {bc:28s} vs {new_cfg}: n_pairs={len(pairs):3d}  acc {acc(pa):5.1f}% vs {acc(pb):5.1f}%  "
          f"diff {acc(pb)-acc(pa):+6.1f} pp  McNemar p={m.p_value:.3g}  (baseline-only {m.n_a_only}, new-only {m.n_b_only})")
