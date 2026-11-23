"""Region-ablation analysis. usage: python v9_region_analysis.py <results subdir under worktree/results> <real_run_dir> <real_cfg> <drop_cfg> [tag]
Baselines are taken from the saved run (same idx). Reports accuracy, exact McNemar vs dropped and vs real with
discordant counts, per-arm time, plus the two arms against each other."""
import sys, random, glob, json
sys.path.insert(0, 'C:/Users/Student5/Projects/LAKV_runs')
from v8lib import *
import numpy as np
sub, base, rcfg, dcfg = sys.argv[1:5]
d = run(sub)
b = run(base)
R = S(b, rcfg); D = S(b, dcfg)
arms = {'passage_region_only': 'A_nopass_region_passages_only', 'reasoning_region_only': 'A_nopass_region_reasoning_only'}
tot = {}
for name, c in arms.items():
    x = S(d, c); tot[name] = x
    ids = sorted(set(x) & set(R))
    print(f"{name} ({c}): n={len(x)} acc={acc(d, c)} s/q={np.mean([x[i]['latency_s'] for i in x]):.1f} MB={d[c]['summary']['mean_compressed_mb']:.0f} layers={d[c]['summary']['mean_layers_transmitted']}")
    print('   vs dropped', mc(x, D)); print('   vs real   ', mc(x, R))
    n_hid = [l['mask_n_hidden'] for i in x for l in x[i]['audit_logs'] if l.get('mode') == 'region' and l['agent_idx'] == 2]
    n_len = [l['cache_len'] for i in x for l in x[i]['audit_logs'] if l.get('mode') == 'region' and l['agent_idx'] == 2]
    print(f"   finalizer cache: mean len {np.mean(n_len):.0f}, mean hidden {np.mean(n_hid):.0f} ({100*np.mean(n_hid)/np.mean(n_len):.0f}%)")
print('passage-only vs reasoning-only', mc(tot['passage_region_only'], tot['reasoning_region_only']))
print('baselines in saved run: real', acc(b, rcfg), 'dropped', acc(b, dcfg))
rng = random.Random(0)
for name in arms:
    x = tot[name]; print('==', name)
    for i in rng.sample(sorted(x), 8):
        print(f"   {i:2d} gold={x[i]['gold']!r:30.30} | {(x[i]['raw_answer'] or '').replace(chr(10), ' ')[:110]!r} | {x[i]['correct']}")
# crude garbling/abstention counters on the final answer
import re
ab = re.compile(r"(not (enough|sufficient)|cannot (be )?determin|do(es)? not (provide|contain|mention|state)|no information|unable to)", re.I)
for name in arms:
    x = tot[name]; print(name, 'approx abstention-like finals:', sum(bool(ab.search(x[i]['raw_answer'] or '')) for i in x), '/', len(x),
                          '| empty/unparsed:', sum(1 for i in x if not x[i]['predicted']))
