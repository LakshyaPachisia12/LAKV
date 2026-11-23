import sys, random; sys.path.insert(0,'C:/Users/Student5/Projects/LAKV_runs')
from v8lib import *
import numpy as np
b=run('run_20261011_122408'); R=S(b,'A_nopass'); D=S(b,'A_nopass_audit_dropped')
d=run('s8_layers')
for c in ('A_nopass_layers_first3','A_nopass_layers_mid3','A_nopass_layers_last3'):
    x=S(d,c); print(f"{c}: {acc(d,c)} layers={d[c]['summary']['mean_layers_transmitted']} s/q={np.mean([x[i]['latency_s'] for i in x]):.1f} MB={d[c]['summary']['mean_compressed_mb']:.0f}")
    print('   vs dropped', mc(x,D)); print('   vs real', mc(x,R))
c='A_nopass_layers_first3'; print('first vs mid', mc(S(d,c),S(d,'A_nopass_layers_mid3'))); print('mid vs last', mc(S(d,'A_nopass_layers_mid3'),S(d,'A_nopass_layers_last3'))); print('first vs last', mc(S(d,c),S(d,'A_nopass_layers_last3')))
rng=random.Random(0)
for c in ('A_nopass_layers_first3','A_nopass_layers_mid3','A_nopass_layers_last3'):
    x=S(d,c); print('==',c)
    for i in rng.sample(sorted(x),10): print(f"   {i:2d} {(x[i]['raw_answer'] or '').replace(chr(10),' ')[:100]!r}")
