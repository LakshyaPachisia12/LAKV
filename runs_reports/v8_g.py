from v8lib import *
b=run('run_20261011_122408'); R=S(b,'A_nopass'); D=S(b,'A_nopass_audit_dropped'); M=S(b,'A_nopass_audit_mismatched')
d=run('dose_p1'); print('dose configs', list(d))
for c in [k for k in d if k!='_run_metadata']:
    x=S(d,c); print(c, acc(d,c), 'vs dropped', mc(x,D), '| vs real', mc(x,R))
m=run('mask_p1'); u=run('dose_p1')
for c in [k for k in m if k!='_run_metadata']:
    x=S(m,c); un = S(u, c.replace('_maskzero','')) if 'mismatched' not in c else M
    print(c, acc(m,c), 'vs dropped', mc(x,D), '| vs real', mc(x,R), '| vs unmasked', mc(x,un), 'lat', round(m[c]['summary']['mean_latency_seconds'],1))
# slopes
import numpy as np
rng=np.random.default_rng(0)
idxs=sorted(R)
doses={'pad':[(0,R),(5,S(d,'A_nopass_audit_real_pad5')),(7,S(d,'A_nopass_audit_real_pad7')),(10,S(d,'A_nopass_audit_real_pad10'))],
 'fill':[(0,R),(10,S(d,'A_nopass_audit_real_fill10')),(15,S(d,'A_nopass_audit_real_fill15')),(25,S(d,'A_nopass_audit_real_fill25'))],
 'trunc':[(0,R),(25,S(d,'A_nopass_audit_real_trunc25')),(50,S(d,'A_nopass_audit_real_trunc50'))]}
for k,v in doses.items():
    X=np.array([x for x,_ in v]); Y=np.array([[corr(s[i]) for i in idxs] for _,s in v],float)
    sl=lambda cols: np.polyfit(X, Y[:,cols].mean(1)*100, 1)[0]
    pt=sl(slice(None)); bs=[sl(rng.integers(0,len(idxs),len(idxs))) for _ in range(2000)]
    print(k,'slope',round(pt,2), np.percentile(bs,[2.5,97.5]).round(2))
