import json,glob,sys,numpy as np
sys.path.insert(0,'C:/Users/Student5/Projects/LAKV_wt/matched-donor')
from lakv.stats import mcnemar_test
W='C:/Users/Student5/Projects/LAKV_wt/matched-donor/results/'
def L(n):
    return json.load(open(sorted(glob.glob(W+n+'/run_*/transcripts.json'))[-1]))['records']
base=L('fanin_lm')
real={r['idx']:float(r['em']) for r in base['kv']}
drop={r['idx']:float(r['em']) for r in base['kv_audit_dropped']}
seeds=[]
for n,ch in (('fanin_lm','kv_audit_length_matched'),('fanin_h3_seed1','kv_audit_length_matched'),('fanin_h3_seed2','kv_audit_length_matched')):
    rec=L(n)[ch]; seeds.append({r['idx']:(None if r.get('skipped') else float(r['em'])) for r in rec})
idx=sorted(i for i in real if all(s[i] is not None for s in seeds))
print('paired questions',len(idx),'skipped',[i for i in real if i not in idx])
m=np.array([np.mean([s[i] for s in seeds]) for i in idx])
R=np.array([real[i] for i in idx]); D=np.array([drop[i] for i in idx])
print(f'pooled mean correctness {m.mean()*100:.1f}%  real {R.mean()*100:.1f}%  dropped {D.mean()*100:.1f}%  per-seed',[round(np.mean([s[i] for i in idx])*100,1) for s in seeds])
rng=np.random.default_rng(0)
def perm(a,b,N=200000):
    d=a-b; obs=d.mean(); s=rng.choice([-1,1],size=(N,len(d))); p=(np.abs((s*d).mean(1))>=abs(obs)-1e-12).mean(); return obs,p
def boot(a,b,N=20000):
    d=a-b; n=len(d); bs=d[rng.integers(0,n,(N,n))].mean(1); return np.percentile(bs,[2.5,97.5])
for name,o in (('dropped',D),('real',R)):
    obs,p=perm(m,o); lo,hi=boot(m,o); d=m-o
    print(f'pooled - {name}: diff {obs*100:+.1f}pp  sign-flip permutation p={p:.4g}  bootstrap 95% CI [{lo*100:+.1f},{hi*100:+.1f}]pp  questions up/down/tie: {(d>0).sum()}/{(d<0).sum()}/{(d==0).sum()}  sd_paired={d.std(ddof=1):.3f} dz={obs/d.std(ddof=1):.2f}')
# also majority-vote of 3 draws
mv=(m>0.5).astype(float)
print('majority-of-3 correct acc',mv.mean()*100)
# per-draw mean vs dropped, McNemar for each seed individually for reference
for k,s in enumerate(seeds):
    a=[{'idx':i,'correct':bool(s[i])} for i in idx]; b=[{'idx':i,'correct':bool(drop[i])} for i in idx]
    r=mcnemar_test(a,b); print('seed',k,'vs dropped p',round(r.p_value,4),r.n_a_only,r.n_b_only)
# draw-to-draw heterogeneity: Cochran Q on 3 binary draws
X=np.array([[s[i] for s in seeds] for i in idx]); T=X.sum(1); k=3
Q=(k-1)*(k*(X.sum(0)**2).sum()-X.sum()**2)/(k*X.sum()-(T**2).sum()); 
from math import exp
import scipy.stats as st
print('Cochran Q across draws',round(Q,2),'p',round(1-st.chi2.cdf(Q,2),4))
print('fraction of questions where draws disagree',np.mean((T>0)&(T<3)))
