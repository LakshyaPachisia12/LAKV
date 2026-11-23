from v8lib import *
def nonskip(d, c): return sorted(i for i,s in S(d,c).items() if not s.get('skipped'))
base=run('run_20261011_122408'); R=S(base,'A_nopass'); D=S(base,'A_nopass_audit_dropped'); M=S(base,'A_nopass_audit_mismatched')
print('R17 baselines', acc(base,'A_nopass'), acc(base,'A_nopass_audit_dropped'), acc(base,'A_nopass_audit_mismatched'))
d=run('matched_nopass_lm'); L=S(d,'A_nopass_audit_length_matched'); ns=nonskip(d,'A_nopass_audit_length_matched'); print('R17 LM n non-skipped', len(ns), 'skipped', sorted(set(L)-set(ns)))
print(' real this run vs saved identical:', all(corr(S(d,'A_nopass')[i])==corr(R[i]) for i in R))
for n,B in (('real',R),('dropped',D),('padded',M)): print(' LM vs',n, mc(L,B,ns))
for seed in ('seed_nopass_s1','seed_nopass_s2'):
    try:
        d2=run(seed); k=[c for c in d2 if 'length_matched' in c][0]; ns2=nonskip(d2,k); L2=S(d2,k)
        print(seed,k,len(ns2),'vs real',mc(L2,R,ns2),'| vs dropped',mc(L2,D,ns2),'| vs padded',mc(L2,M,ns2))
    except Exception as e: print(seed,'ERR',e)
# R18
d=run('matched_lm'); b=run('run_20261009_113254')
Rv=S(b,'A'); Dv=S(b,'A_audit_dropped'); Mv=S(b,'A_audit_mismatched'); L=S(d,'A_audit_length_matched'); ns=nonskip(d,'A_audit_length_matched')
print('R18 n',len(ns)); 
for n,B in (('real',Rv),('dropped',Dv),('padded',Mv)): print(' LM vs',n,mc(L,B,ns))
print(' real vs dropped (subset)', mc(Rv,Dv,ns), '| real vs dropped full', mc(Rv,Dv))
print(' this-run real same as saved:', all(corr(S(d,'A')[i])==corr(Rv[i]) for i in Rv))
print('R19 self_replay vs real', mc(S(d,'A_audit_self_replay'),S(d,'A')), ' vs saved real', mc(S(d,'A_audit_self_replay'),Rv))
# R20
d=run('mistral_lm'); b=run('run_20261011_141020'); Rm=S(b,'A'); Dm=S(b,'A_audit_dropped'); Mm=S(b,'A_audit_mismatched'); L=S(d,'A_audit_length_matched'); ns=nonskip(d,'A_audit_length_matched')
print('R20 n',len(ns),'layers',model_of(d)['A'])
for n,B in (('real',Rm),('dropped',Dm),('padded',Mm)): print(' LM vs',n,mc(L,B,ns))
print(' this-run real same as saved:', all(corr(S(d,'A')[i])==corr(Rm[i]) for i in Rm))
