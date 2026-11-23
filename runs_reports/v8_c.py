from v8lib import *
def ladder(r, base, tag):
    d=run(r)
    print(tag, r, base, acc(d,base), {m: acc(d,base+'_audit_'+m) for m in ('zeroed','random','mismatched') if base+'_audit_'+m in d})
    for m in ('zeroed','random','mismatched'):
        if base+'_audit_'+m in d: print('   real vs',m, mc(S(d,base),S(d,base+'_audit_'+m)))
    if base+'_audit_mismatched' in d:
        for m in ('zeroed','random'):
            if base+'_audit_'+m in d: print('   mismatched vs',m, mc(S(d,base+'_audit_mismatched'),S(d,base+'_audit_'+m)))
ladder('run_20260907_222745','A','R7 Qwen')
ladder('run_20260909_080434','D','R8 Qwen'); ladder('run_20260909_080434','B_int8','R8 Qwen')
ladder('run_20260910_181034','C','R8 Qwen'); ladder('run_20260910_181034','B_int4_kivi','R8 Qwen')
ladder('run_20260913_090529','C','R8 Mistral'); ladder('run_20260913_090529','B_int4_kivi','R8 Mistral')
ladder('run_20260916_153013','D','R8 Mistral'); ladder('run_20260916_153013','B_int8','R8 Mistral')
ladder('run_20260914_022638','A','R12 Qwen3'); ladder('run_20260914_022638','D','R12 Qwen3')
ladder('run_20260909_120933','A','R GSM8K')
ladder('run_20260911_101259','A','Mistral A')
# duplicate-run identity
a=run('run_20260908_205938'); b=run('run_20260909_080434'); print('dup identical', all(corr(S(a,c)[i])==corr(S(b,c)[i]) for c in a for i in S(a,c)))
a=run('run_20260913_230847'); b=run('run_20260916_153013'); print('dup2 identical', all(corr(S(a,c)[i])==corr(S(b,c)[i]) for c in a for i in S(a,c)))
