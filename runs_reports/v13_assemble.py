"""Build results/v13_n300/experiment_results.partial.json holding the saved n=100 HotpotQA/Qwen2.5 hidden-setting arms
(status 'running', 100 samples each) so run.py --resume_dir continues them from question 100."""
import json, glob, os, copy
W='C:/Users/Student5/Projects/LAKV_wt/matched-donor/results/'
M='C:/Users/Student5/Projects/LAKV/results/'
def L(p): return json.load(open(sorted(glob.glob(p))[-1],encoding='utf-8'))
src={'A_nopass':(W+'matched_nopass_lm/run_*/experiment_results.json'),
     'A_nopass_audit_dropped':(M+'run_20261011_122408/experiment_results.json'),
     'A_nopass_audit_real_pad10':(W+'dose_p1/run_*/experiment_results.json'),
     'A_nopass_audit_real_fill15':(W+'dose_p1/run_*/experiment_results.json'),
     'A_nopass_audit_real_pad10_maskzero':(W+'mask_p1/run_*/experiment_results.json'),
     'A_nopass_audit_real_fill15_maskzero':(W+'mask_p1/run_*/experiment_results.json')}
out={}
for cfg,p in src.items():
    d=L(p)[cfg]; ps=copy.deepcopy(d['per_sample'])
    assert len(ps)==100 and [int(s['idx']) for s in ps]==list(range(100)), cfg
    summ=copy.deepcopy(d['summary']); summ['status']='running'
    out[cfg]={'summary':summ,'per_sample':ps}
    print(cfg, len(ps), sum(1 for s in ps if s['correct']))
D=W+'v13_n300'; os.makedirs(D,exist_ok=True)
json.dump(out,open(D+'/experiment_results.partial.json','w'),default=str)
# questions must be identical across the assembled arms
qs=[tuple(s['question'] for s in v['per_sample']) for v in out.values()]
assert all(q==qs[0] for q in qs), 'question mismatch across saved arms'
print('assembled; questions identical across all 6 saved arms')
