"""python v13_curve.py MODEL  (mistral|qwen3): real minus dropped by hidden level, HotpotQA, exact McNemar paired by idx."""
import glob, json, sys
sys.path.insert(0, 'C:/Users/Student5/Projects/LAKV_wt/matched-donor')
from lakv.stats import mcnemar_test
W = 'C:/Users/Student5/Projects/LAKV_wt/matched-donor/results/'
L = lambda p: json.load(open(sorted(glob.glob(W + p))[-1], encoding='utf-8'))
ok = lambda s: bool(s['correct']) and str(s['correct']) != 'False'
S = lambda d, c: {int(s['idx']): ok(s) for s in d[c]['per_sample']}
m = sys.argv[1]
if m == 'mistral':
    new = L('v13_s4_mistral/run_*/experiment_results.json'); allh = L('m7_mask/run_*/experiment_results.json'); vis = L('mistral_lm/run_*/experiment_results.json')
    vis_real = S(vis, 'A'); vis_drop = S(new, 'A_audit_dropped')
else:
    new = L('v13_s4_qwen3/run_*/experiment_results.json'); allh = L('v9_q3_mask/run_*/experiment_results.json')
    vis_real = S(new, 'A'); vis_drop = S(new, 'A_audit_dropped')
lv = [('0 (visible A)', vis_real, vis_drop), ('1 gold hidden', S(new, 'A_hidegold1'), S(new, 'A_hidegold1_audit_dropped')),
      ('2 gold hidden', S(new, 'A_hidegold2'), S(new, 'A_hidegold2_audit_dropped')), ('all hidden (A_nopass)', S(allh, 'A_nopass'), S(allh, 'A_nopass_audit_dropped'))]
print(f"{m} HotpotQA n=100 (visible/all-hidden rows reused from saved runs where noted in the log)")
print(f"{'level':24s} real  dropped  gap      p        discordant(real-only/dropped-only)")
reals = {}
for name, r, d in lv:
    ids = sorted(set(r) & set(d)); a = [{'idx': i, 'correct': r[i]} for i in ids]; b = [{'idx': i, 'correct': d[i]} for i in ids]
    t = mcnemar_test(a, b); ra = 100 * sum(r[i] for i in ids) / len(ids); da = 100 * sum(d[i] for i in ids) / len(ids)
    print(f"{name:24s} {ra:4.0f}% {da:6.0f}%  {ra-da:+4.0f}pp  p={t.p_value:<8.3g} {t.n_a_only} / {t.n_b_only}   (n={len(ids)})")
