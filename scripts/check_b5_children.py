"""Task 3: b5_fanin_iso_qwen25 (n=100). real against every arm that replaces or drops ONE child, paired by qid. Read only.

  python scripts/check_b5_children.py

one_child_none_cK drops child K from the merge; one_child_wrong_cK replaces it by a length-matched donor cache.
reverse_merge puts child 1 first; shift_control keeps the real content and moves only the key positions.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
for folder in (os.path.join(HERE, '..'), os.path.join(HERE, '..', 'search'), HERE):
    sys.path.insert(0, folder)
from check_null_arms import read_jsonl
from check_wrong_vs_none import outcomes_and_limit_hits
from harness.stats import compare_arms
d=r"C:\Users\Student5\Projects\LAKV_wt\matrix-runner\results\matrix\b5_fanin_iso_qwen25"
s={a:outcomes_and_limit_hits(read_jsonl(os.path.join(d,a+'.jsonl'))) for a in ["real","one_child_none_c0","one_child_none_c1","one_child_wrong_c0","one_child_wrong_c1","reverse_merge","shift_control"]}
for a in list(s)[1:]:
    r=compare_arms(s["real"][0],s[a][0],s["real"][1],s[a][1])['as_wrong']; c=r['ci']
    print(f"real vs {a:20} n={r['n']} real {r['acc_a']:.1f} {a} {r['acc_b']:.1f} only-real {r['a_only']} only-other {r['b_only']} p={r['p_exact_mcnemar']:.3f} diff {c['diff']:+.1f} [{c['low']:+.1f},{c['high']:+.1f}]")
