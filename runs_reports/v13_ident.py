"""python v13_ident.py "<new_glob>" "<saved_glob_or_file>" CONFIG N
Exit 0 iff the first N raw answers (by idx) of CONFIG are identical in both files."""
import glob, json, sys
new_glob, ref, cfg, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
def load(p):
    fs = sorted(glob.glob(p)); return json.load(open(fs[-1], encoding='utf-8'))
a = {int(s['idx']): s for s in load(new_glob)[cfg]['per_sample']}
b = {int(s['idx']): s for s in load(ref)[cfg]['per_sample']}
same = sum(1 for i in range(n) if i in a and i in b and a[i].get('raw_answer') == b[i].get('raw_answer'))
print(f"IDENT {cfg}: {same}/{n} raw answers identical to saved run")
sys.exit(0 if same == n else 1)
