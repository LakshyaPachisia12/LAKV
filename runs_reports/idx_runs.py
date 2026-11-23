import glob, json, os, sys
roots = ['C:/Users/Student5/Projects/LAKV/results', 'C:/Users/Student5/Projects/LAKV_wt/matched-donor/results']
for r in roots:
    for f in sorted(glob.glob(r + '/**/experiment_results.json', recursive=True)):
        try: d = json.load(open(f, encoding='utf-8'))
        except Exception as e: print(f, 'ERR', e); continue
        keys = [k for k in d if isinstance(d[k], dict) and 'per_sample' in d[k]]
        meta = {k: d[k] for k in d if k not in keys}
        out = []
        for k in keys:
            ps = d[k]['per_sample']
            out.append(f"{k}:{len(ps)}:{100*sum(bool(s.get('correct')) for s in ps)/max(1,len(ps)):.0f}")
        print(f.replace('C:/Users/Student5/Projects/', '').replace('/experiment_results.json', ''), '|', ' '.join(out)[:400], '|', str(meta)[:100])
