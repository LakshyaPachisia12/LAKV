import json, glob, re, sys
d = json.load(open(sorted(glob.glob(sys.argv[1] + '/run_*/experiment_results.json'))[-1], encoding='utf-8'))


def loop(text):
    t = text.split()
    if len(t) >= 8 and any(len(set(t[i:i + 8])) == 1 for i in range(len(t) - 7)):
        return True
    return bool(re.search(r'(.{3,40}?)\1{4,}', text))


flags = {}
for cfg, body in d.items():
    if not (isinstance(body, dict) and 'per_sample' in body):
        continue
    print('=' * 100)
    print(cfg, 'acc', body['summary'].get('accuracy'), 'meanlat', round(sum(s['latency_s'] for s in body['per_sample']) / 5, 1))
    bad = []
    for s in body['per_sample']:
        logs = [l for l in s.get('audit_logs', []) if 'length_before' in l]
        lg = '; '.join(f"hop{l['agent_idx']}: len {l['length_before']}->{l['length_after']} {l['op']}{l['strength_pct']} modified[{l['modified_start']},{l['modified_end']}) n={l['n_modified']} K|max| {l['modified_max_abs_K_before']:.1f}->{l['modified_max_abs_K_after']:.1f}" for l in logs)
        ans = s['raw_answer'] or ''
        empty = not ans.strip()
        lp = loop(ans) or any(loop(h) for h in s['hop_texts'])
        long_ = len(ans) > 1500 or any(len(h) > 3000 for h in s['hop_texts'])
        if empty or lp or long_:
            bad.append((s['idx'], 'empty' if empty else '', 'loop' if lp else '', 'long' if long_ else ''))
        print(f"-- idx {s['idx']} gold={s['gold']!r} correct={s['correct']} lat={s['latency_s']:.1f}s")
        if lg:
            print('   ' + lg)
        print('   hop_texts lens:', [len(h) for h in s['hop_texts']])
        print('   ANSWER:', ans)
    flags[cfg] = bad
    print('RULE FLAGS:', bad or 'none')
print('=' * 100)
print('SUMMARY OF FLAGS:', {k: v for k, v in flags.items()})
