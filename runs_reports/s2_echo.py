import json, re, sys, glob
sys.path.insert(0,'.')
from lakv.recursive_pipeline import load_hotpotqa_structured
data = load_hotpotqa_structured(split='validation', n=300)
print(type(data[0]), list(data[0].keys()) if isinstance(data[0], dict) else data[0])
gold_by_q = {x['question']: x['answer'] for x in data}
rec = json.load(open('results/fanin_lm/run_20261117_114055/transcripts.json', encoding='utf-8'))['records']
lm = {r['idx']: r for r in rec['kv_audit_length_matched']}; dr = {r['idx']: r for r in rec['kv_audit_dropped']}; kv = {r['idx']: r for r in rec['kv']}
sc = {r['idx']: r for r in rec['kv_audit_shift_control']}
norm = lambda s: re.sub(r'[^a-z0-9 ]', ' ', (s or '').lower()).split()
STOP = set('the a an of in and to is was for on at by with from as that it this who what which where when are were be his her their'.split())
def toks(s): return {w for w in norm(s) if w not in STOP and len(w) > 2}
def echo(r):
    logs = r['audit_logs']; donors = [l.get('donor_question') for l in logs if l.get('donor_question')]
    pred = r['predicted'] or ''
    out = []
    for dq in donors:
        dgold = gold_by_q.get(dq)
        gold_hit = bool(dgold) and (' '.join(norm(dgold)) in ' '.join(norm(pred)) or ' '.join(norm(pred)) in ' '.join(norm(dgold)) and len(norm(pred)) > 0)
        q_overlap = (toks(pred) & toks(dq)) - toks(r['question'])
        out.append((dq, dgold, gold_hit, sorted(q_overlap)))
    return donors, out
cats = {'LM wrong & dropped right': [], 'LM wrong & dropped wrong': [], 'LM right': []}
for i, r in lm.items():
    if r.get('skipped'): continue
    key = 'LM right' if r['em'] else ('LM wrong & dropped right' if dr[i]['em'] else 'LM wrong & dropped wrong')
    cats[key].append(i)
print({k: len(v) for k, v in cats.items()})
def stats(ids, label):
    n=len(ids); g=0; qo=0; dro=0; ph=0; txt=0
    for i in ids:
        donors, ec = echo(lm[i])
        if any(e[2] for e in ec): g += 1
        if any(e[3] for e in ec): qo += 1
        # does the pred echo donor gold?  does child text echo donor entities?
        ct = ' '.join(lm[i]['child_texts'])
    print(f"{label}: n={n} pred contains/is contained by a donor GOLD answer: {g}; pred shares a non-question content word with a donor QUESTION: {qo}")
for k, v in cats.items(): stats(v, k)
print('\n-- the 13 discordant (LM wrong, dropped right): prediction vs donor questions')
for i in cats['LM wrong & dropped right']:
    r = lm[i]; donors, ec = echo(r)
    print(f"idx {i} gold={r['gold']!r} | LM pred={r['predicted']!r} | dropped pred={dr[i]['predicted']!r}")
    for e in ec: print(f"     donor Q: {e[0][:90]} | donor gold={e[1]!r} gold_hit={e[2]} overlap={e[3]}")
# generic non-answers
na = lambda p: bool(re.search(r'not (enough|provided|specified|mentioned|stated|available)|no information|cannot|unknown|unclear|insufficient', (p or '').lower()))
for lab, ids in cats.items():
    print(lab, 'non-answer ("not enough information" style) predictions:', sum(na(lm[i]['predicted']) for i in ids), '/', len(ids))
print('dropped arm non-answers overall:', sum(na(dr[i]['predicted']) for i in lm if not lm[i].get('skipped')), '| real:', sum(na(kv[i]['predicted']) for i in lm if not lm[i].get('skipped')), '| shift:', sum(na(sc[i]['predicted']) for i in lm if not lm[i].get('skipped')), '| LM:', sum(na(lm[i]['predicted']) for i in lm if not lm[i].get('skipped')))
print('\n-- gold-echo cases in LM-wrong&dropped-wrong')
for i in cats['LM wrong & dropped wrong']:
    donors, ec = echo(lm[i])
    if any(e[2] for e in ec): print(i, 'gold', lm[i]['gold'], '| LM', lm[i]['predicted'], '| dropped', dr[i]['predicted'], [(e[0][:60], e[1]) for e in ec if e[2]])
# type-consistency / dropped answer correct on real?
print('real right among the 13:', sum(kv[i]['em'] for i in cats['LM wrong & dropped right']), '/13')
print('abstain by arm among the 11 LM-right:', sum(na(lm[i]['predicted']) for i in cats['LM right']))
print('real abstentions that are correct:', sum(na(kv[i]['predicted']) and kv[i]['em'] for i in lm if not lm[i].get('skipped')))
print('LM-wrong preds among all 84 wrong: abstain', sum(na(lm[i]['predicted']) for i in cats['LM wrong & dropped right']+cats['LM wrong & dropped wrong']))
