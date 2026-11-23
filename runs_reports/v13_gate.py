"""python v13_gate.py "<glob>" CONFIG MIN_ACC : exit 0 iff acc>=MIN_ACC and <=2 empty answers; prints 3 raw answers."""
import glob, json, sys
d = json.load(open(sorted(glob.glob(sys.argv[1]))[-1], encoding='utf-8'))[sys.argv[2]]['per_sample']
ok = sum(1 for s in d if bool(s['correct']) and str(s['correct']) != 'False'); empty = sum(1 for s in d if not (s.get('raw_answer') or '').strip())
print(f"GATE {sys.argv[2]}: {ok}/{len(d)} correct, {empty} empty")
for s in d[:3]: print('  raw:', repr((s.get('raw_answer') or '')[:120]), '| gold:', s['gold'])
sys.exit(0 if ok / len(d) >= float(sys.argv[3]) and empty <= 2 else 1)
