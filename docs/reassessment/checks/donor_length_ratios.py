import json, sys, glob, os
from collections import defaultdict

# Per log file: donor/target cache-length ratio by agent_idx, and handling labels.
for root in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(root, "**", "*audit_length_matched*.jsonl"), recursive=True)):
        last = {}
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            last[r.get("qid")] = r
        by_agent = defaultdict(list)
        handling = defaultdict(int)
        for r in last.values():
            for a in r.get("audit_logs") or []:
                if not isinstance(a, dict) or a.get("mode") != "length_matched" or a.get("skipped"):
                    continue
                t, d = a.get("target_cache_len"), a.get("donor_cache_len")
                if t and d:
                    by_agent[a.get("agent_idx")].append(d / t)
                handling[a.get("handling")] += 1
        if not by_agent:
            continue
        parts = []
        for k in sorted(by_agent, key=lambda x: (x is None, x)):
            v = by_agent[k]
            parts.append(f"agent{k}: n={len(v)} [{min(v):.3f}, {max(v):.3f}] within5%={sum(abs(x-1)<=0.05+1e-9 for x in v)}")
        print(os.path.relpath(f, root)[:110])
        print("   ", "; ".join(parts), dict(handling))
