import os  # paths are relative to this file (docs/reassessment/phase0/)
import sys, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
runs = all_runs()
# index real (unaudited) per-question chain lengths by (model, base_cfg, question text)
real = {}
for run, cfg, ps in runs:
    if "audit" in cfg or "hop_stats" not in ps[0] or not ps[0]["hop_stats"]:
        continue
    try: m = model_of(ps)
    except Exception: continue
    for p in ps:
        hs = p["hop_stats"]
        if len(hs) >= 2 and hs[0]["n_layers_total"] in BPT_LAYER:
            real.setdefault((m, cfg, p["question"]), (hop_len(hs[0]), hop_len(hs[1]), run))
rows = []
for run, cfg, ps in runs:
    if not cfg.endswith("_audit_mismatched") or cfg.startswith("text_agent"):
        continue
    base = cfg[: -len("_audit_mismatched")]
    m = model_of(ps)
    c = collections.Counter(); pads = []; truncs = []; unknown = 0
    for p in ps:
        hs = p["hop_stats"]; Lt = {1: hop_len(hs[0]), 2: hop_len(hs[1])}
        for lg in p["audit_logs"]:
            if lg.get("mode") != "mismatched": continue
            a = lg["agent_idx"]
            dq = lg.get("donor_question")
            if dq is None:
                c["no_donor_logged"] += 1; continue
            dl = real.get((m, base, dq))
            if dl is None:
                unknown += 1; c["donor_len_unknown"] += 1; continue
            Ld = dl[a - 1]
            if Ld < Lt[a]: c[f"hop{a}_padded"] += 1; pads.append(Lt[a] - Ld)
            elif Ld > Lt[a]: c[f"hop{a}_truncated"] += 1; truncs.append(Ld - Lt[a])
            else: c[f"hop{a}_natural"] += 1
            p.setdefault("_lens", {})[a] = (Ld, Lt[a])
    rows.append((run, cfg, m, len(ps), dict(c),
                 (st.median(pads) if pads else None, max(pads) if pads else None),
                 (st.median(truncs) if truncs else None)))
for r in rows:
    print(*r, sep=" | ")
