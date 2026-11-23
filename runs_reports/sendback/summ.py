import glob, json, sys
for f in sorted(glob.glob(sys.argv[1])):
    d = json.load(open(f, encoding="utf-8")); print(f)
    for cfg, v in d.items():
        if cfg.startswith("_") or "per_sample" not in v: continue
        s, ps = v["summary"], v["per_sample"]
        oom = sum(1 for x in ps if x.get("oom_skipped")); sk = sum(1 for x in ps if x.get("skipped")); f1 = s.get("mean_f1")
        print(f"  {cfg:42s} n={len(ps):4d} acc={100*s['accuracy']:5.1f}% f1={(100*f1 if f1 is not None else float('nan')):5.1f} "
              f"skipped={sk:3d} oom_skipped={oom:2d} latency={s['mean_latency_seconds']:6.1f}s status={s.get('status')}")
