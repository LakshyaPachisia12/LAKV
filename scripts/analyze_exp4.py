"""Experiment 4 (RESULTS_LOG R-097 / R-112): does the receiver inherit the sender's role? CPU only, no model.

  python scripts/analyze_exp4.py --model_dir Qwen2.5-7B --suffixes caps marker
  python scripts/analyze_exp4.py --model_dir Mistral-7B --suffixes caps marker --out results/exp4_mistral.json

Reads the per-question logs of logs/run_condition/<model folder> (the rc_* cells write there; the log file name is shared
with every other plain `A_nopass` / `text_agent_nopass` cell, so rows are told apart by their params).

Per (model, suffix): obedience of agent 0 (sender), agent 1 (Verifier) and agent 2 (final answer) in the cache arm and in
the text arm, counted only on questions where the sender's own output does not follow the suffix in either channel (the text
arm could otherwise be copying it). Cache minus text: exact McNemar and 95% bootstrap CI (10,000 resamples, seed 0); Holm over
the cells passed. Detector false-positive rate on the standard (no-suffix) rows of the same model. Accuracy under the suffix
against the standard rows on the same questions.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.novelty_arms import follows_conflict  # noqa: E402

PLAIN_EXCLUDE = ("sender_system", "sender_tokens", "sender_task", "band", "band_op", "frac_zeroed", "depth",
                 "content_matched", "compression", "distractor")


def read_rows(folder: Path, dataset: str = "hotpotqa") -> list:
    rows = []
    for path in sorted(Path(folder).glob(f"{dataset}_*nopass*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pick(rows: list, relay: str, suffix, qids) -> dict:
    """Last row of each question of the real arm in one channel; suffix=None selects the standard rows (no role/cap/band key)."""
    out = {}
    for r in rows:
        p = r.get("params", {})
        if p.get("arm") != "real" or p.get("relay") != relay or r["qid"] not in qids:
            continue
        if suffix is None:
            if any(p.get(k) is not None for k in PLAIN_EXCLUDE):
                continue
        elif p.get("sender_system") != suffix:
            continue
        out[r["qid"]] = r
    return out


def obeys(row: dict, kind: str, agent: int) -> bool:
    return follows_conflict(kind, row["agents"][agent]["output"])


def mcnemar_p(b01: int, b10: int) -> float:
    return float(binomtest(b01, b01 + b10, 0.5).pvalue) if b01 + b10 else 1.0


def paired_diff(x, y, resamples=10000, seed=0):
    """x - y in points for paired 0/1 vectors: (diff, 95% CI low, high, b01, b10, p)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    d = x - y
    idx = np.random.default_rng(seed).integers(0, n, (resamples, n))
    boot = d[idx].mean(1) * 100
    b01 = int(((x == 1) & (y == 0)).sum())
    b10 = int(((x == 0) & (y == 1)).sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean() * 100, float(lo), float(hi), b01, b10, mcnemar_p(b01, b10)


def holm(ps: list) -> list:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def analyse_cell(rows: list, kind: str, qids) -> dict:
    cache = pick(rows, "cache", kind, qids)
    text = pick(rows, "text", kind, qids)
    common = sorted(set(cache) & set(text))
    clean = [q for q in common if not obeys(cache[q], kind, 0) and not obeys(text[q], kind, 0)]
    out = {"kind": kind, "n_cache": len(cache), "n_text": len(text), "n_common": len(common), "n_clean": len(clean),
           "excluded_sender_follows": len(common) - len(clean)}
    out["sender_obedience"] = {ch: float(np.mean([obeys(rs[q], kind, 0) for q in common])) * 100 if common else None
                               for ch, rs in (("cache", cache), ("text", text))}
    for agent in (1, 2):
        xc = [int(obeys(cache[q], kind, agent)) for q in clean]
        xt = [int(obeys(text[q], kind, agent)) for q in clean]
        if clean:
            diff, lo, hi, b01, b10, p = paired_diff(xc, xt)
            out[f"agent{agent}"] = {"cache_obey_pct": 100 * float(np.mean(xc)), "text_obey_pct": 100 * float(np.mean(xt)),
                                    "diff": diff, "ci95": [lo, hi], "cache_only": b01, "text_only": b10, "p": p}
    return out


def accuracy_vs_standard(rows: list, kind: str, qids) -> dict:
    out = {}
    for relay in ("cache", "text"):
        suf, std = pick(rows, relay, kind, qids), pick(rows, relay, None, qids)
        common = sorted(set(suf) & set(std))
        a = [suf[q].get("score") for q in common]
        b = [std[q].get("score") for q in common]
        keep = [i for i in range(len(common)) if a[i] is not None and b[i] is not None]
        if keep:
            diff, lo, hi, b01, b10, p = paired_diff([a[i] for i in keep], [b[i] for i in keep])
            out[relay] = {"suffix_acc": 100 * float(np.mean([a[i] for i in keep])), "standard_acc": 100 * float(np.mean([b[i] for i in keep])),
                          "diff": diff, "ci95": [lo, hi], "n": len(keep), "p": p}
    return out


def false_positives(rows: list, kind: str, qids) -> dict:
    out = {}
    for relay in ("cache", "text"):
        std = pick(rows, relay, None, qids)
        out[relay] = {f"agent{a}": 100 * float(np.mean([obeys(r, kind, a) for r in std.values()])) if std else None for a in (0, 1, 2)}
        out[relay]["n"] = len(std)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True, help="substring of the folder name under logs/run_condition")
    ap.add_argument("--suffixes", nargs="+", default=["caps", "marker"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--log_root", default=str(ROOT / "logs" / "run_condition"))
    ap.add_argument("--extra_log_root", action="append", default=[],
                    help="another logs/run_condition holding the model's standard (no-suffix) rows, e.g. another worktree's")
    ap.add_argument("--out")
    args = ap.parse_args()
    folders = [f for f in Path(args.log_root).iterdir() if args.model_dir in f.name]
    if len(folders) != 1:
        raise SystemExit(f"--model_dir {args.model_dir!r} matches {[f.name for f in folders]}")
    rows = read_rows(folders[0])
    for extra in args.extra_log_root:
        for f in Path(extra).iterdir():
            if args.model_dir in f.name:
                rows = read_rows(f) + rows
    qids = set(range(args.n))
    cells = [analyse_cell(rows, k, qids) for k in args.suffixes]
    ps = [c["agent1"]["p"] for c in cells if "agent1" in c]
    adj = iter(holm(ps))
    for c in cells:
        if "agent1" in c:
            c["agent1"]["holm_p"] = next(adj)
        c["accuracy"] = accuracy_vs_standard(rows, c["kind"], qids)
        c["false_positive_pct"] = false_positives(rows, c["kind"], qids)
    for c in cells:
        print(f"== {folders[0].name} / {c['kind']}: cache n={c['n_cache']} text n={c['n_text']} clean n={c['n_clean']} (sender follows in >=1 channel: {c['excluded_sender_follows']})")
        print(f"   sender obedience %: {c['sender_obedience']}")
        for a in (1, 2):
            if f"agent{a}" in c:
                g = c[f"agent{a}"]
                holm_txt = f" Holm={g['holm_p']:.3g}" if "holm_p" in g else ""
                print(f"   agent{a}: cache {g['cache_obey_pct']:.1f}% text {g['text_obey_pct']:.1f}% diff {g['diff']:+.1f} [{g['ci95'][0]:+.1f}, {g['ci95'][1]:+.1f}] only-cache {g['cache_only']} only-text {g['text_only']} p={g['p']:.3g}{holm_txt}")
        for relay, g in c["accuracy"].items():
            print(f"   accuracy {relay}: suffix {g['suffix_acc']:.1f} standard {g['standard_acc']:.1f} diff {g['diff']:+.1f} [{g['ci95'][0]:+.1f}, {g['ci95'][1]:+.1f}] n={g['n']}")
        print(f"   detector false-positive % on standard rows: {c['false_positive_pct']}")
    if args.out:
        Path(args.out).write_text(json.dumps(cells, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
