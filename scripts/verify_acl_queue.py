"""Checks used by scripts/run_acl_queue.ps1. CPU only, no model. Exit code 0 = every check passed, 1 = a check failed.

  python scripts/verify_acl_queue.py smoke [--n 10]     after the three 10-question smoke gates
  python scripts/verify_acl_queue.py cell <cell_id>     after a full cell: every arm holds n unique qids, none empty
  python scripts/verify_acl_queue.py trunc --out_dir D  after the trunc15 run: 4 configs x 100 samples, then the v13_s3 gate
  python scripts/verify_acl_queue.py scaling --model M  after relay_scaling: summary file and per-length rows exist

smoke asserts (read from results/matrix_smoke and the per-question logs, harness naming from lakv.acl_io):
  fan-in K=3        merge_concat predictions == real predictions on all n questions (the positions of concat ARE the
                    real arm's, so any difference is a bug); merge logs list K children; no skip, no non-finite f1,
                    no empty prediction; fewer than 20% of rows hit a token limit
  fan-in order      merge_concat_rev / merge_right_aligned_rev rows exist for n questions, merge_log child_order is
                    [1, 0], no skip / NaN / empty prediction, token-limit rate under 20%; right_aligned_rev agreement with
                    the finished right_aligned log (paper2-fanin) is PRINTED, with a warning under 80%, never a failure
  delegation C      every logged splice has relayed = context_kept + answer_kept, answer_kept = child_cache_len -
                    prompt_len, and the exact kept count of the arm (sinks_only: min(8, prompt_len); top10_ctx:
                    sinks + min(prompt_len - sinks, ceil(0.1 * prompt_len))); at least one splice per arm was seen
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "search"))

from lakv.acl_io import log_rows, read_jsonl  # noqa: E402

PAPER2 = ROOT.parent / "paper2-fanin"
QWEN25 = "Qwen/Qwen2.5-7B-Instruct"
MAX_LIMIT_RATE = 0.20
MIN_RA_AGREEMENT = 0.80

failures = []


def check(ok, message):
    print(("  ok    " if ok else "  FAIL  ") + message)
    if not ok:
        failures.append(message)
    return ok


def first_n(rows, n):
    """The n lowest-qid rows of a log (a smoke run is the first n questions)."""
    if rows is None:
        return None
    return {q: rows[q] for q in sorted(rows)[:n]}


def row_hygiene(label, rows, n):
    if not check(rows is not None and len(rows) == n, f"{label}: {n} rows in the log (found {None if rows is None else len(rows)})"):
        return False
    skipped = [q for q, r in rows.items() if r.get("skip_reason")]
    check(not skipped, f"{label}: no skipped question (OOM / missing child)  {skipped[:5]}")
    bad = [q for q, r in rows.items() if r.get("f1") is not None and not math.isfinite(float(r["f1"]))]
    check(not bad, f"{label}: every f1 is finite  {bad[:5]}")
    empty = [q for q, r in rows.items() if not str(r.get("predicted") or "").strip()]
    check(not empty, f"{label}: no empty prediction  {empty[:5]}")
    hit = [q for q, r in rows.items() if any(r.get(f"hit_limit_agent{i}") for i in range(3))]
    check(len(hit) / n < MAX_LIMIT_RATE, f"{label}: token-limit hits {len(hit)}/{n} (< {int(MAX_LIMIT_RATE * 100)}%)  {hit[:5]}")
    return True


def merge_logs(rows):
    return [next((a for a in r.get("audit_logs", []) if a.get("mode") == "merge"), None) for r in rows.values()]


def smoke_fanin_k3(n):
    print("fan-in K=3 (p2_fanin_k3_qwen25_n100)")
    real = first_n(log_rows(ROOT, QWEN25, "fanin", "real", n_children=3), n)
    concat = first_n(log_rows(ROOT, QWEN25, "fanin", "merge_concat", n_children=3), n)
    ra = first_n(log_rows(ROOT, QWEN25, "fanin", "merge_right_aligned", n_children=3), n)
    for label, rows in (("real K=3", real), ("merge_concat K=3", concat), ("merge_right_aligned K=3", ra)):
        row_hygiene(label, rows, n)
    if real and concat and set(real) == set(concat):
        same = [q for q in real if str(real[q].get("predicted")) == str(concat[q].get("predicted"))]
        check(len(same) == n, f"merge_concat == real on {len(same)}/{n} questions (must be {n}/{n})")
    for label, rows in (("merge_concat K=3", concat), ("merge_right_aligned K=3", ra)):
        if rows:
            logs = merge_logs(rows)
            lens = {len(m["child_cache_lens"]) if m else None for m in logs}
            check(lens == {3}, f"{label}: every merge log lists 3 children (saw {sorted(map(str, lens))})")


def smoke_fanin_order(n):
    print("fan-in order swap (p2_fanin_order_qwen25_n300)")
    rev = {}
    for arm in ("merge_concat_rev", "merge_right_aligned_rev"):
        rows = first_n(log_rows(ROOT, QWEN25, "fanin", arm), n)
        rev[arm] = rows
        if row_hygiene(arm, rows, n):
            orders = {tuple(m["child_order"]) if m and "child_order" in m else None for m in merge_logs(rows)}
            check(orders == {(1, 0)}, f"{arm}: merge_log child_order is [1, 0] on every row (saw {sorted(map(str, orders))})")
    ref = first_n(log_rows(PAPER2, QWEN25, "fanin", "merge_right_aligned"), 300)
    rows = rev["merge_right_aligned_rev"]
    if ref and rows:
        shared = [q for q in rows if q in ref]
        same = sum(str(rows[q].get("predicted")) == str(ref[q].get("predicted")) for q in shared)
        # a measured quantity, not a mechanical check: bf16 reduction-order flips are expected, so warn, never abort
        rate = same / len(shared) if shared else 0.0
        flag = "" if shared and rate >= MIN_RA_AGREEMENT else f"  WARNING: below {int(MIN_RA_AGREEMENT * 100)}% (not a failure; read at n=300)"
        print(f"  info  right_aligned_rev agrees with right_aligned on {same}/{len(shared)} = {rate:.0%}{flag}")
    else:
        print("  note  no finished right_aligned log in paper2-fanin: agreement check skipped (the analysis step does it at n=300)")


def smoke_delegation_c(n):
    print("delegation C (deleg2_c_qwen25_hotpot)")
    for arm in ("real_sinks_only", "real_top10_ctx"):
        rows = first_n(log_rows(ROOT, QWEN25, "delegation_v2", arm), n)
        if not row_hygiene(arm, rows, n):
            continue
        splices = [a["splice"] for r in rows.values() for a in r.get("audit_logs", []) if a.get("splice")]
        if not check(len(splices) >= 1, f"{arm}: {len(splices)} splice(s) logged over {n} questions (need at least 1)"):
            continue
        wrong = []
        for s in splices:
            pl, total = s["prompt_len"], s["child_cache_len"]
            sinks = min(8, pl)
            want_ctx = sinks if arm == "real_sinks_only" else sinks + min(pl - sinks, math.ceil(0.10 * pl))
            ok = (s["relayed_tokens"] == s["context_kept"] + s["answer_kept"] and s["answer_kept"] == total - pl
                  and s["context_kept"] == want_ctx and s["answer_kept"] >= 1)
            if not ok:
                wrong.append(s)
        check(not wrong, f"{arm}: all {len(splices)} splices have the exact expected counts  {wrong[:2]}")


def smoke_cells(n):
    for cell in ("p2_fanin_order_qwen25_n300", "p2_fanin_k3_qwen25_n100", "deleg2_c_qwen25_hotpot"):
        verify_rows(cell, n, smoke=True)


def matrix_cells():
    import yaml
    with open(ROOT / "configs" / "matrix.yaml", encoding="utf-8") as f:
        return {c["id"]: c for c in yaml.safe_load(f)["cells"]}


def verify_rows(cell_id, n=None, smoke=False):
    cell = matrix_cells()[cell_id]
    want = n if n is not None else cell["n"]
    folder = ROOT / "results" / ("matrix_smoke" if smoke else "matrix") / cell_id
    print(f"{cell_id}: {want} unique qids per arm in {folder.relative_to(ROOT)}")
    for arm in cell["arms"]:
        rows = read_jsonl(folder / (arm.replace("@", "_") + ".jsonl"))
        qids = {r["qid"] for r in rows} if rows else set()
        check(len(qids) == want, f"{arm}: {len(qids)} unique qids (want {want})")
        none_correct = [r["qid"] for r in (rows or []) if r.get("correct") is None]
        check(not none_correct, f"{arm}: every row is scored  {none_correct[:5]}")


def verify_trunc(out_dir, n=100):
    import json
    import subprocess
    runs = sorted(Path(ROOT / out_dir).glob("run_*/experiment_results.json"), key=lambda p: p.stat().st_mtime)
    if not check(bool(runs), f"a finished run exists under {out_dir} (experiment_results.json)"):
        return
    path = runs[-1]
    print(f"  using {path.relative_to(ROOT)}")
    results = json.load(open(path, encoding="utf-8"))
    for cfg in ("A_nopass", "A_nopass_audit_real_fill15", "A_nopass_audit_real_fill15_maskzero", "A_nopass_audit_real_trunc15"):
        samples = results.get(cfg, {}).get("per_sample", [])
        check(len(samples) == n, f"{cfg}: {len(samples)} samples (want {n})")
    out = subprocess.run([sys.executable, str(HERE / "analyze_trunc_vs_fill.py"), "--new_run", str(path)],
                         capture_output=True, text=True, encoding="utf-8")
    print(out.stdout)
    check(out.returncode == 0 and "GATE PASSED" in out.stdout,
          "gate: A_nopass / fill15 / fill15_maskzero reproduce the v13_s3 outcomes question by question")


def verify_scaling(model):
    folder = ROOT / "results" / "relay_scaling"
    check((folder / f"{model}.summary.json").exists(), f"{model}.summary.json exists")
    rows = read_jsonl(folder / f"{model}.jsonl") or []
    check(len(rows) >= 5, f"{model}.jsonl has {len(rows)} measurement rows (articles x lengths, want >= 5)")
    check(all(math.isfinite(float(r["cache_receiver_s"])) and math.isfinite(float(r["text_receiver_s"])) for r in rows),
          "all receiver times are finite")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--n", type=int, default=10)
    c = sub.add_parser("cell")
    c.add_argument("cell_id")
    t = sub.add_parser("trunc")
    t.add_argument("--out_dir", default="results/acl_trunc15")
    r = sub.add_parser("scaling")
    r.add_argument("--model", required=True)
    args = ap.parse_args()
    if args.cmd == "smoke":
        smoke_cells(args.n)
        smoke_fanin_k3(args.n)
        smoke_fanin_order(args.n)
        smoke_delegation_c(args.n)
    elif args.cmd == "trunc":
        verify_trunc(args.out_dir)
    elif args.cmd == "scaling":
        verify_scaling(args.model)
    else:
        verify_rows(args.cell_id)
    print("\nRESULT: " + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED"))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
