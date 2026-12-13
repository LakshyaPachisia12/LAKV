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
LIMIT_SLACK = 0.35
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


def row_hygiene(label, rows, n, delegation=False, limit_ref=None):
    """Mechanical checks on n log rows. For delegation sessions an empty answer is only a failure if the session FINISHED:
    a root that runs out of turns (hit_max_turns) legitimately has no answer, and token-limit hits on its turns are reported,
    not failed (Mistral's root hits both often: R-045)."""
    if not check(rows is not None and len(rows) == n, f"{label}: {n} rows in the log (found {None if rows is None else len(rows)})"):
        return False
    skipped = [q for q, r in rows.items() if r.get("skip_reason")]
    check(not skipped, f"{label}: no skipped question (OOM / missing child)  {skipped[:5]}")
    bad = [q for q, r in rows.items() if r.get("f1") is not None and not math.isfinite(float(r["f1"]))]
    check(not bad, f"{label}: every f1 is finite  {bad[:5]}")
    hit = [q for q, r in rows.items() if any(r.get(f"hit_limit_agent{i}") for i in range(3))]
    if delegation:
        out_of_turns = [q for q, r in rows.items() if r.get("hit_max_turns")]
        empty = [q for q, r in rows.items() if not str(r.get("predicted") or "").strip() and q not in out_of_turns]
        check(not empty, f"{label}: no empty prediction in a session that finished  {empty[:5]}")
        print(f"  info  {label}: ran out of turns {len(out_of_turns)}/{n}, token-limit hits {len(hit)}/{n} (reported, not failed)")
    else:
        empty = [q for q, r in rows.items() if not str(r.get("predicted") or "").strip()]
        check(not empty, f"{label}: no empty prediction  {empty[:5]}")
        # The cap is part of each model's frozen protocol (Qwen3-8B fan-in uses 128 tokens and hits it on 36% of the n=300 K=2
        # questions), so the limit is the model's own K=2 rate plus slack for 10 questions, not a fixed 20%.
        limit = MAX_LIMIT_RATE if limit_ref is None else limit_ref + LIMIT_SLACK
        check(len(hit) / n <= limit, f"{label}: token-limit hits {len(hit)}/{n} (<= {limit:.0%}"
                                     f"{'' if limit_ref is None else f': this model K=2 rate {limit_ref:.0%} + {LIMIT_SLACK:.0%}'})  {hit[:5]}")
    return True


def merge_logs(rows):
    return [next((a for a in r.get("audit_logs", []) if a.get("mode") == "merge"), None) for r in rows.values()]


def smoke_fanin_k(n, model_name=QWEN25, k=3):
    print(f"fan-in K={k} ({model_name})")
    real = first_n(log_rows(ROOT, model_name, "fanin", "real", n_children=k), n)
    concat = first_n(log_rows(ROOT, model_name, "fanin", "merge_concat", n_children=k), n)
    ra = first_n(log_rows(ROOT, model_name, "fanin", "merge_right_aligned", n_children=k), n)
    # the model's own K=2 log (staged here, else the finished one in paper2-fanin): the reference token-limit rate
    k2 = log_rows(ROOT, model_name, "fanin", "real") or log_rows(PAPER2, model_name, "fanin", "real")
    ref = None
    if k2:
        ref = sum(any(r.get(f"hit_limit_agent{i}") for i in range(3)) for r in k2.values()) / len(k2)
    for label, rows in ((f"real K={k}", real), (f"merge_concat K={k}", concat), (f"merge_right_aligned K={k}", ra)):
        row_hygiene(label, rows, n, limit_ref=ref)
    if real and concat and set(real) == set(concat):
        same = [q for q in real if str(real[q].get("predicted")) == str(concat[q].get("predicted"))]
        check(len(same) == n, f"merge_concat == real on {len(same)}/{n} questions (must be {n}/{n})")
    for label, rows in ((f"merge_concat K={k}", concat), (f"merge_right_aligned K={k}", ra)):
        if rows:
            logs = merge_logs(rows)
            lens = {len(m["child_cache_lens"]) if m else None for m in logs}
            check(lens == {k}, f"{label}: every merge log lists {k} children (saw {sorted(map(str, lens))})")


def smoke_fanin_2wiki(n, model_name=QWEN25):
    print(f"fan-in on 2Wiki, K=2 ({model_name})")
    k2 = log_rows(PAPER2, model_name, "fanin", "real") or log_rows(ROOT, model_name, "fanin", "real")   # hotpot K=2 reference rate
    ref = None if not k2 else sum(any(r.get(f"hit_limit_agent{i}") for i in range(3)) for r in k2.values()) / len(k2)
    arms = {}
    for arm, relay in (("real", "cache"), ("merge_right_aligned", "cache"), ("real", "text"), ("none", "cache")):
        rows = first_n(log_rows(ROOT, model_name, "fanin", arm, relay=relay, dataset="2wiki"), n)
        arms[(arm, relay)] = rows
        row_hygiene(f"{arm}@{relay} (2Wiki)", rows, n, limit_ref=ref)
    ra = arms[("merge_right_aligned", "cache")]
    if ra:
        lens = {len(m["child_cache_lens"]) if m else None for m in merge_logs(ra)}
        check(lens == {2}, f"merge_right_aligned (2Wiki): every merge log lists 2 children (saw {sorted(map(str, lens))})")
    real = arms[("real", "cache")]
    if real and ra:   # the children of the merge arm are the real arm's: a 2Wiki sample's passages must be 10 and split 5/5
        check(all(len(r.get("agents", [])) >= 3 for r in real.values()), "real (2Wiki): every row logs two children and an aggregator")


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


def smoke_delegation_c(n, model_name=QWEN25, dataset="hotpotqa", arms=("real_sinks_only", "real_top10_ctx"), first_qid=None):
    """first_qid: check the log rows of questions first_qid .. first_qid+n-1 (a cell with an offset), not the n lowest."""
    print(f"delegation C ({model_name}, {dataset}, arms {list(arms)})")
    for arm in arms:
        rows = log_rows(ROOT, model_name, "delegation_v2", arm, dataset=dataset)
        if first_qid is None:
            rows = first_n(rows, n)
        elif rows is not None:
            rows = {q: rows[q] for q in range(first_qid, first_qid + n) if q in rows}
        if not row_hygiene(f"{arm} ({model_name.split('/')[-1]})", rows, n, delegation=True):
            continue
        if arm not in ("real_sinks_only", "real_top10_ctx"):
            continue   # real / real_prefix / text / none: hygiene only (their splice is the whole answer or the whole prompt)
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


MISTRAL = "mistralai/Mistral-7B-Instruct-v0.3"
QWEN3 = "Qwen/Qwen3-8B"


def smoke_cells(n, cells=("p2_fanin_order_qwen25_n300", "p2_fanin_k3_qwen25_n100", "deleg2_c_qwen25_hotpot")):
    for cell in cells:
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
        offset = cell["qid_range"][0] if "qid_range" in cell else cell.get("offset", 0)
        if (offset or "qid_range" in cell) and not smoke:
            check(qids == set(range(offset, offset + want)), f"{arm}: qids are exactly {offset}-{offset + want - 1}")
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


def verify_scaling(model, subdir="relay_scaling"):
    import json
    folder = ROOT / "results" / subdir
    summary = folder / f"{model}.summary.json"
    check(summary.exists(), f"{model}.summary.json exists in results/{subdir}")
    if summary.exists() and subdir != "relay_scaling":   # the memory-safe version records its own limits
        d = json.load(open(summary, encoding="utf-8"))
        check(d.get("attn_implementation") == "sdpa", f"attention is sdpa (saw {d.get('attn_implementation')})")
        check(bool(d.get("within_limit")), f"worst peak allocated {d.get('worst_peak_allocated_gb', float('nan')):.1f} GB is under the "
                                           f"{d.get('peak_limit_gb')} GB limit (reserved {d.get('worst_peak_reserved_gb', float('nan')):.1f} GB)")
    rows = read_jsonl(folder / f"{model}.jsonl") or []
    check(len(rows) >= (5 if subdir == 'relay_scaling' else 15), f"{model}.jsonl has {len(rows)} measurement rows (articles x lengths)")
    check(all(math.isfinite(float(r["cache_receiver_s"])) and math.isfinite(float(r["text_receiver_s"])) for r in rows),
          "all receiver times are finite")


def smoke_confirm(n):
    """The gate of the confirmatory run (R-055): the smoke rows are questions offset .. offset+n-1, and the splices are exact."""
    cell = matrix_cells()["deleg2_c_confirm_mistral"]
    offset = cell["offset"]
    verify_rows(cell["id"], n, smoke=True)
    folder = ROOT / "results" / "matrix_smoke" / cell["id"]
    for arm in cell["arms"]:
        qids = sorted(r["qid"] for r in (read_jsonl(folder / f"{arm}.jsonl") or []))
        check(qids == list(range(offset, offset + n)), f"{arm}: smoke qids are exactly {offset}-{offset + n - 1} (got {qids[:3]}...)")
    smoke_delegation_c(n, MISTRAL, "hotpotqa", tuple(cell["arms"]), first_qid=offset)


def expected_context_kept(prompt_len, frac):
    """Context tokens a pruned child keeps: the first 8 plus ceil(frac * prompt_len) of the rest (R-064)."""
    sinks = min(8, prompt_len)
    return sinks + min(prompt_len - sinks, math.ceil(frac * prompt_len))


def check_prune_logs(arm, rows, k, frac, mode):
    """Every merge log of a pruned arm lists k children with the exact kept counts."""
    wrong = []
    for q, merge in zip(rows, merge_logs(rows)):
        prune = (merge or {}).get("prune")
        ok = bool(prune) and prune["mode"] == mode and len(prune["per_child"]) == k
        if ok:
            for child, full, kept in zip(prune["per_child"], prune["full_cache_lens"], merge["child_cache_lens"]):
                pl = child["prompt_len"]
                ok = ok and (child["context_kept"] == expected_context_kept(pl, frac) and child["answer_kept"] == full - pl
                             and child["relayed_tokens"] == kept == child["context_kept"] + child["answer_kept"])
        if not ok:
            wrong.append(q)
    check(not wrong, f"{arm}: every merge log has mode {mode}, {k} children and the exact kept counts  {wrong[:5]}")


def aggregator_ids(row):
    return row["agents"][-1]["gen_ids"] if row.get("agents") else None


def smoke_wave_a(n, model_name=QWEN25, k=4, first_qid=400):
    """The Wave A gate (R-064): the 100% arms reproduce the full merges token for token, and pruning keeps exact counts."""
    cell = "wavea_smoke_k4_qwen25"
    arms = matrix_cells()[cell]["arms"]
    verify_rows(cell, n, smoke=True)
    logs = {}
    for arm in arms:
        rows = log_rows(ROOT, model_name, "fanin", arm, n_children=k)
        if rows is not None:
            rows = {q: rows[q] for q in range(first_qid, first_qid + n) if q in rows}
        row_hygiene(arm, rows, n)
        logs[arm] = rows or {}
    for a, b in (("merge_concat", "real"), ("merge_pruned100_concat", "merge_concat"),
                 ("merge_pruned100_right_aligned", "merge_right_aligned")):
        shared = [q for q in logs[a] if q in logs[b]]
        same = [q for q in shared if aggregator_ids(logs[a][q]) == aggregator_ids(logs[b][q])]
        check(len(shared) == n and len(same) == n, f"{a} == {b}: same aggregator token ids on {len(same)}/{n} (must be {n}/{n})")
    for arm, frac, mode in (("merge_pruned100_concat", 1.0, "top"), ("merge_pruned100_right_aligned", 1.0, "top"),
                            ("merge_pruned10_right_aligned", 0.10, "top"), ("merge_random10_right_aligned", 0.10, "random")):
        if logs.get(arm):
            check_prune_logs(arm, logs[arm], k, frac, mode)


def verify_selected():
    """Wave A stage 1 is done: the chosen p is on file and is one of the registered values."""
    import json
    path = ROOT / "results" / "wave_a" / "selected_p.json"
    if check(path.exists(), "results/wave_a/selected_p.json exists"):
        p = json.loads(path.read_text(encoding="utf-8")).get("p")
        check(p in (10, 20, 30), f"selected p is one of 10, 20, 30 (got {p})")


def verify_entropy(model="Qwen2.5-7B-Instruct", n=50, first_qid=100, ks=(2, 3, 4)):
    """The attention-entropy diagnostic has a summary over n questions for each K in ks (default 2, 3 and 4)."""
    import json
    for k in ks:
        path = ROOT / "results" / "fanin_attention" / f"{model}_n{n}_k{k}_q{first_qid}.summary.json"
        if check(path.exists(), f"{path.name} exists"):
            got = json.loads(path.read_text(encoding="utf-8")).get("n")
            check(got == n, f"K={k}: {got} questions (want {n})")


def verify_meankey(model):
    path = ROOT / "results" / "attention_mass" / f"{model}_hotpotqa_meankey20.summary.json"
    check(path.exists(), f"{path.relative_to(ROOT)} exists")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--set", choices=["a", "b", "c", "d", "e"], default="a",
                   help="a: the first gate (Qwen2.5 order / K=3 / C). b: Mistral and Qwen3-8B C, Qwen3-8B K=3 and K=4. "
                        "c (batch 3): Qwen2.5 2Wiki fan-in, Mistral K=3, Qwen2.5 2Wiki delegation C. "
                        "d: the confirmatory delegation run, Mistral questions 100-109. e: Wave A, Qwen2.5 K=4 questions 400-409")
    c = sub.add_parser("cell")
    c.add_argument("cell_id")
    t = sub.add_parser("trunc")
    t.add_argument("--out_dir", default="results/acl_trunc15")
    sub.add_parser("selected")
    e = sub.add_parser("entropy")
    e.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4], help="which K values to check (2 and 4 when step 6 was skipped)")
    mk = sub.add_parser("meankey")
    mk.add_argument("--model", required=True)
    r = sub.add_parser("scaling")
    r.add_argument("--model", required=True)
    r.add_argument("--subdir", default="relay_scaling")
    args = ap.parse_args()
    if args.cmd == "smoke" and args.set == "b":
        smoke_cells(args.n, ("deleg2_c_mistral_hotpot", "deleg2_c_qwen3_8b_hotpot", "p2_fanin_k3_qwen3_8b_n100",
                             "p2_fanin_k4_qwen3_8b_n100"))
        smoke_fanin_k(args.n, QWEN3, 3)
        smoke_fanin_k(args.n, QWEN3, 4)
        smoke_delegation_c(args.n, MISTRAL)
        smoke_delegation_c(args.n, QWEN3)
    elif args.cmd == "smoke" and args.set == "c":
        smoke_cells(args.n, ("p2_fanin_merge_qwen25_2wiki_n300", "p2_fanin_k3_mistral_n100", "deleg2_c_qwen25_2wiki"))
        smoke_fanin_2wiki(args.n, QWEN25)
        smoke_fanin_k(args.n, MISTRAL, 3)
        smoke_delegation_c(args.n, QWEN25, "2wiki", ("real", "real_sinks_only", "real_top10_ctx", "real_prefix", "none"))
    elif args.cmd == "smoke" and args.set == "d":
        smoke_confirm(args.n)
    elif args.cmd == "smoke" and args.set == "e":
        smoke_wave_a(args.n)
    elif args.cmd == "smoke":
        smoke_cells(args.n)
        smoke_fanin_k(args.n, QWEN25, 3)
        smoke_fanin_order(args.n)
        smoke_delegation_c(args.n)
    elif args.cmd == "trunc":
        verify_trunc(args.out_dir)
    elif args.cmd == "selected":
        verify_selected()
    elif args.cmd == "entropy":
        verify_entropy(ks=tuple(args.ks))
    elif args.cmd == "meankey":
        verify_meankey(args.model)
    elif args.cmd == "scaling":
        verify_scaling(args.model, args.subdir)
    else:
        verify_rows(args.cell_id)
    print("\nRESULT: " + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED"))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
