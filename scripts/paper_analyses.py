"""CPU-only analyses of every finished matrix cell (docs/plans/EXPERIMENT_LIST_DEC7.md, A1-A6). No model, no GPU.

  python scripts/paper_analyses.py                       # this worktree's results/matrix
  python scripts/paper_analyses.py --roots . ../paper2-fanin

For each root it reads results/matrix/<cell>/<arm>.jsonl (the scored rows) and joins them to the per-question logs in
logs/run_condition/<model>/*.jsonl on (params, qid). Each matrix row stores the exact params it ran with, and each log row
stores the same params, so the join needs no guessing about file names.

Writes results/analysis/paper_analyses.md (tables) and paper_analyses.json (the same numbers):
  A1  exact match and token F1 per cell and arm; paired F1 and EM differences against the cell's `real` arm.
  A2  equivalence (TOST) of real vs real@text in every content-matched (B1) cell: 90% paired bootstrap CI inside
      +/- MARGIN points. MARGIN is fixed in EXPERIMENT_LIST_DEC7.md section 5 (A2).
  A3  accuracy vs receiver cost: real, content-matched text, message-style text per model (prefill tokens the receivers
      feed through the model themselves; the cache arm's relayed cache is not counted, it is reused).
  A4  limit-hit sensitivity: as scored / hits counted wrong / hits excluded, per cell and arm.
  A5  wrong-arm questions with no donor: which, how long, and real accuracy on them vs the rest.
  A6  answer format per arm: mean answer length, abstentions ("None", "Not specified", ...), empty answers.
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from harness.stats import bootstrap_diff_ci, exact_mcnemar_p  # noqa: E402

MARGIN = 5.0          # equivalence margin in accuracy points (A2), set 7 Dec 2026 before the D4 cells
TOST_ALPHA = 0.10     # two one-sided tests at 5% each = a 90% CI inside the margin
N_BOOT = 10000
ABSTAIN = re.compile(r"^\s*(none|not (specified|mentioned|available|provided|given|stated|found|known|enough)|unknown|"
                     r"n/?a|cannot|can ?not|no answer|insufficient|there is no|the (passages|context) do(es)? not)",
                     re.IGNORECASE)
HIT_KEYS = ("hit_limit_agent0", "hit_limit_agent1", "hit_limit_agent2")


# ── loading ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def params_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_log_index(root: str) -> Dict[Tuple[str, int], dict]:
    """(params key, qid) -> the last log row with those params. Later runs of the same params overwrite earlier ones."""
    index = {}
    for path in sorted(glob.glob(os.path.join(root, "logs", "run_condition", "*", "*.jsonl"))):
        for row in read_jsonl(path):
            if "params" in row and "qid" in row:
                index[(params_key(row["params"]), row["qid"])] = row
    return index


def load_cells(root: str) -> Dict[str, Dict[str, List[dict]]]:
    """cell -> arm -> scored matrix rows."""
    cells = {}
    for path in sorted(glob.glob(os.path.join(root, "results", "matrix", "*", "*.jsonl"))):
        cell = os.path.basename(os.path.dirname(path))
        rows = read_jsonl(path)
        if rows:
            cells.setdefault(cell, {})[rows[0]["arm"]] = rows
    return cells


def join(rows: List[dict], index: Dict[Tuple[str, int], dict]) -> List[dict]:
    """Each matrix row with its log row under 'log' (None if not found)."""
    return [dict(r, log=index.get((params_key(r["params"]), r["qid"]))) for r in rows]


# ── per-row quantities ──────────────────────────────────────────────────────────────────────────────────────────────

def any_hit(row: dict) -> bool:
    return any(bool(row.get(k)) for k in HIT_KEYS)


def em_view(rows: List[dict], view: str) -> Dict[int, int]:
    """qid -> 0/1 exact match. view: 'scored' (as scored), 'hits_wrong' (a limit hit counts as wrong), 'hits_excluded'."""
    out = {}
    for r in rows:
        if r.get("correct") is None:
            continue
        if view == "hits_excluded" and any_hit(r):
            continue
        out[r["qid"]] = 0 if (view == "hits_wrong" and any_hit(r)) else int(r["correct"])
    return out


def f1_view(rows: List[dict]) -> Dict[int, float]:
    """qid -> token F1 from the log row (scored questions with a log row and an F1 only)."""
    out = {}
    for r in rows:
        log = r.get("log")
        if r.get("correct") is None or log is None or log.get("f1") is None:
            continue
        out[r["qid"]] = float(log["f1"])
    return out


def receiver_prefill(log: Optional[dict]) -> Optional[int]:
    if not log or not log.get("agents"):
        return None
    return sum(len(a.get("prompt_ids") or []) for a in log["agents"][1:])


def mean(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def pct(d: Dict[int, float]) -> Optional[float]:
    return 100.0 * sum(d.values()) / len(d) if d else None


# ── A1 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def a1_rows(cell: str, arms: Dict[str, List[dict]]) -> List[dict]:
    out = []
    ref = arms.get("real")
    for arm, rows in arms.items():
        em, f1 = em_view(rows, "scored"), f1_view(rows)
        entry = {"cell": cell, "arm": arm, "n": len(em), "em": pct(em), "f1": pct(f1), "n_f1": len(f1)}
        if ref is not None and arm != "real":
            ref_em, ref_f1 = em_view(ref, "scored"), f1_view(ref)
            shared = set(em) & set(ref_em)
            if shared:
                a_only = sum(1 for q in shared if em[q] and not ref_em[q])
                b_only = sum(1 for q in shared if ref_em[q] and not em[q])
                entry["em_vs_real"] = bootstrap_diff_ci({q: em[q] for q in shared}, {q: ref_em[q] for q in shared},
                                                        n_boot=N_BOOT, seed=0)
                entry["em_vs_real_p"] = exact_mcnemar_p(a_only, b_only)
            shared_f = set(f1) & set(ref_f1)
            if shared_f:
                entry["f1_vs_real"] = bootstrap_diff_ci({q: f1[q] for q in shared_f}, {q: ref_f1[q] for q in shared_f},
                                                        n_boot=N_BOOT, seed=0)
        out.append(entry)
    return out


# ── A2 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def tost(a: Dict[int, float], b: Dict[int, float], margin: float = MARGIN) -> dict:
    """Paired equivalence: the (1 - 2*alpha) bootstrap CI of a - b lies inside +/- margin."""
    shared = sorted(set(a) & set(b))
    ci = bootstrap_diff_ci({q: a[q] for q in shared}, {q: b[q] for q in shared}, n_boot=N_BOOT, seed=0,
                           alpha=2 * TOST_ALPHA)
    return {"n": len(shared), "diff": ci["diff"], "ci90": [ci["low"], ci["high"]],
            "equivalent": -margin < ci["low"] and ci["high"] < margin}


def a2_rows(cell: str, arms: Dict[str, List[dict]]) -> List[dict]:
    """Only content-matched cells: there the claim is equivalence. Elsewhere text gets less content by design."""
    if "real" not in arms or "real@text" not in arms:
        return []
    if not arms["real"][0]["params"].get("content_matched"):
        return []
    out = []
    for metric, view in (("EM as scored", "scored"), ("EM hits as wrong", "hits_wrong"), ("F1", "f1")):
        if view == "f1":
            a, b = f1_view(arms["real"]), f1_view(arms["real@text"])
        else:
            a, b = em_view(arms["real"], view), em_view(arms["real@text"], view)
        if set(a) & set(b):
            out.append({"cell": cell, "metric": metric, **tost(a, b)})
    return out


# ── A3 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def arm_cost(rows: List[dict]) -> dict:
    return {"em": pct(em_view(rows, "scored")), "f1": pct(f1_view(rows)),
            "prefill": mean(receiver_prefill(r.get("log")) for r in rows), "n": len(em_view(rows, "scored"))}


# ── A4 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def a4_rows(cell: str, arms: Dict[str, List[dict]]) -> List[dict]:
    out = []
    for arm, rows in arms.items():
        scored = [r for r in rows if r.get("correct") is not None]
        out.append({"cell": cell, "arm": arm, "n": len(scored), "hits": sum(any_hit(r) for r in scored),
                    "scored": pct(em_view(rows, "scored")), "hits_wrong": pct(em_view(rows, "hits_wrong")),
                    "hits_excluded": pct(em_view(rows, "hits_excluded")),
                    "n_excluded_view": len(em_view(rows, "hits_excluded"))})
    return out


# ── A5 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def a5_row(cell: str, arms: Dict[str, List[dict]]) -> Optional[dict]:
    if "wrong" not in arms or "real" not in arms:
        return None
    missing = sorted(r["qid"] for r in arms["wrong"] if r.get("correct") is None)
    if not missing:
        return {"cell": cell, "missing": []}
    real = {r["qid"]: r for r in arms["real"]}
    real_em = em_view(arms["real"], "scored")
    in_missing = [real_em[q] for q in missing if q in real_em]
    rest = [v for q, v in real_em.items() if q not in missing]

    def qlen(q):
        log = real.get(q, {}).get("log")
        return len(log["agents"][0]["prompt_ids"]) if log and log.get("agents") else None
    lengths_missing = [qlen(q) for q in missing]
    lengths_rest = [qlen(q) for q in real_em if q not in missing]
    return {"cell": cell, "missing": missing, "n_missing": len(missing),
            "real_em_missing": 100.0 * sum(in_missing) / len(in_missing) if in_missing else None,
            "real_em_rest": 100.0 * sum(rest) / len(rest) if rest else None,
            "sender_prompt_tokens_missing": mean(lengths_missing), "sender_prompt_tokens_rest": mean(lengths_rest)}


# ── A6 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def a6_rows(cell: str, arms: Dict[str, List[dict]]) -> List[dict]:
    out = []
    for arm, rows in arms.items():
        preds = [(r["log"].get("predicted") or "") for r in rows if r.get("log") and r.get("correct") is not None]
        if not preds:
            continue
        out.append({"cell": cell, "arm": arm, "n": len(preds), "mean_chars": statistics.mean(len(p) for p in preds),
                    "abstain_pct": 100.0 * sum(bool(ABSTAIN.match(p)) for p in preds) / len(preds),
                    "empty_pct": 100.0 * sum(not p.strip() for p in preds) / len(preds),
                    "long_pct": 100.0 * sum(len(p) > 150 for p in preds) / len(preds)})
    return out


# ── report ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def fmt_ci(ci):
    return "-" if not ci else f"{ci['diff']:+.1f} [{ci['low']:+.1f}, {ci['high']:+.1f}]"


def model_of(arms: Dict[str, List[dict]]) -> str:
    rows = next(iter(arms.values()))
    return rows[0]["params"]["model"].split("/")[-1]


def build(roots: List[str]) -> dict:
    result = {"A1": [], "A2": [], "A3": [], "A4": [], "A5": [], "A6": [], "join": []}
    cost: Dict[Tuple[str, str], Dict[str, dict]] = {}
    for root in roots:
        index = load_log_index(root)
        for cell, arms in sorted(load_cells(root).items()):
            arms = {arm: join(rows, index) for arm, rows in arms.items()}
            joined = sum(1 for rows in arms.values() for r in rows if r["log"] is not None)
            total = sum(len(rows) for rows in arms.values())
            result["join"].append({"root": root, "cell": cell, "joined": joined, "rows": total})
            result["A1"] += a1_rows(cell, arms)
            result["A2"] += a2_rows(cell, arms)
            result["A4"] += a4_rows(cell, arms)
            a5 = a5_row(cell, arms)
            if a5:
                result["A5"].append(a5)
            result["A6"] += a6_rows(cell, arms)
            params = next(iter(arms.values()))[0]["params"]
            # the n=300 cells only: the 512-token controls are a different budget on 100 questions
            if params["layout"] == "chain" and "real@text" in arms and not cell.startswith("ctrl512"):
                key = (model_of(arms), params["dataset"])
                kind = "content_matched_text" if params.get("content_matched") else "message_text"
                cost.setdefault(key, {})[kind] = dict(arm_cost(arms["real@text"]), cell=cell)
                cost[key].setdefault("cache_" + kind, dict(arm_cost(arms["real"]), cell=cell))
    for (model, dataset), d in sorted(cost.items()):
        result["A3"].append({"model": model, "dataset": dataset, **d})
    return result


def to_markdown(r: dict) -> str:
    lines = ["# Paper analyses (CPU, from saved rows)", "",
             f"Generated by `scripts/paper_analyses.py`. EM = exact match (the matrix `correct` field). F1 = token F1 from "
             f"the per-question logs. Bootstrap: {N_BOOT} paired resamples, seed 0. TOST margin: +/-{MARGIN} points, "
             f"90% CI.", ""]
    lines += ["## Join check (matrix rows matched to a log row)", "", "| Root | Cell | Joined / rows |", "|---|---|---|"]
    lines += [f"| {j['root']} | {j['cell']} | {j['joined']} / {j['rows']} |" for j in r["join"]]
    lines += ["", "## A1 Exact match and F1 per arm, with paired differences against `real`", "",
              "| Cell | Arm | n | EM | F1 | EM vs real, 95% CI | McNemar p | F1 vs real, 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for e in r["A1"]:
        lines.append(f"| {e['cell']} | {e['arm']} | {e['n']} | {fmt(e['em'])} | {fmt(e['f1'])} | "
                     f"{fmt_ci(e.get('em_vs_real'))} | {fmt(e.get('em_vs_real_p'), 3) if 'em_vs_real_p' in e else '-'} | "
                     f"{fmt_ci(e.get('f1_vs_real'))} |")
    lines += ["", f"## A2 Equivalence of cache and content-matched text (TOST, margin +/-{MARGIN})", "",
              "| Cell | Metric | n | real - real@text | 90% CI | Equivalent? |", "|---|---|---|---|---|---|"]
    for e in r["A2"]:
        lines.append(f"| {e['cell']} | {e['metric']} | {e['n']} | {e['diff']:+.1f} | "
                     f"[{e['ci90'][0]:+.1f}, {e['ci90'][1]:+.1f}] | {'yes' if e['equivalent'] else 'no'} |")
    lines += ["", "## A3 Accuracy vs receiver prefill (chain)", "",
              "Receiver prefill = tokens the Verifier and Finalizer feed through the model themselves.", "",
              "| Model | Dataset | Arm (cell) | n | EM | F1 | Receiver prefill tokens |", "|---|---|---|---|---|---|---|"]
    names = {"cache_message_text": "cache", "message_text": "message text",
             "cache_content_matched_text": "cache (B1 cell)", "content_matched_text": "content-matched text"}
    for e in r["A3"]:
        for kind in ("cache_message_text", "message_text", "cache_content_matched_text", "content_matched_text"):
            if kind in e:
                d = e[kind]
                lines.append(f"| {e['model']} | {e['dataset']} | {names[kind]} ({d['cell']}) | {d['n']} | {fmt(d['em'])} | "
                             f"{fmt(d['f1'])} | {fmt(d['prefill'], 0)} |")
    lines += ["", "## A4 Limit-hit sensitivity", "",
              "| Cell | Arm | n | Any-agent hits | EM as scored | Hits as wrong | Hits excluded (n) |", "|---|---|---|---|---|---|---|"]
    for e in r["A4"]:
        lines.append(f"| {e['cell']} | {e['arm']} | {e['n']} | {e['hits']} | {fmt(e['scored'])} | {fmt(e['hits_wrong'])} | "
                     f"{fmt(e['hits_excluded'])} ({e['n_excluded_view']}) |")
    lines += ["", "## A5 Wrong-arm questions with no donor", "",
              "| Cell | n missing | Real EM on them | Real EM on the rest | Sender prompt tokens (missing / rest) | qids |",
              "|---|---|---|---|---|---|"]
    for e in r["A5"]:
        if not e["missing"]:
            lines.append(f"| {e['cell']} | 0 | - | - | - | - |")
            continue
        lines.append(f"| {e['cell']} | {e['n_missing']} | {fmt(e['real_em_missing'])} | {fmt(e['real_em_rest'])} | "
                     f"{fmt(e['sender_prompt_tokens_missing'], 0)} / {fmt(e['sender_prompt_tokens_rest'], 0)} | "
                     f"{', '.join(map(str, e['missing']))} |")
    lines += ["", "## A6 Answer format per arm", "",
              "| Cell | Arm | n | Mean answer chars | Abstain % | Empty % | > 150 chars % |", "|---|---|---|---|---|---|---|"]
    for e in r["A6"]:
        lines.append(f"| {e['cell']} | {e['arm']} | {e['n']} | {e['mean_chars']:.0f} | {e['abstain_pct']:.1f} | "
                     f"{e['empty_pct']:.1f} | {e['long_pct']:.1f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", default=["."])
    parser.add_argument("--output_dir", default=os.path.join("results", "analysis"))
    args = parser.parse_args(argv)
    result = build(args.roots)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "paper_analyses.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(args.output_dir, "paper_analyses.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(result))
    print(f"wrote {args.output_dir}/paper_analyses.md and .json")


if __name__ == "__main__":
    main()
