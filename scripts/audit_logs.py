"""Phase 0 log audit (PLAN.md): what do the headline cells' saved logs contain?

Reads configs/headline_cells.json and, for every cell and arm, checks:
  - the result file and config exist, number of questions, unique indices;
  - the same question text sits under the same index in all three arms;
  - the model recorded in run metadata, checked against the layer count;
  - which per-question fields exist (prompts, outputs, score, seed, versions, commit);
  - run-level metadata (git commit, dirty flag, library versions, seed, decoding);
  - skipped questions in the wrong (length-matched) arm and why;
  - accuracy over the paired questions, with discordant counts, compared with
    the numbers typed into CLAUDE.md;
  - approximate token-cap hits ("timeouts") per hop, by re-tokenizing the saved text.

CPU only. Writes logs/AUDIT.md and logs/audit_headline_cells.json.

  python scripts/audit_logs.py            # full audit, loads tokenizers (offline cache)
  python scripts/audit_logs.py --no_tokenize
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

LAYERS_BY_MODEL = {
    "Qwen/Qwen2.5-7B-Instruct": 28,
    "mistralai/Mistral-7B-Instruct-v0.3": 32,
    "Qwen/Qwen3-8B": 36,
}
TOKEN_CAP = 512
CAP_SLACK = 2  # re-tokenized text can differ from the generated ids by a token or two
PER_QUESTION_WANTED = ["agent prompts", "outputs", "score", "seed", "model", "versions", "git commit"]


# ── loading ─────────────────────────────────────────────────────────────────


def load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def metadata_for_config(result_file: Path, results: dict, config: str) -> Dict[str, object]:
    """The run metadata that covers `config`.

    Resumed runs write one run_metadata*.json per launch; the merged copy in
    experiment_results.json describes only the last launch. Prefer a file that
    lists this config.
    """
    run_dir = result_file.parent
    candidates = sorted(glob.glob(str(run_dir / "run_metadata*.json")))
    for path in candidates:
        meta = load_json(Path(path))
        if meta is None:
            continue
        configs = meta.get("configs") or []
        decoding = meta.get("decoding_per_config") or {}
        if config in configs or config in decoding:
            return {"source": os.path.basename(path), **meta}
    merged = results.get("_run_metadata")
    if merged:
        return {"source": "experiment_results.json:_run_metadata", **merged}
    return {"source": None}


def load_arm(arm_spec: dict) -> dict:
    result_file = REPO / arm_spec["file"]
    results = load_json(result_file)
    if results is None:
        return {"error": f"missing file {arm_spec['file']}"}
    if arm_spec["config"] not in results:
        return {"error": f"config {arm_spec['config']} not in {arm_spec['file']}"}
    block = results[arm_spec["config"]]
    return {
        "file": arm_spec["file"],
        "config": arm_spec["config"],
        "per_sample": block.get("per_sample", []),
        "summary": block.get("summary", {}),
        "meta": metadata_for_config(result_file, results, arm_spec["config"]),
    }


# ── single checks ───────────────────────────────────────────────────────────


def is_skipped(sample: dict) -> bool:
    for log in sample.get("audit_logs") or []:
        if log.get("skipped"):
            return True
    return False


def per_question_fields(per_sample: List[dict]) -> Dict[str, bool]:
    """Which of the per-question fields CLAUDE.md asks for are in every scored row.

    Skipped rows (no donor) never ran, so they carry no outputs; they are left out.
    """
    per_sample = [s for s in per_sample if not is_skipped(s)]
    if not per_sample:
        return {name: False for name in PER_QUESTION_WANTED}
    keys = set(per_sample[0].keys())
    for sample in per_sample[1:]:
        keys &= set(sample.keys())
    has_prompt_key = any("prompt" in k for k in keys)
    return {
        "agent prompts": has_prompt_key,
        "outputs": "hop_texts" in keys and "raw_answer" in keys,
        "score": "correct" in keys,
        "seed": "seed" in keys,
        "model": "model" in keys,
        "versions": "versions" in keys or "libraries" in keys,
        "git commit": "git_commit" in keys,
    }


def run_level_metadata(meta: dict) -> Dict[str, object]:
    libs = meta.get("libraries") or {}
    decoding = meta.get("decoding_per_config") or {}
    return {
        "source": meta.get("source"),
        "model": meta.get("model"),
        "git_commit": (meta.get("git_commit") or "")[:10] or None,
        "git_dirty": meta.get("git_dirty"),
        "torch": libs.get("torch") or meta.get("torch_version"),
        "transformers": libs.get("transformers") or meta.get("transformers_version"),
        "global_seed": meta.get("global_seed"),
        "audit_donor_seed": meta.get("audit_donor_seed"),
        "has_decoding": bool(decoding),
        "has_dataset_provenance": bool(meta.get("dataset_provenance")),
    }


def layer_count_check(summary: dict, expected_model: str) -> Dict[str, object]:
    layers = summary.get("mean_layers_transmitted")
    expected = LAYERS_BY_MODEL.get(expected_model)
    return {"layers": layers, "expected": expected,
            "ok": layers is not None and expected is not None and int(layers) == expected}


def question_mismatches(arms: Dict[str, dict]) -> int:
    """Number of indices where the arms disagree on the question text."""
    by_arm = {}
    for name, arm in arms.items():
        by_arm[name] = {s["idx"]: s.get("question") for s in arm["per_sample"]}
    common = set.intersection(*(set(m.keys()) for m in by_arm.values()))
    n_bad = 0
    for idx in common:
        texts = {by_arm[name][idx] for name in by_arm}
        if len(texts) != 1:
            n_bad += 1
    return n_bad


def skip_summary(wrong_samples: List[dict]) -> Dict[str, object]:
    reasons = Counter()
    ratios = []
    skipped_idx = []
    for sample in wrong_samples:
        if not is_skipped(sample):
            continue
        skipped_idx.append(sample["idx"])
        for log in sample["audit_logs"]:
            if not log.get("skipped"):
                continue
            reasons[log.get("skip_reason", "unknown")] += 1
            nearest = log.get("nearest_donor_cache_len")
            target = log.get("target_cache_len")
            if nearest and target:
                ratios.append(nearest / target)
    tolerance = None
    for sample in wrong_samples:
        for log in sample.get("audit_logs") or []:
            if log.get("tolerance") is not None:
                tolerance = log["tolerance"]
                break
        if tolerance is not None:
            break
    return {
        "n_skipped": len(skipped_idx),
        "skipped_idx": skipped_idx,
        "reasons": dict(reasons),
        "tolerance": tolerance,
        "nearest_ratio_range": [round(min(ratios), 3), round(max(ratios), 3)] if ratios else None,
    }


def paired_table(arms: Dict[str, dict]) -> Dict[str, object]:
    """Accuracy over questions where the wrong arm was not skipped, plus discordant counts."""
    correct = {}
    for name, arm in arms.items():
        correct[name] = {s["idx"]: int(bool(s.get("correct"))) for s in arm["per_sample"]}
    skipped = {s["idx"] for s in arms["wrong"]["per_sample"] if is_skipped(s)}
    common = set.intersection(*(set(m.keys()) for m in correct.values()))
    paired = sorted(common - skipped)

    table = {"paired_n": len(paired)}
    for name in arms:
        n_right = sum(correct[name][i] for i in paired)
        table[name] = round(100.0 * n_right / max(len(paired), 1), 1)

    for first, second in (("real", "none"), ("real", "wrong"), ("wrong", "none")):
        only_first = sum(1 for i in paired if correct[first][i] == 1 and correct[second][i] == 0)
        only_second = sum(1 for i in paired if correct[first][i] == 0 and correct[second][i] == 1)
        table[f"discordant_{first}_vs_{second}"] = [only_first, only_second]

    full = {}
    for name in arms:
        values = list(correct[name].values())
        full[name] = [sum(values), len(values)]
    table["unpaired_correct_of_n"] = full
    return table


def matches_expected(table: dict, expected: dict) -> List[str]:
    problems = []
    for key in ("real", "none", "wrong", "paired_n"):
        if key not in expected:
            continue
        if abs(float(table[key]) - float(expected[key])) > 0.05:
            problems.append(f"{key}: recomputed {table[key]}, CLAUDE.md says {expected[key]}")
    return problems


# ── token-cap hits ──────────────────────────────────────────────────────────


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)


def cap_hits(per_sample: List[dict], tokenizer) -> Dict[str, int]:
    """Approximate count of hops whose output reached the 512-token cap."""
    hits = Counter()
    for sample in per_sample:
        texts = list(sample.get("hop_texts") or [])
        texts.append(sample.get("raw_answer") or "")
        for hop_idx, text in enumerate(texts):
            n_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            if n_tokens >= TOKEN_CAP - CAP_SLACK:
                hits[f"hop{hop_idx}"] += 1
    return dict(hits)


# ── one cell ────────────────────────────────────────────────────────────────


def audit_cell(cell: dict, tokenizers: Dict[str, object]) -> dict:
    arms = {}
    errors = []
    for name, spec in cell["arms"].items():
        arm = load_arm(spec)
        if "error" in arm:
            errors.append(f"{name}: {arm['error']}")
        else:
            arms[name] = arm
    if errors:
        return {"name": cell["name"], "errors": errors}

    report = {"name": cell["name"], "errors": [], "arms": {}}
    for name, arm in arms.items():
        idxs = [s["idx"] for s in arm["per_sample"]]
        arm_report = {
            "file": arm["file"],
            "config": arm["config"],
            "n": len(idxs),
            "unique_idx": len(set(idxs)) == len(idxs),
            "idx_range": [min(idxs), max(idxs)] if idxs else None,
            "layers": layer_count_check(arm["summary"], cell["model"]),
            "per_question_fields": per_question_fields(arm["per_sample"]),
            "run_metadata": run_level_metadata(arm["meta"]),
        }
        if tokenizers.get(cell["model"]) is not None:
            arm_report["cap_hits"] = cap_hits(arm["per_sample"], tokenizers[cell["model"]])
        report["arms"][name] = arm_report

    report["question_mismatches"] = question_mismatches(arms)
    report["skips"] = skip_summary(arms["wrong"]["per_sample"])
    report["paired"] = paired_table(arms)
    report["expected"] = cell.get("expected", {})
    report["expected_problems"] = matches_expected(report["paired"], report["expected"])
    return report


# ── markdown ────────────────────────────────────────────────────────────────


def yes_no(value) -> str:
    return "yes" if value else "**no**"


def render_markdown(reports: List[dict], tokenized: bool) -> str:
    lines = [
        "# Log audit of the headline cells (Phase 0)",
        "",
        "Generated by `scripts/audit_logs.py` from `configs/headline_cells.json`. Do not edit by hand.",
        "",
        "## 1. Do the saved numbers match CLAUDE.md?",
        "",
        "Accuracy (%) over paired questions (wrong arm not skipped). Discordant counts are",
        "(first arm only correct, second arm only correct).",
        "",
        "| Cell | Paired n | Real | None | Wrong | real/none disc. | real/wrong disc. | wrong/none disc. | Matches CLAUDE.md |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        if r["errors"]:
            lines.append(f"| {r['name']} | ERROR: {'; '.join(r['errors'])} |||||||| ")
            continue
        p = r["paired"]
        match = "yes" if not r["expected_problems"] else "**no**: " + "; ".join(r["expected_problems"])
        lines.append(
            f"| {r['name']} | {p['paired_n']} | {p['real']} | {p['none']} | {p['wrong']} | "
            f"{p['discordant_real_vs_none']} | {p['discordant_real_vs_wrong']} | "
            f"{p['discordant_wrong_vs_none']} | {match} |")

    lines += [
        "",
        "## 2. Why paired n is below n",
        "",
        "| Cell | n | Skipped (wrong arm) | Reason | Tolerance | Nearest donor / target length | Question text mismatches across arms |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        if r["errors"]:
            continue
        s = r["skips"]
        n_wrong = r["arms"]["wrong"]["n"]
        lines.append(f"| {r['name']} | {n_wrong} | {s['n_skipped']} | {s['reasons']} | {s['tolerance']} | "
                     f"{s['nearest_ratio_range']} | {r['question_mismatches']} |")

    lines += [
        "",
        "## 3. What each arm logged",
        "",
        "Per-question fields are checked on every saved row. Run-level fields come from the",
        "run_metadata file that lists the config (or the merged copy).",
        "",
        "| Cell | Arm | File | n | Layers ok | Prompts/q | Outputs/q | Score/q | Seed/q | Versions/q | Commit/q | Run meta source | Commit | Dirty | torch / transformers | Seed (run) | Decoding (run) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        if r["errors"]:
            continue
        for name, a in r["arms"].items():
            f = a["per_question_fields"]
            m = a["run_metadata"]
            lines.append(
                f"| {r['name']} | {name} | `{a['file']}` | {a['n']} | {yes_no(a['layers']['ok'])} "
                f"({a['layers']['layers']}) | {yes_no(f['agent prompts'])} | {yes_no(f['outputs'])} | "
                f"{yes_no(f['score'])} | {yes_no(f['seed'])} | {yes_no(f['versions'])} | {yes_no(f['git commit'])} | "
                f"{m['source']} | {m['git_commit']} | {m['git_dirty']} | {m['torch']} / {m['transformers']} | "
                f"{m['global_seed']} | {yes_no(m['has_decoding'])} |")

    if tokenized:
        lines += [
            "",
            "## 4. Approximate token-cap hits (\"timeouts\")",
            "",
            f"Saved text re-tokenized with the model's tokenizer; a hop counts if it has >= {TOKEN_CAP - CAP_SLACK}",
            f"tokens (cap {TOKEN_CAP}). hop0 = Reasoner, hop1 = Verifier, hop2 = Finalizer. Approximate:",
            "re-tokenizing decoded text can differ from the generated ids by a token or two.",
            "",
            "| Cell | Arm | n | hop0 | hop1 | hop2 |",
            "|---|---|---|---|---|---|",
        ]
        for r in reports:
            if r["errors"]:
                continue
            for name, a in r["arms"].items():
                hits = a.get("cap_hits", {})
                lines.append(f"| {r['name']} | {name} | {a['n']} | {hits.get('hop0', 0)} | "
                             f"{hits.get('hop1', 0)} | {hits.get('hop2', 0)} |")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="configs/headline_cells.json")
    parser.add_argument("--out_dir", default="logs")
    parser.add_argument("--no_tokenize", action="store_true")
    args = parser.parse_args()

    manifest = load_json(REPO / args.manifest)
    tokenizers = {}
    if not args.no_tokenize:
        for cell in manifest["cells"]:
            if cell["model"] not in tokenizers:
                tokenizers[cell["model"]] = load_tokenizer(cell["model"])

    reports = [audit_cell(cell, tokenizers) for cell in manifest["cells"]]

    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit_headline_cells.json").write_text(json.dumps(reports, indent=2, default=str))
    (out_dir / "AUDIT_generated.md").write_text(render_markdown(reports, tokenized=bool(tokenizers)),
                                                encoding="utf-8")
    print(f"wrote {out_dir / 'AUDIT_generated.md'}")


if __name__ == "__main__":
    main()
