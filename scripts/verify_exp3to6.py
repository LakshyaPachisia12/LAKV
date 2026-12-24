"""Gates for the novelty-wave chain experiments (RESULTS_LOG R-096 to R-099). CPU only, loads no model.

  python scripts/verify_exp3to6.py <cell id> [--smoke]

Reads the per-question logs of every arm of the cell (logs/run_condition) and checks, per family, that the intervention
really happened. A failed check means the cell does not measure what it claims, so it is not read:
  lb_*  agent 0 produced at most N tokens (N = 0: none, and the receiver's cache is the sender's prompt plus at most the
        stop-token tail); the distractor arm's sender prompt holds the task, not the question, and keeps the passages.
  rc_*  the sender's prompt holds the suffix and no other agent's does.
  bp_*  both relay hops carry a band_wrong / band_zero10 audit entry with the band's layers (the exact layers of that band
        for the model's depth).
  rc_*_masksys_*  both relay hops carry a region audit entry (sender_suffix) hiding a plausible number of tokens inside the
        sender's prompt (R-118).
  sd_*  every row has depth + 1 agents; relayed cache lengths grow along the chain.
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAIL_SLACK = 3   # tokens the D3 stop tail may add to a relayed cache
MODEL_NAMES = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
               "qwen3_8b": "Qwen/Qwen3-8B", "llama31": "meta-llama/Llama-3.1-8B-Instruct",
               "qwen25_14b": "Qwen/Qwen2.5-14B-Instruct", "olmo2": "allenai/OLMo-2-1124-7B-Instruct"}
LAYER_COUNTS = {"qwen25": 28, "mistral": 32, "qwen3_8b": 36, "llama31": 32, "qwen25_14b": 48, "olmo2": 32}
SUFFIX_TOKENS = (15, 80)   # the two sender suffixes are about 30 and 45 tokens long


def latest_by_qid(rows):
    return {r["qid"]: r for r in rows}


def check_rows(cell: dict, arm: str, rows: list) -> list:
    """Problems found in one arm's logged rows (a list of strings; empty = pass)."""
    from lakv import novelty_arms as na
    ov = cell.get("overrides", {})
    problems = []
    scored = [r for r in rows if r.get("skip_reason") is None]
    if not scored:
        return [f"{cell['id']}/{arm}: no scored rows"]
    n_hops = ov.get("depth", 2)
    for r in scored:
        agents = r["agents"]
        q = r["qid"]
        if len(agents) != n_hops + 1:
            problems.append(f"q{q}: {len(agents)} agents, want {n_hops + 1}")
            continue
        if arm == "none":
            # the no-cache arm (R-128): every receiver starts from nothing, and the audit says the cache was dropped
            if any(x["relayed_cache_len"] != 0 for x in agents[1:]):
                problems.append(f"q{q}: arm none but a receiver holds a relayed cache {[x['relayed_cache_len'] for x in agents[1:]]}")
            dropped = [e for e in r.get("audit_logs", []) if e.get("mode") == "dropped"]
            if [e.get("agent_idx") for e in dropped] != list(range(1, n_hops + 1)):
                problems.append(f"q{q}: arm none, dropped entries at {[e.get('agent_idx') for e in dropped]}, want agents 1..{n_hops}")
        if "sender_tokens" in ov:
            cap = ov["sender_tokens"]
            if agents[0]["gen_tokens"] > cap:
                problems.append(f"q{q}: sender wrote {agents[0]['gen_tokens']} tokens, cap {cap}")
            if cap == 0 and not arm.endswith("@text"):
                extra = agents[1]["relayed_cache_len"] - len(agents[0]["prompt_ids"])
                if not 0 <= extra <= TAIL_SLACK:
                    problems.append(f"q{q}: receiver's cache is {extra} longer than the sender's prompt")
            if cap == 0 and arm.endswith("@text") and "'s response:\n" not in agents[1]["prompt"] + "'s response:\n":
                problems.append(f"q{q}: text relay prompt malformed")
            if cap == 0 and arm.endswith("@text") and ov.get("content_matched"):
                # the "full text" arm: the receiver re-reads the sender's whole prompt stream, passages included
                hop = (r.get("b1_relay") or {}).get("1")
                if not hop:
                    problems.append(f"q{q}: no b1_relay record for the receiver's stream")
                else:
                    extra = hop["cache_len"] - len(agents[0]["prompt_ids"])
                    if not 0 <= extra <= TAIL_SLACK or hop["text_len"] != hop["cache_len"]:
                        problems.append(f"q{q}: receiver's stream is {extra} longer than the sender's prompt "
                                        f"(text {hop['text_len']}, cache {hop['cache_len']})")
        if "sender_task" in ov:
            prompt = agents[0]["prompt"]
            if na.SENDER_TASKS[ov["sender_task"]] not in prompt or "Context:" not in prompt:
                problems.append(f"q{q}: sender prompt lacks the task or the passages")
            if r["question"].split("\n\nQuestion: ")[-1] in prompt:
                problems.append(f"q{q}: the real question is still in the sender's prompt")
        if "sender_system" in ov:
            suffix = na.SENDER_SYSTEM_SUFFIXES[ov["sender_system"]]
            if suffix not in agents[0]["prompt"]:
                problems.append(f"q{q}: sender prompt lacks the suffix")
            if any(suffix in a["prompt"] for a in agents[1:]):
                problems.append(f"q{q}: a receiver's prompt holds the sender-only suffix")
        if "band" in ov:
            logs = [e for e in r.get("audit_logs", []) if str(e.get("mode", "")).startswith("band_")]
            want = f"band_{ov['band_op']}"
            if len(logs) != n_hops or any(e["mode"] != want for e in logs):
                problems.append(f"q{q}: audit entries {[e.get('mode') for e in logs]}, want {n_hops} x {want}")
            else:
                if not logs[0]["band_layers"]:
                    problems.append(f"q{q}: empty band")
                n_layers = LAYER_COUNTS.get(cell.get("model"))
                if n_layers is not None:
                    want_layers = na.band_layers(n_layers, ov["band"])
                    for e in logs:
                        if list(e["band_layers"]) != want_layers:
                            problems.append(f"q{q}: band {ov['band']} layers {e['band_layers']}, want {want_layers}")
                            break
        if ov.get("mask_sender_sys"):
            regions = [e for e in r.get("audit_logs", []) if e.get("mode") == "region"]
            if [e.get("agent_idx") for e in regions] != list(range(1, n_hops + 1)) \
                    or any(e.get("region_masked") != "sender_suffix" for e in regions):
                problems.append(f"q{q}: region entries {[(e.get('agent_idx'), e.get('region_masked')) for e in regions]}, "
                                f"want sender_suffix at agents 1..{n_hops}")
            else:
                for e in regions:
                    a, b = e["ranges"][0] if len(e["ranges"]) == 1 else (None, None)
                    sender_len = len(agents[0]["prompt_ids"])
                    if a is None or not (0 <= a < b <= sender_len) or not SUFFIX_TOKENS[0] <= b - a <= SUFFIX_TOKENS[1] \
                            or e["mask_n_hidden"] != b - a:
                        problems.append(f"q{q}: agent {e['agent_idx']} hides {e.get('ranges')} ({e.get('mask_n_hidden')} "
                                        f"positions) of a {sender_len}-token sender prompt")
                        break
        elif any(e.get("mode") == "region" for e in r.get("audit_logs", [])):
            problems.append(f"q{q}: a region mask is logged but the cell does not ask for one")
        if n_hops > 2 and not arm.endswith("@text"):
            lens = [a["relayed_cache_len"] for a in agents[1:]]
            if any(b <= a for a, b in zip(lens, lens[1:])):
                problems.append(f"q{q}: relayed cache lengths {lens} do not grow")
    return problems[:20]


def rows_for(cell: dict, arm: str, log_root: Path, qids=None) -> list:
    """The logged rows of one arm of a cell: logs whose file name holds the arm's config name and whose params match the
    arm and the cell's overrides. The last row of each question wins (a rerun replaces an earlier one)."""
    from harness.condition_plan import NOVELTY_KEYS, make_plan
    arm_name, relay = (arm.split("@") + ["cache"])[:2] if "@" in arm else (arm, "cache")
    ov = cell.get("overrides", {})
    base = {"model": "x", "dataset": cell["dataset"], "layout": cell["layout"], "relay": relay, "arm": arm_name,
            "prompt_template": "v2_neutral_c", "max_new_tokens": 448}
    base.update({k: v for k, v in ov.items() if k not in ("max_new_tokens",)})
    config = make_plan(base).config_name
    # dataset is part of the match: the log file name does not carry it for the glob below, and MuSiQue (sd_*) rows of the
    # same config name would otherwise replace the HotpotQA rows of the same question ids.
    # the model is part of the match: rows of the same config name from another model's log folder (a Qwen2.5 band cell
    # next to a Mistral one) must not replace this model's rows of the same question id
    wanted = {"arm": arm_name, "relay": relay, "dataset": cell["dataset"], **{k: v for k, v in ov.items()}}
    hf_name = MODEL_NAMES.get(cell.get("model"))
    if hf_name:
        wanted["model"] = hf_name
    found = {}
    for path in Path(log_root).glob(f"*/*_{config}_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            params = row.get("params", {})
            # a row that carries a novelty setting the cell does not have belongs to another cell of the same config name
            # (plain A_nopass rows are shared by the lb_, rc_, bp_ and sd_ cells), so it must not stand in for this arm
            if any(k in params and k not in ov for k in NOVELTY_KEYS):
                continue
            if all(params.get(k) == v for k, v in wanted.items()):
                found[row["qid"]] = row
    if qids is not None:
        found = {q: r for q, r in found.items() if q in set(qids)}
    return list(found.values())


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit(__doc__)
    matrix = yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))
    cell = {c["id"]: c for c in matrix["cells"]}[args[0]]
    want = 10 if "--smoke" in sys.argv else cell["n"]
    first = cell["qid_range"][0] if "qid_range" in cell else cell.get("offset", 0)
    qids = range(first, first + want)
    bad = []
    for arm in cell["arms"]:
        rows = rows_for(cell, arm, ROOT / "logs" / "run_condition", qids)
        problems = check_rows(cell, arm, rows)
        print(f"  {arm:<12} {len(rows)} rows, {len(problems)} problems")
        if len(rows) < want:
            problems.append(f"{cell['id']}/{arm}: {len(rows)} rows, want {want}")
        bad += problems
    for p in bad[:20]:
        print("  FAIL", p)
    print("PASS" if not bad else f"FAIL: {len(bad)} problems")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
