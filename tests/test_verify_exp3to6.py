"""CPU tests of the novelty-wave gates (scripts/verify_exp3to6.py) on synthetic log rows."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import verify_exp3to6 as v  # noqa: E402
from lakv import novelty_arms as na  # noqa: E402


def row(q, gens=(0, 5, 5), prompts=None, cache=(30, 40), audit=None, question="Context:\nx\n\nQuestion: who?"):
    prompts = prompts or ["p0", "p1", "p2"]
    agents = [{"agent": i, "prompt": prompts[i], "prompt_ids": list(range(30)) if i == 0 else [1], "output": "o",
               "relayed_cache_len": 0 if i == 0 else cache[i - 1], "gen_tokens": gens[i]} for i in range(len(gens))]
    return {"qid": q, "skip_reason": None, "agents": agents, "audit_logs": audit or [], "question": question}


def test_cap_zero_passes_and_fails():
    cell = {"id": "c", "overrides": {"sender_tokens": 0}}
    assert v.check_rows(cell, "real", [row(0, cache=(31, 40))]) == []
    assert v.check_rows(cell, "real", [row(0, cache=(60, 80))])          # cache longer than the sender's prompt
    assert v.check_rows(cell, "real", [row(0, gens=(3, 5, 5), cache=(30, 40))])   # sender wrote tokens


def test_distractor_requires_task_and_passages():
    cell = {"id": "c", "overrides": {"sender_tokens": 16, "sender_task": "count"}}
    ok = ["Context:\nx\n\nQuestion: " + na.SENDER_TASKS["count"], "p1", "p2"]
    assert v.check_rows(cell, "real", [row(0, gens=(2, 5, 5), prompts=ok, cache=(31, 40))]) == []
    leaked = ["Context:\nx\n\nQuestion: who? " + na.SENDER_TASKS["count"], "p1", "p2"]
    assert v.check_rows(cell, "real", [row(0, gens=(2, 5, 5), prompts=leaked)])


def test_role_suffix_only_on_sender():
    cell = {"id": "c", "overrides": {"sender_system": "caps"}}
    suffix = na.SENDER_SYSTEM_SUFFIXES["caps"]
    assert v.check_rows(cell, "real", [row(0, prompts=["a" + suffix, "b", "c"])]) == []
    assert v.check_rows(cell, "real", [row(0, prompts=["a", "b", "c"])])
    assert v.check_rows(cell, "real", [row(0, prompts=["a" + suffix, "b" + suffix, "c"])])


def test_band_entries_and_depth():
    cell = {"id": "c", "overrides": {"band": "top", "band_op": "wrong"}}
    entry = {"mode": "band_wrong", "band_layers": [19, 20]}
    assert v.check_rows(cell, "real", [row(0, audit=[entry, entry])]) == []
    assert v.check_rows(cell, "real", [row(0, audit=[entry])])
    deep = {"id": "d", "overrides": {"depth": 4}}
    good = row(0, gens=(5,) * 5, prompts=["p"] * 5, cache=(10, 20, 30, 40))
    assert v.check_rows(deep, "real", [good]) == []
    assert v.check_rows(deep, "real", [row(0)])                          # three agents at depth 4
    flat = row(0, gens=(5,) * 5, prompts=["p"] * 5, cache=(10, 10, 30, 40))
    assert v.check_rows(deep, "real", [flat])


def test_no_scored_rows_is_a_problem():
    assert v.check_rows({"id": "c", "overrides": {}}, "real", [{"qid": 0, "skip_reason": "x"}])


def test_rows_for_finds_the_arm_by_config_and_params(tmp_path):
    import json
    cell = {"id": "c", "dataset": "hotpotqa", "layout": "chain", "overrides": {"sender_tokens": 8}}
    folder = tmp_path / "Qwen_abc123"
    folder.mkdir()
    for config, arm, relay in (("A_nopass", "real", "cache"), ("text_agent_nopass", "real", "text")):
        params = {"arm": arm, "relay": relay, "sender_tokens": 8, "dataset": "hotpotqa"}
        other = {"arm": arm, "relay": relay, "sender_tokens": 16, "dataset": "hotpotqa"}
        with open(folder / f"hotpotqa_{config}_v1_tok448_seed0.jsonl", "w") as f:
            f.write(json.dumps({"qid": 0, "params": params, "tag": "mine"}) + "\n")
            f.write(json.dumps({"qid": 1, "params": other}) + "\n")
    cache = v.rows_for(cell, "real", tmp_path)
    text = v.rows_for(cell, "real@text", tmp_path)
    assert [r["qid"] for r in cache] == [0] and [r["qid"] for r in text] == [0]
    assert v.rows_for(cell, "real", tmp_path, qids=[5]) == []


def test_rows_for_ignores_other_datasets_with_the_same_config_name(tmp_path):
    """bp_ref's plain real arm was once checked against MuSiQue rows (4 agents) of the same config name; the dataset is part of the match."""
    import json
    cell = {"id": "c", "dataset": "hotpotqa", "layout": "chain", "overrides": {}}
    folder = tmp_path / "Qwen_abc123"
    folder.mkdir()
    for dataset, n_agents in (("hotpotqa", 3), ("musique", 4)):
        row = {"qid": 0, "agents": [{}] * n_agents, "params": {"arm": "real", "relay": "cache", "dataset": dataset}}
        with open(folder / f"{dataset}_A_nopass_v1_tok448_seed0.jsonl", "w") as f:
            f.write(json.dumps(row) + "\n")
    rows = v.rows_for(cell, "real", tmp_path)
    assert [len(r["agents"]) for r in rows] == [3]


def test_full_text_cell_checks_the_receivers_stream():
    cell = {"id": "full", "overrides": {"content_matched": True, "sender_tokens": 0}}
    good = dict(row(0, cache=(0, 0)), b1_relay={"1": {"cache_len": 31, "text_len": 31}, "2": {"cache_len": 50, "text_len": 50}})
    assert v.check_rows(cell, "real@text", [good]) == []
    short = dict(good, b1_relay={"1": {"cache_len": 90, "text_len": 90}})               # far longer than the sender's prompt
    assert v.check_rows(cell, "real@text", [short])
    drift = dict(good, b1_relay={"1": {"cache_len": 31, "text_len": 29}})              # the decode/encode round trip changed it
    assert v.check_rows(cell, "real@text", [drift])
    assert v.check_rows(cell, "real@text", [row(0, cache=(0, 0))])                      # no b1_relay record at all


def test_none_arm_receivers_hold_no_cache():
    cell = {"id": "n", "overrides": {"depth": 2}}
    dropped = [{"agent_idx": 1, "mode": "dropped"}, {"agent_idx": 2, "mode": "dropped"}]
    assert v.check_rows(cell, "none", [row(0, cache=(0, 0), audit=dropped)]) == []
    assert v.check_rows(cell, "none", [row(0, cache=(30, 40), audit=dropped)])      # a cache was relayed
    assert v.check_rows(cell, "none", [row(0, cache=(0, 0))])                        # no dropped entries
    assert v.check_rows(cell, "real", [row(0, cache=(30, 40))]) == []                # the check is for the none arm only
