"""CPU tests for scripts/rep_penalty_rerun.py and scripts/eot_token_test.py (no model weights)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── rep_penalty_rerun ───────────────────────────────────────────────────────

def test_defaults_and_config_names():
    rp = _load("rep_penalty_rerun")
    args = rp.parse_args([])
    assert args.model == "Qwen/Qwen2.5-7B-Instruct"
    assert args.dataset == "hotpotqa"
    assert args.n == 300
    assert args.repetition_penalty == 1.0
    assert rp.config_names(args.arms) == ["A_nopass", "A_nopass_audit_dropped",
                                          "A_nopass_audit_length_matched"]


def test_make_run_args_matches_cell():
    rp = _load("rep_penalty_rerun")
    run_args = rp.make_run_args(rp.parse_args(["--n", "50", "--arms", "real", "none"]))
    assert run_args.n_samples == 50
    assert run_args.configs == ["A_nopass", "A_nopass_audit_dropped"]
    assert run_args.mode == "experiment"
    assert run_args.greedy is False
    assert run_args.resume_dir is None


def _result(answer="The answer is: yes", hops=("r", "v")):
    return SimpleNamespace(answer=answer, hop_texts=list(hops))


def test_build_row_scores_answer():
    rp = _load("rep_penalty_rerun")
    row = rp.build_row("A_nopass", 0, "scored", ["p0", "p1", "p2"], _result(), "yes",
                       "hotpotqa", [], {"m": 1})
    assert row["correct"] == 1
    assert row["hop_outputs"] == ["r", "v", "The answer is: yes"]
    assert row["agent_prompts"] == ["p0", "p1", "p2"]


def test_build_row_skipped():
    rp = _load("rep_penalty_rerun")
    row = rp.build_row("A_nopass_audit_length_matched", 3, "scored", ["p"], None, "yes",
                       "hotpotqa", [], {}, skipped="no donor")
    assert row["skipped"] is True
    assert "correct" not in row


def test_prompt_logger_write(tmp_path):
    rp = _load("rep_penalty_rerun")
    samples = [{"question": "q0", "answer": "yes"}, {"question": "q1", "answer": "no"},
               {"question": "donor", "answer": "x"}]
    logger = rp.PromptLogger(tmp_path / "p.jsonl", samples, n_scored=2, dataset="hotpotqa", meta={})
    pipe = SimpleNamespace(_log_cfg_name="A_nopass", last_run_audit_logs=[{"mode": "dropped"}])
    logger.write(pipe, "q1", ["a", "b", "c"], _result("The answer is: no"))
    logger.write(pipe, "donor", ["a", "b", "c"], _result())
    lines = [json.loads(line) for line in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert lines[0]["idx"] == 1 and lines[0]["phase"] == "scored" and lines[0]["correct"] == 1
    assert lines[0]["audit_logs"] == [{"mode": "dropped"}]
    assert lines[1]["idx"] is None and lines[1]["phase"] == "donor_prepass"


class FakePipe:
    def __init__(self, prefix):
        self.config = SimpleNamespace(n_agents=2, generation_kwargs={"repetition_penalty": 1.05},
                                      intermediate_max_new_tokens=512, final_max_new_tokens=512)
        self.prefix = prefix
        self.tokenizer = SimpleNamespace(decode=lambda ids: "".join(chr(i) for i in ids))

    def _agent_input_ids(self, question, agent_idx):
        text = f"{self.prefix}{agent_idx}:{question}"
        return torch.tensor([[ord(c) for c in text]])


def test_print_dry_run(capsys):
    rp = _load("rep_penalty_rerun")
    pipes = {"real": FakePipe("x"), "none": FakePipe("x"), "wrong": FakePipe("y")}
    rp.print_dry_run([{"question": "q", "answer": "a"}], pipes, penalty=1.0)
    out = capsys.readouterr().out
    assert "--- agent 1 prompt (arm real) ---" in out
    assert "arm none (A_nopass_audit_dropped): prompts identical to arm real: True" in out
    assert "prompts identical to arm real: False" in out
    assert "'repetition_penalty': 1.0" in out


# ── eot_token_test ──────────────────────────────────────────────────────────

class FakeCache:
    def __init__(self, layers):
        self.layers = [list(pair) for pair in layers]


class FakeModel:
    def __call__(self, input_ids, past_key_values, position_ids, attention_mask, use_cache):
        for pair in past_key_values.layers:
            extra = torch.zeros(1, 1, 1, 2)
            pair[0] = torch.cat([pair[0], extra], dim=2)
            pair[1] = torch.cat([pair[1], extra], dim=2)
        return SimpleNamespace(past_key_values=past_key_values)


def _eot_pipe(gen_ids):
    return SimpleNamespace(_last_generated_ids=gen_ids, _eos_ids={99}, model=FakeModel(), device="cpu",
                           _to_tuple=lambda c: tuple(tuple(p) for p in c.layers),
                           _to_dynamic_cache=FakeCache)


def _kv(length):
    return tuple((torch.zeros(1, 1, length, 2), torch.zeros(1, 1, length, 2)) for _ in range(2))


def test_eot_keeper_appends_when_turn_ended_on_eot():
    eot = _load("eot_token_test")
    keeper = eot.EotKeeper.__new__(eot.EotKeeper)
    keeper.pipe = _eot_pipe([5, 6, 99])
    prompt = torch.zeros(1, 10, dtype=torch.long)
    kv, entry = keeper.maybe_append(_kv(20 + 10 + 2), prompt, _kv(20))
    assert entry["eot_appended"] is True
    assert entry["cache_len_after"] == 33
    assert kv[0][0].shape[2] == 33


def test_eot_keeper_skips_when_cap_hit():
    eot = _load("eot_token_test")
    keeper = eot.EotKeeper.__new__(eot.EotKeeper)
    keeper.pipe = _eot_pipe([5, 6, 7])
    kv, entry = keeper.maybe_append(_kv(12), torch.zeros(1, 10, dtype=torch.long), None)
    assert entry["eot_appended"] is False
    assert kv[0][0].shape[2] == 12


def test_eot_summary_counts():
    eot = _load("eot_token_test")
    rows = []
    for idx, (a, b) in enumerate([(1, 1), (1, 0), (0, 1), (0, 1)]):
        rows.append({"arm": "as_is", "idx": idx, "correct": a, "hop_cache": []})
        rows.append({"arm": "eot_kept", "idx": idx, "correct": b,
                     "hop_cache": [{"eot_appended": True}, {"eot_appended": False}]})
    summary = eot.summarize(rows)
    assert summary["n"] == 4
    assert (summary["b_as_is_only"], summary["c_eot_kept_only"]) == (1, 2)
    assert summary["eot_tokens_appended"] == 4
    assert summary["accuracy"] == {"as_is": 50.0, "eot_kept": 75.0}


def test_eot_score_row():
    eot = _load("eot_token_test")
    row = eot.score_row("eot_kept", 0, {"answer": "yes"}, ["p"], _result(), [{"eot_appended": True}],
                        "hotpotqa", {})
    assert row["correct"] == 1 and row["arm"] == "eot_kept"


def test_eot_defaults():
    eot = _load("eot_token_test")
    args = eot.parse_args([])
    assert (args.n, args.model, args.config) == (100, "Qwen/Qwen2.5-7B-Instruct", "A_nopass")
