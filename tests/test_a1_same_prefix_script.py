"""CPU tests for scripts/a1_same_prefix_logits.py (tiny random model, fake tokenizer; no downloads)."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from harness.same_prefix import argmax_ids  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from test_a1_script_flows import (  # noqa: E402,F401  (patched_loading is a fixture)
    EOS_IDS,
    SAMPLE,
    FakeTokenizer,
    load_script,
    patched_loading,
    tiny_model,
)


def build(stop_step=6, budget=24):
    script = load_script("a1_same_prefix_logits")
    a1 = load_script("a1_cache_equals_text")
    margins = load_script("a1_divergence_margins")
    model = tiny_model(torch.float32, stop_step)
    tokenizer = FakeTokenizer()
    pipe, _kind = Evaluator(model, tokenizer, device="cpu")._build_pipeline(
        "A_nopass", None, dataset="hotpotqa", greedy=True)
    pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, do_sample=False, repetition_penalty=1.0)
    pipe.config.intermediate_max_new_tokens = budget
    pipe.config.final_max_new_tokens = budget
    recorder, spy, labeler = script.install_instruments(pipe, model, a1, margins, 5)
    return SimpleNamespace(script=script, a1=a1, model=model, pipe=pipe, recorder=recorder, spy=spy,
                           labeler=labeler)


def test_parse_args_defaults():
    script = load_script("a1_same_prefix_logits")
    args = script.parse_args([])
    assert args.indices == [13, 19, 22, 23, 30, 44]
    assert args.model == "Qwen/Qwen2.5-7B-Instruct" and args.dtype == "bfloat16"
    assert args.repetition_penalty == 1.0 and args.top_k == 5 and args.dry_run is False
    assert script.parse_args(["--indices", "43", "--dry_run"]).indices == [43]


def test_step_or_none():
    script = load_script("a1_same_prefix_logits")
    assert script.step_or_none([{"a": 1}, {"a": 2}], 1) == {"a": 2}
    assert script.step_or_none([{"a": 1}], 1) is None
    assert script.step_or_none([{"a": 1}], -1) is None


def test_install_instruments_and_self_check_ok_on_tiny_model():
    flow = build()
    flow.recorder.reset()
    flow.labeler.reset()
    result = flow.pipe.run(SAMPLE["question"])
    text_hops = flow.script.run_text_arm(flow.pipe, flow.spy, SAMPLE["question"])
    check = flow.script.instrument_self_check(flow.pipe, flow.recorder, flow.spy, text_hops, result,
                                              sorted(flow.pipe._eos_ids))
    assert check["ok"] is True
    assert check["cache_hops_before_last_match_generated"] and check["text_hops_match_generated"]
    for hop in range(3):
        assert len(flow.spy.steps[f"cache_hop{hop}"]) == 7
        assert flow.spy.steps[f"cache_hop{hop}"][-1]["argmax_id"] == EOS_IDS[0]


def test_instrument_self_check_detects_a_wrong_recording():
    flow = build()
    flow.recorder.reset()
    flow.labeler.reset()
    result = flow.pipe.run(SAMPLE["question"])
    text_hops = flow.script.run_text_arm(flow.pipe, flow.spy, SAMPLE["question"])
    flow.spy.steps["cache_hop1"][2]["argmax_id"] = 12345
    check = flow.script.instrument_self_check(flow.pipe, flow.recorder, flow.spy, text_hops, result,
                                              sorted(flow.pipe._eos_ids))
    assert check["ok"] is False
    assert check["cache_hops_before_last_match_generated"] is False


def test_analyse_question_without_divergence():
    flow = build()
    row = flow.script.analyse_question(flow.a1, flow.pipe, flow.recorder, flow.labeler, flow.spy, 4, SAMPLE, 5, "cpu")
    assert row["idx"] == 4 and row["hop"] is None and row["index"] is None
    assert row["instrument_self_check"]["ok"] is True
    assert "no divergence" in row["note"]
    assert [entry["hop"] for entry in row["stream_checks"]] == [1, 2]
    assert all(entry["identical"] and entry["cache_len_matches_stream"] for entry in row["stream_checks"])


def test_analyse_question_with_a_diverging_text_arm(monkeypatch):
    flow = build()

    def fake_run_text_arm(pipe, spy, question):
        hops = []
        for hop in range(3):
            steps = copy.deepcopy(flow.spy.steps[f"cache_hop{hop}"])
            if hop == 1:
                steps[3] = {"argmax_id": 99, "top_ids": [99, 100, 101, 102, 103],
                            "top_values": [5.0, 1.0, 0.5, 0.2, 0.1], "exact_tie": False}
            spy.steps[f"text_hop{hop}"] = steps
            hops.append({"prompt_ids": list(flow.recorder.hops[hop]["prompt_ids"]),
                         "gen_ids": argmax_ids(steps),
                         "n_gen_in_cache": flow.recorder.hops[hop]["n_gen_in_cache"]})
        return hops

    monkeypatch.setattr(flow.script, "run_text_arm", fake_run_text_arm)
    row = flow.script.analyse_question(flow.a1, flow.pipe, flow.recorder, flow.labeler, flow.spy, 7, SAMPLE, 5, "cpu")
    assert (row["hop"], row["index"]) == (1, 3)
    assert row["inputs_identical"] == {"stream": True, "receiver_prompt": True, "generated_prefix": True}
    assert row["prefix_lengths"]["generated"] == 3
    reports = row["reports"]
    assert reports["a_text_incremental"]["argmax_id"] == 99
    assert reports["a_text_incremental"]["gap"] == pytest.approx(4.0)
    for name in ("b_text_full_forward", "c_cache_full_forward", "d_cache_incremental"):
        assert reports[name] is not None and len(reports[name]["top"]) in (3, 5)
    assert row["rule8"]["verdict"] == "decode_vs_prefill"
    # (b) and (c) are real forward passes of the same tiny model over the same tokens
    assert reports["b_text_full_forward"]["argmax_id"] == reports["c_cache_full_forward"]["argmax_id"]


def test_print_question_and_summarize(capsys):
    script = load_script("a1_same_prefix_logits")
    ok = {"ok": True, "cache_hops_before_last_match_generated": True, "text_hops_match_generated": True,
          "cache_final_hop_decodes_to_returned_answer": True}
    stream = {"hop": 1, "identical": True, "len_cache_stream": 10, "len_text_stream": 10,
              "cache_len_matches_stream": True, "upstream_identical": True}
    no_div = {"idx": 1, "hop": None, "index": None, "instrument_self_check": ok, "stream_checks": [stream],
              "note": "no divergence between the arms' argmax ids in this run"}
    report = {"top": [{"id": 1, "token": "a", "logit": 3.0}, {"id": 2, "token": "b", "logit": 2.0}],
              "argmax_id": 1, "gap": 1.0, "exact_tie": False}
    div = {"idx": 2, "hop": 1, "index": 5, "instrument_self_check": ok, "stream_checks": [stream],
           "inputs_identical": {"stream": True, "receiver_prompt": True, "generated_prefix": True},
           "prefix_lengths": {"stream": 10, "prompt": 3, "generated": 5},
           "reports": {"a_text_incremental": report, "b_text_full_forward": report,
                       "c_cache_full_forward": None, "d_cache_incremental": report},
           "rule8": {"verdict": "not_comparable", "a_vs_b": {}, "c_vs_b": {}, "c_vs_a": {}}}
    script.print_question(no_div)
    script.print_question(div)
    out = capsys.readouterr().out
    assert "===== idx 1 =====" in out and "first divergence: none" in out
    assert "first divergence (argmax ids): hop 1, generated index 5" in out
    assert "(a) text arm, incremental decode as generated : gap 1.000 | 'a' 3.000, 'b' 2.000" in out
    assert "(c) cache arm, one full forward from the cache  : not available" in out
    assert "rule 8 verdict: not_comparable" in out

    bad_stream = dict(stream, identical=False)
    failed_check = dict(ok, ok=False)
    summary = script.summarize([no_div, div,
                                dict(div, idx=3, instrument_self_check=failed_check, stream_checks=[bad_stream],
                                     rule8={"verdict": "decode_vs_prefill"})])
    assert summary["n_questions"] == 3 and summary["n_no_divergence"] == 1
    assert summary["rule8_verdicts"] == {"not_comparable": 1, "decode_vs_prefill": 1}
    assert summary["n_instrument_self_check_failed"] == 1
    assert summary["n_rule7_violations"] == 1


def test_read_gate_rows(tmp_path):
    script = load_script("a1_same_prefix_logits")
    assert script.read_gate_rows(tmp_path) == {}
    (tmp_path / "rows.jsonl").write_text(json.dumps({"idx": 3, "x": 1}) + "\n\n" + json.dumps({"idx": 9}) + "\n")
    rows = script.read_gate_rows(tmp_path)
    assert sorted(rows) == [3, 9] and rows[3]["x"] == 1


def test_approximate_prefix_lengths():
    script = load_script("a1_same_prefix_logits")
    tokenizer = FakeTokenizer()
    pipe = SimpleNamespace(_agent_input_ids=lambda q, k: torch.tensor([[100 + k] * (3 + k)]))
    saved = {"text_arm": {"hop_outputs": ["abcd", "wxyz12", "done"]}}
    prefix = script.approximate_prefix(tokenizer, pipe, "q", saved, hop=1, index=4)
    assert prefix == {"stream": 3 + 4, "prompt": 4, "generated": 4, "total": 7 + 4 + 4, "tail": prefix["tail"]}
    assert prefix["tail"].endswith("wxyz")


def test_dry_run_prints_expected_divergence(patched_loading, tmp_path, capsys):
    script = load_script("a1_same_prefix_logits")
    saved = {"idx": 1, "cache_arm": {"hop_outputs": ["aa", "same text X", "ans"]},
             "text_arm": {"hop_outputs": ["aa", "same text Y", "ans"]}}
    (tmp_path / "rows.jsonl").write_text(json.dumps(saved) + "\n")
    args = script.parse_args(["--indices", "1", "2", "--gate_run_dir", str(tmp_path)])
    script.dry_run(args)
    out = capsys.readouterr().out
    assert "rule 8 threshold: 2.0 logits" in out
    assert "--- idx 1: prompt tokens per agent" in out
    assert "expected first divergence: hop 1, generated index 10" in out
    assert "approximate prefix at that step: stream" in out
    assert "--- idx 2: prompt tokens per agent" in out
    assert "no saved gate row; expected divergence unknown" in out
