"""A1 v2 variant: harness/a1_v2.py (model-free) and scripts/a1_cache_equals_text_v2.py on a tiny random model (CPU).

The script is imported, never run on real weights here. The tiny-model tests run the whole per-question flow
(cache arm with --fix_d3, text arm on the D3 stream, comparison) in fp32, where cache and text must agree closely.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from lakv.protocol import switches_from_args  # noqa: E402
from harness.a1_v2 import (  # noqa: E402
    answer_agreement_report,
    gate_verdict_v2,
    noise_floor_counts,
    relayed_stream,
)
from harness.arm_parity import ARM_CONFIGS, build_probe_pipeline, force_stop_at_step, make_tiny_model  # noqa: E402


def load_v2_script():
    spec = importlib.util.spec_from_file_location("a1_v2_script", ROOT / "scripts" / "a1_cache_equals_text_v2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = load_v2_script()
EOS_IDS = [9, 8]
STOP = 9


def good_row(**overrides):
    row = {"same_parsed_answer": True, "same_raw_answer": True, "top1_agree_min": 1.0, "n_continuity_problems": 0,
           "n_length_problems": 0,
           "hop_comparisons": [{"logits": {"mean_kl": 0.001}}]}
    row.update(overrides)
    return row


def verdict(rows, fp32=True, noise=None):
    return gate_verdict_v2(rows, 0.99, 0.05, fp32, noise)


# ── harness/a1_v2.py ────────────────────────────────────────────────────────

def test_relayed_stream_is_prompt_generated_and_stop_for_every_earlier_turn():
    hops = [{"prompt_ids": [1, 2], "gen_ids": [5, 6, 9]}, {"prompt_ids": [3], "gen_ids": [7, 9]}, {"prompt_ids": [4]}]
    assert relayed_stream(hops, 0, EOS_IDS, STOP) == []
    assert relayed_stream(hops, 1, EOS_IDS, STOP) == [1, 2, 5, 6, 9]
    assert relayed_stream(hops, 2, EOS_IDS, STOP) == [1, 2, 5, 6, 9, 3, 7, 9]


def test_relayed_stream_adds_a_stop_token_after_a_capped_turn():
    hops = [{"prompt_ids": [1], "gen_ids": [5, 6]}, {"prompt_ids": [2]}]
    assert relayed_stream(hops, 1, EOS_IDS, STOP) == [1, 5, 6, STOP]


def test_clean_rows_pass():
    assert verdict([good_row(), good_row()])["passed"] is True


def test_each_gated_criterion_fails_the_gate_on_its_own():
    assert verdict([good_row(n_continuity_problems=1)])["passed"] is False
    assert verdict([good_row(n_length_problems=1)])["passed"] is False
    assert verdict([good_row(top1_agree_min=0.5)])["passed"] is False
    assert verdict([good_row(hop_comparisons=[{"logits": {"mean_kl": 0.2}}])])["passed"] is False


def test_answer_disagreement_does_not_fail_the_gate_but_is_reported():
    result = verdict([good_row(same_parsed_answer=False), good_row()], fp32=False)
    assert result["passed"] is True
    assert result["answer_agreement_gated"] is False
    assert result["answer_agreement"]["n_same_parsed_answer"] == 1
    assert result["warnings"] == []


def test_answer_disagreement_on_an_fp32_model_adds_a_warning_but_still_passes():
    result = verdict([good_row(same_parsed_answer=False), good_row()], fp32=True)
    assert result["passed"] is True
    assert len(result["warnings"]) == 1


def test_no_rows_is_not_a_pass():
    assert verdict([])["passed"] is False


def test_answer_agreement_report_counts_raw_and_parsed():
    rows = [good_row(same_raw_answer=False), good_row(), good_row(same_parsed_answer=False, same_raw_answer=False)]
    report = answer_agreement_report(rows)
    assert (report["n_same_parsed_answer"], report["n_same_raw_answer"], report["n_questions"]) == (2, 1, 3)


def test_noise_floor_is_passed_through_next_to_the_agreement():
    summary = {"parsed_answer_agreement": {"n": 50, "same": 46}, "raw_answer_agreement": {"n": 50, "same": 40}}
    assert noise_floor_counts(summary) == {"parsed": {"n": 50, "same": 46}, "raw": {"n": 50, "same": 40}}
    assert noise_floor_counts(None) is None
    assert verdict([good_row()], noise=summary)["noise_floor_text_vs_text"]["parsed"]["same"] == 46


# ── the frozen thresholds are the v1 script's own ───────────────────────────

def test_thresholds_are_the_frozen_values_of_the_original_script():
    import a1_cache_equals_text as a1

    assert v2.DECISIVE_MARGIN_LOGITS == a1.DECISIVE_MARGIN_LOGITS == 1.0
    assert v2.MIN_TOP1_AGREEMENT_DECISIVE == a1.MIN_TOP1_AGREEMENT_DECISIVE == 0.99
    assert v2.MAX_MEAN_KL_NATS == a1.MAX_MEAN_KL_NATS == 0.05


# ── the script's per-question flow on a tiny model ──────────────────────────

def build_flow(style, stop_step=6):
    import a1_cache_equals_text as a1

    model = make_tiny_model(VOCAB, STOP_IDS[style])
    if stop_step is not None:
        force_stop_at_step(model, STOP_IDS[style][0], stop_step)
    pipe = build_probe_pipeline(model, TemplateTokenizer(style), ARM_CONFIGS["real"], fix_d3=True)
    recorder = a1.HopRecorder(pipe)
    recorder.install()
    spy = a1.ForwardSpy(model)
    spy.install()
    return pipe, recorder, spy


@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_cache_arm_equals_text_arm_on_the_d3_stream(style):
    pipe, recorder, spy = build_flow(style)
    row = v2.run_one_question_v2(pipe, recorder, spy, {"question": fake_question(0), "answer": "Paris"},
                                 "hotpotqa", None, "cpu")
    assert row["n_length_problems"] == 0
    assert row["n_continuity_problems"] == 0
    assert row["top1_agree_min"] == 1.0
    assert all(c["logits"]["mean_kl"] < 1e-4 for c in row["hop_comparisons"])
    assert all(c["kv"]["max_abs_diff"] < 1e-4 for c in row["hop_comparisons"])
    assert row["same_raw_answer"] is True
    assert row["n_capped_hops"] == 0
    assert len(row["d3"]) == 2


def test_a_capped_run_still_matches_and_counts_its_capped_hops():
    pipe, recorder, spy = build_flow("qwen", stop_step=None)
    pipe.config.intermediate_max_new_tokens = 3
    pipe.config.final_max_new_tokens = 3
    row = v2.run_one_question_v2(pipe, recorder, spy, {"question": fake_question(0), "answer": "Paris"},
                                 "hotpotqa", None, "cpu")
    assert row["n_capped_hops"] == 2
    assert row["n_length_problems"] == 0
    assert row["n_continuity_problems"] == 0
    assert all(c["logits"]["mean_kl"] < 1e-4 for c in row["hop_comparisons"])


def test_text_chain_gives_later_mistral_prompts_no_bos():
    pipe, _recorder, _spy = build_flow("mistral")
    hops = v2.run_text_chain_v2(pipe, fake_question(0), None)
    bos = pipe.tokenizer.bos_token_id
    assert [hop["prompt_ids"][0] == bos for hop in hops] == [True, False, False]


def test_summary_is_made_from_the_rows_and_reports_capped_hops():
    pipe, recorder, spy = build_flow("qwen")
    row = v2.run_one_question_v2(pipe, recorder, spy, {"question": fake_question(0), "answer": "Paris"},
                                 "hotpotqa", None, "cpu")
    row.pop("_cache_hops")
    summary = v2.summarize_v2([row], model_is_fp32=True)
    assert summary["verdict"]["passed"] is True
    assert summary["n_capped_hops"] == 0
    assert summary["n_relayed_hops"] == 2
    assert summary["pass_rule"]["answer_agreement"].startswith("reported, not gated")


def test_the_script_refuses_to_run_without_the_d3_switch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["a1_cache_equals_text_v2.py", "--no-fix_d3", "--dry_run"])
    with pytest.raises(SystemExit):
        v2.main()


def test_the_default_switches_are_d3_alone_and_v2_adds_the_rest():
    assert switches_from_args(v2.parse_args([])).enabled() == ["fix_d3"]
    assert switches_from_args(v2.parse_args(["--protocol", "v2"])).enabled() == [
        "fix_d3", "fix_d1_hop0", "fix_d1_receivers", "fix_d4", "fix_d2", "fix_d11", "report_d9"]
    assert switches_from_args(v2.parse_args(["--fix_d4"])).enabled() == ["fix_d3", "fix_d4"]


def test_a_penalty_scope_warning_only_when_d1_is_on_with_a_real_penalty():
    from lakv.protocol import ProtocolSwitches

    d1 = ProtocolSwitches(fix_d3=True, fix_d1_receivers=True)
    assert v2.penalty_scope_warning(1.05, d1) is not None
    assert v2.penalty_scope_warning(1.0, d1) is None
    assert v2.penalty_scope_warning(1.05, ProtocolSwitches(fix_d3=True)) is None
