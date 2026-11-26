"""CPU tests for harness/arm_parity.py and harness/arm_parity_rlm.py (fake tokenizers, tiny random model)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import (  # noqa: E402
    STOP_IDS,
    TemplateTokenizer,
    build_probe_context,
    fake_question,
)
from harness.arm_parity import (  # noqa: E402
    ARM_CONFIGS,
    GENERATED,
    PROMPT_CLAIMS,
    ZERO_POSITION,
    PenaltyScopeRecorder,
    comparison_across_arms,
    derive_padded_streams,
    describe_input,
    false_claims_for_hop,
    padded_stream,
    penalty_scope_for_hop,
    positions_of,
    probe_arm,
    probe_chain_arms,
    provides_readable_cache,
    resized_hop_counts,
    unterminated_generated_runs,
    special_token_ids,
    stream_for_arm,
    structure_stream,
    turn_boundary_problems,
    wrong_stand_in,
)
from harness.arm_parity_rlm import (  # noqa: E402
    RLM_KV_DECISION_CUE,
    call_composition,
    code_blocks,
    delegating_sessions,
    find_precision_setters,
    marker_and_cue_tokens,
    precision_flags,
    read_attribute,
    sandbox_text_path_use,
    source_contains_literal,
    string_literals_in,
    token_ids_of,
    turn_marker_text,
)


# ── structure, padding, positions ───────────────────────────────────────────

def test_structure_stream_marks_generated_tokens():
    hops = [{"prompt_ids": [5, 6], "n_gen_in_cache": 2}, {"prompt_ids": [7], "n_gen_in_cache": 1}]
    assert structure_stream(hops, 1) == [5, 6, GENERATED, GENERATED]
    assert structure_stream(hops, 2) == [5, 6, GENERATED, GENERATED, 7, GENERATED]
    assert structure_stream(hops, 0) == []


def test_padded_stream_cuts_pads_or_keeps():
    assert padded_stream([1, 2, 3, 4], 2) == [1, 2]
    assert padded_stream([1, 2], 4) == [1, 2, ZERO_POSITION, ZERO_POSITION]
    assert padded_stream([1, 2], 2) == [1, 2]


def test_positions_of():
    assert positions_of([1, 5, 1, 7], 1) == [0, 2]


def test_stream_for_arm():
    assert stream_for_arm("A_nopass", [1, 2]) == [1, 2]
    assert stream_for_arm("A_nopass_audit_dropped", [1, 2]) == []
    assert stream_for_arm("A_nopass_audit_zeroed", [1, 2]) is None


def test_special_token_ids_only_lists_tokens_the_tokenizer_has():
    assert special_token_ids(TemplateTokenizer("mistral")) == {"<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4}
    assert set(special_token_ids(TemplateTokenizer("qwen"))) == {"<|im_start|>", "<|im_end|>", "<|endoftext|>"}


def test_describe_input_counts_positions_and_zero_cache_offset():
    special = {"<s>": 1, "</s>": 2}
    stream = [1, 9, GENERATED, 1, ZERO_POSITION]
    described = describe_input(special, stream, relayed_len=5, prompt_ids=[1, 8])
    assert described["counts"] == {"<s>": 3}
    assert described["positions"]["<s>"] == [0, 3, 5]
    assert described["zero_positions_in_cache"] == 1
    assert described["receiver_prompt_starts_at_position"] == 5
    synthetic = describe_input(special, None, relayed_len=40, prompt_ids=[1, 8])
    assert synthetic["positions"]["<s>"] == [40]       # absolute: after the 40 synthetic cache positions
    assert synthetic["stream_tokens"] is None
    assert describe_input(special, [], 0, [1, 8])["positions"]["<s>"] == [0]


def test_turn_boundary_problems_qwen_and_mistral_styles():
    qwen = {"<|im_start|>": 300, "<|im_end|>": 301}
    full = [300, 5, 301, 300, 6, 300, 7, 300]          # 4 starts, 1 end: two turns were never closed
    problems = turn_boundary_problems(qwen, full)
    assert (problems["turn_starts"], problems["turn_ends"]) == (4, 1)
    assert problems["unclosed_turns_before_receiver"] == 2
    mistral = {"<s>": 1, "</s>": 2}
    problems = turn_boundary_problems(mistral, [1, 5, 1, 6])
    assert (problems["bos_total"], problems["bos_not_at_start"], problems["eos_total"]) == (2, 1, 0)
    assert turn_boundary_problems(mistral, [1, 5, 2, 6])["bos_not_at_start"] == 0


# ── repetition-penalty scope ────────────────────────────────────────────────

def test_penalty_scope_for_hop():
    prompt = [5, 6, 7]
    covered = penalty_scope_for_hop({"first_call_ids": [1, 2, 5, 6, 7], "processor_calls": 3}, prompt)
    assert covered == {"processor_ran": True, "covers_receiver_prompt": True,
                       "unique_ids_seen_at_first_call": 5, "ids_seen_at_first_call": 5}
    not_covered = penalty_scope_for_hop({"first_call_ids": [9], "processor_calls": 3}, prompt)
    assert not_covered["covers_receiver_prompt"] is False and not_covered["ids_seen_at_first_call"] == 1
    assert penalty_scope_for_hop(None, prompt)["processor_ran"] is False
    assert penalty_scope_for_hop({"first_call_ids": None, "processor_calls": 0}, prompt)["processor_ran"] is False


def test_penalty_scope_recorder_restores_what_it_patches():
    from transformers.generation import logits_process

    model, _tok, _special = build_probe_context("qwen")
    original_call = logits_process.RepetitionPenaltyLogitsProcessor.__call__
    original_generate = model.generate
    recorder = PenaltyScopeRecorder(model)
    recorder.install()
    assert logits_process.RepetitionPenaltyLogitsProcessor.__call__ is not original_call
    recorder.uninstall()
    assert logits_process.RepetitionPenaltyLogitsProcessor.__call__ is original_call
    assert model.generate == original_generate


# ── the probe on a tiny random model ────────────────────────────────────────

@pytest.fixture(scope="module")
def mistral_probes():
    model, tokenizer, special = build_probe_context("mistral")
    questions = [fake_question(0), fake_question(1)]
    donors = [fake_question(2), fake_question(3), fake_question(4)]
    return special, probe_chain_arms(model, tokenizer, special, questions, donors)


def test_probe_arm_describes_the_real_arm(mistral_probes):
    special, probes = mistral_probes
    hop1, hop2 = probes["real"][0]["hops"]
    assert hop1["hop"] == 1 and hop2["hop"] == 2
    assert hop1["stream_tokens"] == hop1["relayed_len"] and hop1["relayed_len"] > 0
    assert hop2["relayed_len"] > hop1["relayed_len"]
    assert hop1["counts"]["<s>"] == 2 and hop2["counts"]["<s>"] == 3
    assert hop1["positions"]["<s>"] == [0, hop1["relayed_len"]]
    assert hop1["stop_tokens_in_input"] == 0


def test_probe_none_arm_has_an_empty_cache(mistral_probes):
    _special, probes = mistral_probes
    for hop in probes["none"][0]["hops"]:
        assert hop["relayed_len"] == 0 and hop["stream_tokens"] == 0
        assert hop["counts"]["<s>"] == 1 and hop["positions"]["<s>"] == [0]


def test_probe_synthetic_arms_stand_for_no_tokens(mistral_probes):
    _special, probes = mistral_probes
    for arm in ("zeroed", "random"):
        for hop in probes[arm][0]["hops"]:
            assert hop["stands_for_tokens"] is False and hop["stream_tokens"] is None
            assert hop["relayed_len"] > 0
            assert hop["positions"]["<s>"] == [hop["relayed_len"]]


def test_probe_padded_arm_uses_a_donor_and_logs_its_handling(mistral_probes):
    _special, probes = mistral_probes
    for hop in probes["padded"][0]["hops"]:
        assert hop["stands_for_tokens"] is True
        assert hop["audit_log"]["handling"] in ("truncated", "zero_padded", "exact")
        assert "donor_question" not in hop["audit_log"]
        assert hop["stream_tokens"] == hop["relayed_len"]


def test_probe_wrong_stand_in_is_a_donors_stream(mistral_probes):
    _special, probes = mistral_probes
    for hop in probes["wrong"][0]["hops"]:
        assert hop["stands_for_tokens"] is True and hop["relayed_len"] == hop["stream_tokens"]


def test_probe_records_the_penalty_scope_of_both_decode_paths(mistral_probes):
    _special, probes = mistral_probes
    for hop in probes["none"][0]["hops"]:
        assert hop["penalty_scope"]["covers_receiver_prompt"] is True
        assert hop["penalty_scope"]["ids_seen_at_first_call"] == hop["receiver_prompt_len"]
        assert hop["pipeline_first_token_calls_with_no_ids_to_penalize"] == 0
    for hop in probes["real"][0]["hops"]:
        assert hop["penalty_scope"]["covers_receiver_prompt"] is False
        assert hop["penalty_scope"]["ids_seen_at_first_call"] == 1
        assert hop["pipeline_first_token_calls_with_no_ids_to_penalize"] >= 1


def test_comparison_across_arms(mistral_probes):
    _special, probes = mistral_probes
    first = {arm: runs[0] for arm, runs in probes.items()}
    same = comparison_across_arms(first, lambda p: p["hops"][0]["receiver_prompt_ids"])
    assert same["all_equal"] is True
    different = comparison_across_arms(first, lambda p: p["hops"][0]["relayed_len"])
    assert different["all_equal"] is False and set(different["values"]) == set(first)


def test_derive_padded_streams_skips_unknown_donors():
    entry = {"hop": 1, "audit_log": {"donor_question": "never run"}, "relayed_len": 10}
    probe = {"hops": [entry]}
    derive_padded_streams(probe, [], {"<s>": 1})
    assert "stands_for_tokens" not in entry and entry["audit_log"]["donor_question"] == "never run"


def test_wrong_stand_in_has_the_donors_stream_and_the_questions_prompts():
    model, tokenizer, special = build_probe_context("qwen")
    donor = probe_arm(model, tokenizer, special, fake_question(5), ARM_CONFIGS["real"])
    receiver = probe_arm(model, tokenizer, special, fake_question(6), ARM_CONFIGS["real"])
    stand_in = wrong_stand_in(donor, receiver, special)
    assert [h["hop"] for h in stand_in["hops"]] == [1, 2]
    for entry, own in zip(stand_in["hops"], receiver["hops"]):
        assert entry["receiver_prompt_ids"] == own["receiver_prompt_ids"]
    expected = structure_stream(donor["hop_records"], 1)
    assert stand_in["hops"][0]["relayed_len"] == len(expected)
    assert "stand-in" in stand_in["config"]


# ── prompt claims ───────────────────────────────────────────────────────────

def test_provides_readable_cache_and_false_claims():
    prompts = ["reasoner", "You have access to a prior agent's draft answer and reasoning in your context. "
                           "Check the context passages given.", "You have the full reasoning and verification "
                           "in your context. A short phrase copied from the context."]
    real = {"hop": 1, "relayed_len": 100, "stands_for_tokens": True}
    none = {"hop": 1, "relayed_len": 0, "stands_for_tokens": True}
    zeroed = {"hop": 2, "relayed_len": 100, "stands_for_tokens": False}
    assert provides_readable_cache(real) and not provides_readable_cache(none) and not provides_readable_cache(zeroed)
    assert false_claims_for_hop(real, prompts) == []
    assert len(false_claims_for_hop(none, prompts)) == 2
    assert len(false_claims_for_hop(zeroed, prompts)) == 2
    assert {c["agent"] for c in PROMPT_CLAIMS} == {"Verifier", "Finalizer"}


# ── RLM helpers ─────────────────────────────────────────────────────────────

def test_string_literals_and_the_cue_matches_the_real_source():
    from lakv.rlm_repl_kv import RLMKVSession

    def sample():
        return "alpha " "beta"

    assert "alpha beta" in string_literals_in(sample)
    assert source_contains_literal(sample, "alpha beta") and not source_contains_literal(sample, "alpha")
    assert source_contains_literal(RLMKVSession.run, RLM_KV_DECISION_CUE)


def test_turn_marker_and_token_counts():
    qwen = TemplateTokenizer("qwen")
    assert turn_marker_text(qwen) == "<|im_end|>\n<|im_start|>assistant\n"
    mistral = TemplateTokenizer("mistral")
    assert turn_marker_text(mistral) == "[/INST]"
    info = marker_and_cue_tokens(mistral)
    assert info["marker_tokens"] == 1 and info["cue_tokens"] == len(token_ids_of(mistral, RLM_KV_DECISION_CUE))


def test_delegating_sessions():
    records = [{"idx": 0, "llm_query_calls": 0, "child_texts": []}, {"idx": 1, "llm_query_calls": 2, "child_texts": ["a"]},
               {"idx": 2, "llm_query_calls": 1, "child_texts": ["b"]}, {"idx": 3, "llm_query_calls": 1, "child_texts": ["c"]}]
    assert [r["idx"] for r in delegating_sessions(records, 2)] == [1, 2]


def test_call_composition_per_arm():
    tokenizer = TemplateTokenizer("qwen")
    marker_cue = marker_and_cue_tokens(tokenizer)
    child = "Paris is the capital"
    text = call_composition("text", tokenizer, child, None, marker_cue)
    assert text["text_tokens_appended"] > len(child) and text["turn_marker_tokens"] == 0 and text["cue_tokens"] == 0
    real = call_composition("real", tokenizer, child, None, marker_cue)
    assert real["spliced_positions"] == len(child) and real["cue_tokens"] == marker_cue["cue_tokens"]
    none = call_composition("none", tokenizer, child, None, marker_cue)
    assert none["spliced_positions"] == 0 and none["cue_tokens"] == marker_cue["cue_tokens"]
    for arm in ("zeroed", "random", "padded"):
        assert call_composition(arm, tokenizer, child, None, marker_cue)["spliced_positions"] == len(child)
    wrong = call_composition("wrong", tokenizer, child, {"donor_cache_len": 17}, marker_cue)
    assert wrong["spliced_positions"] == 17


def test_code_blocks_and_sandbox_text_path_use():
    session_a = {"turn_texts": ["```python\nr = llm_query('x')\nprint(r)\n```"]}
    session_b = {"turn_texts": ["```python\nr = llm_query('x')\n```", "```python\nfinal_answer(r)\n```"]}
    session_c = {"turn_texts": ["```python\nfinal_answer(llm_query('x'))\n```"]}
    session_d = {"turn_texts": ["no code here"]}
    skipped = {"skipped": True}
    assert code_blocks(session_b) == ["r = llm_query('x')\n", "final_answer(r)\n"]
    use = sandbox_text_path_use([session_a, session_b, session_c, session_d, skipped])
    assert use == {"sessions": 4, "assign_return_to_variable": 2, "variable_mentioned_in_later_turn": 1,
                   "final_answer_of_llm_query_call": 1}


# ── precision flags ─────────────────────────────────────────────────────────

def test_read_attribute_and_precision_flags_with_a_fake_torch():
    fake = SimpleNamespace(
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(allow_tf32=True)),
        get_float32_matmul_precision=lambda: "highest")
    assert read_attribute(fake, "torch.backends.cudnn.allow_tf32") is True
    assert "not present" in read_attribute(fake, "torch.backends.fp32_precision")
    flags = precision_flags(fake)
    assert flags["torch.backends.cuda.matmul.allow_tf32"] is False
    assert flags["torch.get_float32_matmul_precision()"] == "highest"
    real = precision_flags(torch)
    assert real["torch.backends.cuda.matmul.allow_tf32"] in (True, False)


def test_find_precision_setters(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\ntorch.backends.cuda.matmul.allow_tf32 = True\n")
    (tmp_path / "b.py").write_text("torch.set_float32_matmul_precision('high')\n# a comment about allow_tf32 only\n")
    (tmp_path / "c.txt").write_text("allow_tf32 = True\n")
    hits = find_precision_setters([tmp_path])
    assert [(Path(h["file"]).name, h["line"]) for h in hits] == [("a.py", 2), ("b.py", 1)]
    assert find_precision_setters([tmp_path / "missing"]) == []


def test_stop_ids_are_what_the_fakes_declare():
    assert STOP_IDS["mistral"] == [2] and 301 in STOP_IDS["qwen"]
    assert isinstance(torch.zeros(1), torch.Tensor)


# ── scripts/check_fp32_precision.py (CPU only here) ─────────────────────────

def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"parity_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fp32_check_helpers_on_cpu():
    check = _load_script("check_fp32_precision")
    a = torch.ones(4, 4, dtype=torch.float64)
    assert check.relative_error(a.float(), a) == 0.0
    assert check.relative_error(torch.zeros(4, 4), a) == pytest.approx(1.0)
    assert check.classify(1e-6) == "true fp32" and check.classify(1e-3) == "TF32-like precision"
    matmul = check.check_matmul("cpu")
    assert matmul["verdict"] == "true fp32" and matmul["relative_error"] < check.TF32_ERROR_THRESHOLD
    assert check.check_attention("cpu")["verdict"] == "true fp32"


def test_fp32_check_run_check_reports_flags_and_both_checks():
    check = _load_script("check_fp32_precision")
    report = check.run_check("cpu")
    assert report["device"] == "cpu" and "torch.backends.cuda.matmul.allow_tf32" in report["flags"]
    assert set(report) >= {"matmul_fp32", "sdpa_fp32", "threshold", "torch"}


def test_unterminated_generated_runs():
    stops = [2]
    assert unterminated_generated_runs([1, 5, GENERATED, GENERATED, 1, 6], stops) == 1
    assert unterminated_generated_runs([1, GENERATED, 2, 1, GENERATED, GENERATED, 1], stops) == 1
    assert unterminated_generated_runs([1, GENERATED, 1, GENERATED, 1], stops) == 2
    assert unterminated_generated_runs([1, 5, 6], stops) == 0
    assert unterminated_generated_runs([GENERATED], stops) == 1


def test_describe_input_counts_turns_without_a_stop_token():
    special = {"<s>": 1, "</s>": 2}
    stream = [1, 9, GENERATED, GENERATED, 1, 9, GENERATED]
    described = describe_input(special, stream, relayed_len=7, prompt_ids=[1, 8])
    assert described["sender_turns_without_stop_token"] == 2
    assert describe_input(special, None, 7, [1, 8])["sender_turns_without_stop_token"] == 0
    assert describe_input(special, [], 0, [1, 8])["sender_turns_without_stop_token"] == 0


def test_resized_hop_counts():
    samples = [{"audit_logs": [{"shape_resized": True}, {"shape_resized": False}]},
               {"audit_logs": [{"shape_resized": True}]}, {"audit_logs": None}]
    assert resized_hop_counts(samples) == {"hops": 3, "resized": 2}


def test_probe_counts_unterminated_sender_turns(mistral_probes):
    _special, probes = mistral_probes
    real_hop1, real_hop2 = probes["real"][0]["hops"]
    assert real_hop1["sender_turns_without_stop_token"] == 1
    assert real_hop2["sender_turns_without_stop_token"] == 2
    assert all(h["sender_turns_without_stop_token"] == 0 for h in probes["none"][0]["hops"])
