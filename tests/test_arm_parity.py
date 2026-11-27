"""Arm parity (docs/ARM_PARITY_RULE.md): one test per difference found in logs/ARM_PARITY.md.

Each test asserts that the arms are EQUAL on one property. Equalities that hold are normal passing tests. Known
differences are marked xfail(strict=True) with the reason, so this file documents the confounds without breaking
the suite, and a fix that makes a test pass turns it into an XPASS failure that reminds you to drop the marker.

Chain tests run the real pipeline code on a tiny random-weight model with fake Qwen-style and Mistral-style
tokenizers. RLM tests use the real RLMKVSession on the same tiny model. Nothing here loads real weights.
"""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, TemplateTokenizer, build_probe_context, fake_question  # noqa: E402
from harness.arm_parity import (  # noqa: E402
    ARM_CONFIGS,
    build_probe_pipeline,
    false_claims_for_hop,
    probe_chain_arms,
)
from harness.arm_parity_rlm import call_composition, marker_and_cue_tokens  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

CACHE_ARMS = ["real", "wrong", "zeroed", "random", "padded"]
ALL_ARMS = ["real", "none", "wrong", "zeroed", "random", "padded"]


@pytest.fixture(scope="module", params=["qwen", "mistral"])
def chain(request):
    model, tokenizer, special = build_probe_context(request.param)
    questions = [fake_question(0), fake_question(1)]
    donors = [fake_question(2), fake_question(3), fake_question(4)]
    probes = probe_chain_arms(model, tokenizer, special, questions, donors)
    prompts = list(build_probe_pipeline(model, tokenizer, ARM_CONFIGS["real"], as_experiment=True).config.system_prompts)
    return SimpleNamespace(style=request.param, model=model, tokenizer=tokenizer, special=special,
                           probes=probes, system_prompts=prompts)


@pytest.fixture(scope="module")
def mistral_chain():
    model, tokenizer, special = build_probe_context("mistral")
    probes = probe_chain_arms(model, tokenizer, special, [fake_question(0)], [fake_question(2), fake_question(3)])
    return SimpleNamespace(probes=probes, special=special)


@pytest.fixture(scope="module", params=["qwen", "mistral"])
def chain_d3(request):
    """The same probe with --fix_d3 on (docs/PROTOCOL_V2.md decision D3)."""
    model, tokenizer, special = build_probe_context(request.param)
    probes = probe_chain_arms(model, tokenizer, special, [fake_question(0), fake_question(1)],
                              [fake_question(2), fake_question(3), fake_question(4)], fix_d3=True)
    return SimpleNamespace(style=request.param, probes=probes, special=special)


@pytest.fixture(scope="module")
def mistral_chain_d3():
    model, tokenizer, special = build_probe_context("mistral")
    probes = probe_chain_arms(model, tokenizer, special, [fake_question(0)],
                              [fake_question(2), fake_question(3)], fix_d3=True)
    return SimpleNamespace(probes=probes, special=special)


@pytest.fixture(scope="module", params=["qwen", "mistral"])
def chain_d1(request):
    """The same probe with both D1 switches on (docs/PROTOCOL_V2.md decision D1)."""
    model, tokenizer, special = build_probe_context(request.param)
    switches = ProtocolSwitches(fix_d1_hop0=True, fix_d1_receivers=True)
    probes = probe_chain_arms(model, tokenizer, special, [fake_question(0), fake_question(1)],
                              [fake_question(2), fake_question(3), fake_question(4)], switches=switches)
    return SimpleNamespace(style=request.param, probes=probes, special=special)


@pytest.fixture(scope="module", params=["qwen", "mistral"])
def chain_d4(request):
    """The same probe with --fix_d4 on; the system prompts are read from that pipeline's own config."""
    model, tokenizer, special = build_probe_context(request.param)
    switches = ProtocolSwitches(fix_d4=True)
    probes = probe_chain_arms(model, tokenizer, special, [fake_question(0), fake_question(1)],
                              [fake_question(2), fake_question(3), fake_question(4)], switches=switches)
    prompts = list(build_probe_pipeline(model, tokenizer, ARM_CONFIGS["real"], as_experiment=True,
                                        switches=switches).config.system_prompts)
    return SimpleNamespace(style=request.param, probes=probes, special=special, system_prompts=prompts)


@pytest.fixture(scope="module", params=["qwen", "mistral"])
def chain_d2(request):
    """The same probe with --fix_d2 on: adds the two none_filler arms, sized from the real arm's cache lengths."""
    model, tokenizer, special = build_probe_context(request.param)
    probes = probe_chain_arms(model, tokenizer, special, [fake_question(0), fake_question(1)],
                              [fake_question(2), fake_question(3), fake_question(4)],
                              switches=ProtocolSwitches(fix_d2=True))
    return SimpleNamespace(style=request.param, probes=probes, special=special)


def hops(chain, arm, question=0):
    return chain.probes[arm][question]["hops"]


# ── equalities that hold ────────────────────────────────────────────────────

def test_receiver_prompt_token_ids_are_identical_across_arms(chain):
    for question in range(2):
        for position in range(2):
            ids = {arm: tuple(hops(chain, arm, question)[position]["receiver_prompt_ids"]) for arm in ALL_ARMS}
            assert len(set(ids.values())) == 1


def test_stop_token_sets_are_identical_across_arms_and_decode_paths(chain):
    sets = {}
    for arm, config in ARM_CONFIGS.items():
        pipe = build_probe_pipeline(chain.model, chain.tokenizer, config, as_experiment=True)
        sets[arm] = frozenset(pipe._eos_ids)
    assert len(set(sets.values())) == 1
    assert set(sets["real"]) == set(chain.model.generation_config.eos_token_id) | {chain.tokenizer.eos_token_id}


def test_token_budgets_and_decoding_settings_are_identical_across_arms(chain):
    settings = {}
    for arm, config in ARM_CONFIGS.items():
        pipe = build_probe_pipeline(chain.model, chain.tokenizer, config, as_experiment=True)
        kwargs = pipe.config.generation_kwargs
        settings[arm] = (pipe.config.intermediate_max_new_tokens, pipe.config.final_max_new_tokens,
                         kwargs.get("repetition_penalty"), kwargs.get("do_sample"))
    assert len(set(settings.values())) == 1


def test_rlm_kv_arms_append_identical_marker_and_cue_tokens():
    tokenizer = TemplateTokenizer("qwen")
    marker_cue = marker_and_cue_tokens(tokenizer)
    appended = {arm: (c["turn_marker_tokens"], c["cue_tokens"]) for arm in
                ["real", "none", "wrong", "zeroed", "random", "padded"]
                for c in [call_composition(arm, tokenizer, "Paris", None, marker_cue)]}
    assert len(set(appended.values())) == 1


# ── D1: repetition penalty scope ────────────────────────────────────────────

# These two pass with D1 implemented (--fix_d1_hop0 and --fix_d1_receivers). Without the switches the none arm still
# differs; tests/test_d1_switch.py checks that.

def test_repetition_penalty_covers_the_same_tokens_in_every_arm(chain_d1):
    for position in range(2):
        covers = {arm: hops(chain_d1, arm)[position]["penalty_scope"]["covers_receiver_prompt"] for arm in ALL_ARMS}
        assert len(set(covers.values())) == 1, covers


def test_first_generated_token_is_picked_under_the_same_processors_in_every_arm(chain_d1):
    picks = {arm: hops(chain_d1, arm)[0]["pipeline_first_token_calls_with_no_ids_to_penalize"] for arm in ALL_ARMS}
    assert len(set(picks.values())) == 1, picks


# ── D2: positions ───────────────────────────────────────────────────────────

# Retargeted by D2: the plain none arm is kept and still starts at position 0 (the first test below says so); the
# none_filler arms are the ones that start where the real arm does.

def test_receiver_tokens_start_at_the_same_position_in_real_and_filler_arms(chain_d2):
    for position in range(2):
        starts = {arm: hops(chain_d2, arm)[position]["receiver_prompt_starts_at_position"]
                  for arm in ["real", "filler_a", "filler_b"]}
        assert len(set(starts.values())) == 1, starts
        assert starts["real"] > 0


def test_the_plain_none_arm_still_starts_at_position_zero(chain_d2):
    for position in range(2):
        assert hops(chain_d2, "none")[position]["receiver_prompt_starts_at_position"] == 0


# ── D3: malformed relayed chat ──────────────────────────────────────────────

# Fixed by --fix_d3: these two tests build their pipelines with fix_d3=True. The same checks with the switch off still
# fail (tests/test_d3_switch.py::test_without_the_switch_every_relayed_turn_still_lacks_its_stop_token).

def test_every_relayed_sender_turn_ends_with_a_stop_token(chain_d3):
    for arm in ["real", "wrong"]:
        for entry in hops(chain_d3, arm):
            assert entry["sender_turns_without_stop_token"] == 0, (arm, entry["hop"])


def test_no_bos_token_sits_in_the_middle_of_a_mistral_receiver_input(mistral_chain_d3):
    bos_id = mistral_chain_d3.special["<s>"]
    for arm in ["real", "wrong", "padded"]:
        for entry in mistral_chain_d3.probes[arm][0]["hops"]:
            assert entry["full_input_problems"]["bos_not_at_start"] == 0, (arm, entry["hop"], bos_id)


# ── D4: prompt sentences ────────────────────────────────────────────────────

# Passes with --fix_d4 (neutral prompts). The original prompts still make false claims; tests/test_d4_switch.py checks
# that, so this test is the proof that D4 removes them.

def test_every_sentence_in_the_receiver_prompt_is_true_for_every_arm(chain_d4):
    for arm in ALL_ARMS:
        for entry in hops(chain_d4, arm):
            false_sentences = false_claims_for_hop(entry, chain_d4.system_prompts)
            assert false_sentences == [], (arm, entry["hop"], false_sentences)


# ── D5, D6: RLM context after a delegated call ──────────────────────────────

# D5 retargeted this test: the legacy cue claims a sub-call's answer was added to the context, which is false in the none,
# zeroed and random arms (tests/test_d5_switch.py checks that the legacy variant is still there as the default); with the
# cue off no cue token is appended in any kv arm, and with the neutral cue the same true sentence is appended in every arm.

def test_no_cue_token_is_appended_in_any_kv_arm_when_the_cue_is_off():
    tokenizer = TemplateTokenizer("qwen")
    marker_cue = marker_and_cue_tokens(tokenizer, cue="none")
    for arm in ["real", "none", "wrong", "zeroed", "random", "padded"]:
        assert call_composition(arm, tokenizer, "Paris", None, marker_cue)["cue_tokens"] == 0, arm


def test_the_neutral_cue_has_the_same_length_in_every_kv_arm():
    tokenizer = TemplateTokenizer("qwen")
    marker_cue = marker_and_cue_tokens(tokenizer, cue="neutral")
    lengths = {arm: call_composition(arm, tokenizer, "Paris", None, marker_cue)["cue_tokens"]
               for arm in ["real", "none", "wrong", "zeroed", "random", "padded"]}
    assert len(set(lengths.values())) == 1 and lengths["real"] > 0


def test_the_legacy_cue_is_appended_in_every_kv_arm_including_those_it_is_false_for():
    tokenizer = TemplateTokenizer("qwen")
    marker_cue = marker_and_cue_tokens(tokenizer)
    for arm in ["none", "zeroed", "random"]:
        assert call_composition(arm, tokenizer, "Paris", None, marker_cue)["cue_tokens"] > 0, arm


@pytest.mark.xfail(strict=True, reason="D6: the text arm appends the child's answer as text and no turn marker or cue; "
                                       "kv arms append a marker and a cue plus a cache (logs/ARM_PARITY.md)")
def test_rlm_text_and_kv_arms_append_the_same_kind_of_tokens():
    tokenizer = TemplateTokenizer("qwen")
    marker_cue = marker_and_cue_tokens(tokenizer)
    text = call_composition("text", tokenizer, "Paris", None, marker_cue)
    kv = call_composition("real", tokenizer, "Paris", None, marker_cue)
    assert (text["turn_marker_tokens"], text["cue_tokens"]) == (kv["turn_marker_tokens"], kv["cue_tokens"])


# ── D7: text relay baseline ─────────────────────────────────────────────────

# These two pass with --fix_d7 (the evaluator then builds the text relay with the kv arms' penalty and budget); without it
# the text relay still differs, which tests/test_d7_switch.py asserts.

def text_relay_config(model, tokenizer, switches):
    from lakv.evaluator import Evaluator

    evaluator = Evaluator(model, tokenizer, device="cpu", switches=switches)
    pipe, _kind = evaluator._build_pipeline("text_agent", None, dataset="hotpotqa", greedy=True)
    return pipe.config


def test_text_relay_sets_the_same_repetition_penalty_as_the_kv_arms():
    model, tokenizer, _special = build_probe_context("qwen")
    kv_config = build_probe_pipeline(model, tokenizer, ARM_CONFIGS["real"], as_experiment=True).config
    text_config = text_relay_config(model, tokenizer, ProtocolSwitches(fix_d7=True))
    assert text_config.repetition_penalty == kv_config.generation_kwargs["repetition_penalty"]


def test_text_relay_final_token_budget_equals_the_kv_arms():
    model, tokenizer, _special = build_probe_context("qwen")
    kv_budget = build_probe_pipeline(model, tokenizer, ARM_CONFIGS["real"], as_experiment=True).config.final_max_new_tokens
    assert text_relay_config(model, tokenizer, ProtocolSwitches(fix_d7=True)).final_max_new_tokens == kv_budget


# ── D8, D9: padded and length-matched arms ──────────────────────────────────

@pytest.mark.xfail(strict=True, reason="D8: the padded arm's donor is cut or zero-padded to the real length "
                                       "(logs/ARM_PARITY.md)")
def test_padded_arm_donor_needs_no_cutting_or_padding(chain):
    for entry in hops(chain, "padded"):
        assert entry["audit_log"]["handling"] == "exact"


def headline_wrong_arm_samples():
    manifest = json.loads((ROOT / "configs" / "headline_cells.json").read_text(encoding="utf-8"))
    spec = manifest["cells"][1]["arms"]["wrong"]
    path = ROOT / spec["file"]
    if not path.exists():
        pytest.skip(f"saved result {spec['file']} not present")
    return json.loads(path.read_text(encoding="utf-8"))[spec["config"]]["per_sample"]


# D9 keeps the +/-5% tolerance and the skips; these two tests are now label checks: the saved wrong arm stays within the
# tolerance, and the D9 report (lakv/d9_report.py, --report_d9) lists every question the arm skipped.

def test_wrong_arm_cache_length_is_within_the_tolerance_and_labelled_as_such():
    from lakv.d9_report import length_ratio_check

    check = length_ratio_check(headline_wrong_arm_samples())
    assert check["tolerance"] == 0.05
    assert check["n_hops"] > 0
    assert check["n_outside_tolerance"] == 0


def test_the_d9_report_lists_every_question_the_wrong_arm_skipped():
    from lakv.d9_report import cell_report

    samples = headline_wrong_arm_samples()
    skipped = sorted(s["idx"] for s in samples if any(l.get("skipped") for l in (s.get("audit_logs") or [])))
    config = "A_nopass_audit_length_matched"
    report = cell_report({config: {"per_sample": samples}}, config, n_expected=len(samples))
    assert sorted(entry["idx"] for entry in report["skipped"]) == skipped
    assert report["n_matched"] + report["n_skipped"] == len(samples)
    assert all(entry["reason"] for entry in report["skipped"])


# ── D10: the sandbox's text path ────────────────────────────────────────────

@pytest.mark.xfail(strict=True, reason="D10: llm_query returns the child's decoded text to the root's code in every kv arm "
                                       "(also zeroed), so code can pass it to final_answer (logs/ARM_PARITY.md)")
def test_child_text_cannot_reach_the_final_answer_in_a_zeroed_kv_arm():
    from lakv.rlm_repl_kv import RLMKVSession

    model, tokenizer, _special = build_probe_context("qwen")
    session = RLMKVSession(model, tokenizer, device="cpu", return_channel="kv", causal_audit_mode="zeroed",
                           max_turns=6)
    scripted = ["```python\nx = llm_query('what')\nprint('asked')\n```",
                "```python\nfinal_answer(x)\n```", "```python\nfinal_answer(x)\n```"]
    calls = {"n": 0}

    def scripted_turn(kv, next_logits, max_new_tokens):
        response = scripted[min(calls["n"], len(scripted) - 1)]
        calls["n"] += 1
        return kv, response, None

    session._generate_from_primed = scripted_turn
    result = session.run("Where does Beta live?", ["[A] Alpha is a thing.", "[B] Beta lives in a city."])
    assert result.child_texts, "the scripted session must have delegated"
    assert result.answer != result.child_texts[0]


# ── D11: random arm seeding ─────────────────────────────────────────────────

# Passes with --fix_d11 (seed_random=True is what the pipeline passes then); without it the noise still differs on every
# call, which tests/test_d11_switch.py asserts.

def test_random_arm_noise_is_reproducible():
    from lakv.causal_audit import apply_causal_audit

    real_kv = tuple((torch.randn(1, 2, 8, 4), torch.randn(1, 2, 8, 4)) for _ in range(2))
    first, _ = apply_causal_audit("random", real_kv, agent_idx=1, question_key="q", seed_random=True)
    second, _ = apply_causal_audit("random", real_kv, agent_idx=1, question_key="q", seed_random=True)
    assert torch.equal(first[0][0], second[0][0])
    assert copy.copy(STOP_IDS) is not None
