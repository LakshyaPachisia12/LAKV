"""Decision D7 (docs/PROTOCOL_V2.md, --fix_d7): the text relay gets the same decoding as the kv arms.

Three things, all in lakv_v2/pipeline/text_agent.py: the same repetition penalty (the A preset's) and the same token budget
(512) as the kv arms; the same penalty scope as D1 (generated tokens of the current turn only); and, together with D3, the
same capped-hop rule (every relayed turn is followed by its stop token, one is added after a capped turn).

Tiny random-weight model on CPU, fp32 and bf16, fake Qwen-style and Mistral-style tokenizers."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import ARM_CONFIGS, build_probe_pipeline, force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.evaluator import PRESETS, Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402
from lakv_v2.pipeline.text_agent import TextAgentPipelineConfig  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
OFF = ProtocolSwitches()
D7 = ProtocolSwitches(fix_d7=True)
D7_D3 = ProtocolSwitches(fix_d7=True, fix_d3=True)
D7_ALL = ProtocolSwitches(fix_d7=True, fix_d3=True, fix_d1_hop0=True, fix_d1_receivers=True)


def tiny_model(style="qwen", dtype=torch.float32, stop_step=6):
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    if stop_step is not None:
        force_stop_at_step(model, STOP_IDS[style][0], stop_step)
    return model.to(dtype)


def text_pipe(model, style, switches, config_name="text_agent", budget=None, penalty=None):
    evaluator = Evaluator(model, TemplateTokenizer(style), device="cpu", switches=switches)
    pipe, _kind = evaluator._build_pipeline(config_name, None, dataset="hotpotqa", greedy=True)
    if budget is not None:
        pipe.config.intermediate_max_new_tokens = budget
        pipe.config.final_max_new_tokens = budget
    if penalty is not None:
        pipe.config.repetition_penalty = penalty
    return pipe


class GenerateRecorder:
    """Records every model.generate() call of a text-relay run: input length and the kwargs it was given."""

    def __init__(self, model):
        self.model = model
        self.calls = []
        self.original = model.generate

    def __enter__(self):
        def wrapped(*args, **kwargs):
            ids = kwargs.get("input_ids")
            self.calls.append({"input_len": int(ids.shape[1]), "kwargs": dict(kwargs)})
            return self.original(*args, **kwargs)

        self.model.generate = wrapped
        return self

    def __exit__(self, *exc):
        self.model.generate = self.original


def run_recorded(pipe, question=0):
    with GenerateRecorder(pipe.model) as recorder:
        pipe.run(fake_question(question))
    return recorder.calls


# ── penalty and budget ──────────────────────────────────────────────────────

def test_the_default_text_config_is_unchanged_without_the_switch():
    config = TextAgentPipelineConfig()
    assert config.repetition_penalty is None and config.final_max_new_tokens == 1536
    assert config.fix_d7 is False and config.fix_d3 is False


def test_with_fix_d7_the_text_relay_has_the_kv_arms_penalty_and_budget():
    model = tiny_model()
    kv = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], as_experiment=True).config
    config = text_pipe(model, "qwen", D7).config
    assert config.repetition_penalty == kv.generation_kwargs["repetition_penalty"] == PRESETS["A"].generation_kwargs[
        "repetition_penalty"]
    assert config.final_max_new_tokens == kv.final_max_new_tokens == 512
    assert config.intermediate_max_new_tokens == kv.intermediate_max_new_tokens


def test_without_the_switch_the_text_relay_keeps_its_old_penalty_and_budget():
    config = text_pipe(tiny_model(), "qwen", OFF).config
    assert config.repetition_penalty is None and config.final_max_new_tokens == 1536


def test_the_matched_variant_agrees_with_fix_d7():
    config = text_pipe(tiny_model(), "qwen", D7, config_name="text_agent_matched").config
    assert config.final_max_new_tokens == 512 and config.repetition_penalty == 1.05


def test_the_penalty_is_handed_to_generate_only_with_the_switch():
    off = run_recorded(text_pipe(tiny_model(), "qwen", OFF))
    on = run_recorded(text_pipe(tiny_model(), "qwen", D7))
    assert all("repetition_penalty" not in call["kwargs"] for call in off)
    assert all(call["kwargs"].get("repetition_penalty") == 1.05 for call in on)


def test_the_switches_are_copied_onto_the_text_config():
    config = text_pipe(tiny_model(), "qwen", D7_ALL).config
    assert (config.fix_d7, config.fix_d3, config.fix_d1_hop0) == (True, True, True)
    off = text_pipe(tiny_model(), "qwen", OFF).config
    assert (off.fix_d7, off.fix_d3, off.fix_d1_hop0) == (False, False, False)


# ── scope (D1) ──────────────────────────────────────────────────────────────

def test_without_the_switch_every_text_hop_hands_generate_the_whole_prompt():
    pipe = text_pipe(tiny_model(), "qwen", OFF)
    calls = run_recorded(pipe)
    assert len(calls) == 3 and all(call["input_len"] > 1 for call in calls)


def test_with_fix_d7_the_receivers_hand_generate_one_token_and_hop_0_follows_fix_d1_hop0():
    calls = run_recorded(text_pipe(tiny_model(), "qwen", D7))
    assert calls[0]["input_len"] > 1 and [call["input_len"] for call in calls[1:]] == [1, 1]
    calls = run_recorded(text_pipe(tiny_model(), "qwen", ProtocolSwitches(fix_d7=True, fix_d1_hop0=True)))
    assert [call["input_len"] for call in calls] == [1, 1, 1]


def reference_generation(model, prompt_ids, penalty, max_new, stop_ids):
    """Greedy decode with the penalty over this turn's generated tokens only (the first token is unpenalised)."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([list(prompt_ids)]), use_cache=True)
        logits = out.logits[0, -1].clone()
        cache = out.past_key_values
        generated = []
        for _ in range(max_new):
            scores = logits.clone()
            for token in set(generated):
                scores[token] = scores[token] * penalty if scores[token] < 0 else scores[token] / penalty
            token = int(scores.argmax())
            if token in stop_ids and not generated:
                return []
            generated.append(token)
            if token in stop_ids:
                break
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            logits = out.logits[0, -1].clone()
            cache = out.past_key_values
    return generated


@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_a_primed_text_hop_equals_the_reference_decode(style):
    model = tiny_model(style, stop_step=None)
    pipe = text_pipe(model, style, ProtocolSwitches(fix_d7=True, fix_d1_hop0=True), budget=6, penalty=3.0)
    stops = set(STOP_IDS[style])
    pipe.run(fake_question(0))
    for record in pipe.last_run_hop_records:
        expected = reference_generation(model, record["prompt_ids"], 3.0, 6, stops)
        assert record["gen_ids"] == expected


def test_a_legacy_text_hop_differs_from_the_reference_when_the_penalty_is_strong():
    model = tiny_model(stop_step=None)
    pipe = text_pipe(model, "qwen", OFF, budget=6, penalty=50.0)
    pipe.run(fake_question(0))
    record = pipe.last_run_hop_records[1]
    assert record["gen_ids"] != reference_generation(model, record["prompt_ids"], 50.0, 6, set(STOP_IDS["qwen"]))


def test_the_primed_path_refuses_sampling():
    pipe = text_pipe(tiny_model(), "qwen", D7)
    pipe.config.do_sample = True
    with pytest.raises(ValueError, match="greedy"):
        pipe.run(fake_question(0))


# ── the capped-hop rule (D3) ────────────────────────────────────────────────

def stop_string(style):
    return TemplateTokenizer(style).decode([STOP_IDS[style][0]])


def receiver_prompts(pipe):
    return [record["prompt_ids"] for record in pipe.last_run_hop_records]


@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_a_capped_turn_is_relayed_followed_by_a_stop_token(style, dtype_name):
    pipe = text_pipe(tiny_model(style, DTYPES[dtype_name], stop_step=None), style, D7_D3, budget=3)
    result = pipe.run(fake_question(0))
    stop = STOP_IDS[style][0]
    assert [entry["capped"] for entry in pipe.last_run_d3_log] == [True, True]
    for entry in pipe.last_run_d3_log:
        assert entry["appended_token_ids"] == [stop]
    verifier_prompt = receiver_prompts(pipe)[1]
    assert stop in verifier_prompt
    assert result.hop_texts and not result.hop_texts[0].endswith(stop_string(style))


@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_a_turn_that_stopped_by_itself_is_relayed_followed_by_a_stop_token_and_not_counted_as_capped(style):
    pipe = text_pipe(tiny_model(style, stop_step=6), style, D7_D3)
    pipe.run(fake_question(0))
    assert [entry["capped"] for entry in pipe.last_run_d3_log] == [False, False]
    assert STOP_IDS[style][0] in receiver_prompts(pipe)[1]


def test_the_stop_token_follows_the_sender_text_inside_the_receiver_prompt():
    pipe = text_pipe(tiny_model(stop_step=None), "qwen", D7_D3, budget=3)
    pipe.run(fake_question(0))
    tokenizer = pipe.tokenizer
    sender_text = pipe.last_run_hop_texts[0]
    sender_ids = tokenizer(sender_text, add_special_tokens=False)["input_ids"]
    prompt = receiver_prompts(pipe)[1]
    stop = STOP_IDS["qwen"][0]
    positions = [i for i in range(len(prompt) - len(sender_ids)) if prompt[i:i + len(sender_ids)] == sender_ids
                 and prompt[i + len(sender_ids)] == stop]
    assert positions, "the sender's text, then its stop token, must appear in the receiver's prompt"


def test_without_d3_or_without_d7_no_stop_token_is_added_to_the_relayed_text():
    for switches in (D7, ProtocolSwitches(fix_d3=True), OFF):
        pipe = text_pipe(tiny_model(stop_step=None), "qwen", switches, budget=3)
        pipe.run(fake_question(0))
        assert pipe.last_run_d3_log == []
        prompt = receiver_prompts(pipe)[1]
        # the chat template's own end-of-turn markers are there; the sender's text is not followed by one before them
        sender_ids = pipe.tokenizer(pipe.last_run_hop_texts[0], add_special_tokens=False)["input_ids"]
        starts = [i for i in range(len(prompt) - len(sender_ids)) if prompt[i:i + len(sender_ids)] == sender_ids]
        assert starts and all(prompt[i + len(sender_ids)] != STOP_IDS["qwen"][0] for i in starts)


def test_the_payload_bytes_still_count_the_decoded_text_only():
    plain = text_pipe(tiny_model(stop_step=None), "qwen", OFF, budget=3).run(fake_question(0))
    with_stop = text_pipe(tiny_model(stop_step=None), "qwen", D7_D3, budget=3).run(fake_question(0))
    assert with_stop.hop_bytes == plain.hop_bytes


def test_the_d3_log_resets_every_run():
    pipe = text_pipe(tiny_model(stop_step=None), "qwen", D7_D3, budget=3)
    pipe.run(fake_question(0))
    pipe.run(fake_question(1))
    assert [entry["agent_idx"] for entry in pipe.last_run_d3_log] == [0, 1]


def test_the_evaluator_saves_the_d3_log_and_counts_capped_hops_for_the_text_relay(tmp_path):
    model = tiny_model(stop_step=None)
    evaluator = Evaluator(model, TemplateTokenizer("qwen"), device="cpu", switches=D7_D3)
    data = [{"question": fake_question(i), "answer": "Paris"} for i in range(2)]
    original = Evaluator._build_pipeline

    def small_budget(self, *args, **kwargs):
        pipe, kind = original(self, *args, **kwargs)
        pipe.config.intermediate_max_new_tokens = 3
        pipe.config.final_max_new_tokens = 3
        return pipe, kind

    Evaluator._build_pipeline = small_budget
    try:
        results = evaluator.run_experiment(data, None, configs_to_run=["text_agent"], n_samples=2,
                                           output_dir=str(tmp_path), dataset_name="hotpotqa", greedy=True)
    finally:
        Evaluator._build_pipeline = original
    cell = results["text_agent"]
    assert all(len(sample["d3"]) == 2 for sample in cell["per_sample"])
    assert cell["summary"]["d3_capped_hops"] == 4 and cell["summary"]["d3_relayed_hops"] == 4
