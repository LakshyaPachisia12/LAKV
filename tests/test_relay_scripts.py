"""CPU tests for harness/relay_scripts.py (no model weights)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.relay_scripts import (  # noqa: E402
    abbreviate_passages,
    agent_prompt_texts,
    append_token_to_cache,
    eot_to_append,
    needs_eot_append,
    question_index_map,
    set_repetition_penalty,
    stub_model,
)


def test_stub_model_fields():
    model = stub_model(28, [1, 2])
    assert model.config.num_hidden_layers == 28
    assert model.generation_config.eos_token_id == [1, 2]


class FakeTokenizer:
    """Chat template = '<s>role: content</s>' per message; ids are character codes."""

    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + "<assistant>"

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        return {"input_ids": torch.tensor([[ord(c) for c in text]])}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_agent_prompt_texts_uses_pipeline_prompts():
    from lakv.pipeline import LAKVPipeline, PipelineConfig
    config = PipelineConfig(use_layer_selection=False, compression_mode="none",
                            use_offset_correction=False, reconstruction_strategy="zeros",
                            dataset="hotpotqa")
    config.receiver_sees_passages = False
    pipe = LAKVPipeline(stub_model(4, [0]), FakeTokenizer(), config, device="cpu")
    question = "Context:\n[T] passage text\n\nQuestion: who?"
    texts = agent_prompt_texts(pipe, question)
    assert len(texts) == 3
    assert "passage text" in texts[0]
    assert "passage text" not in texts[1]
    assert texts[1].endswith("<user>Question: who?</user><assistant>")
    assert texts[0].startswith("<system>" + config.system_prompts[0])


def test_abbreviate_passages():
    text = "<user>Context:\n" + "x" * 500 + "\n\nQuestion: why?</user>"
    short = abbreviate_passages(text, keep=10)
    assert short.startswith("<user>Context:\nxxxxxxxxxx [... 490 characters")
    assert short.endswith("\n\nQuestion: why?</user>")


def test_abbreviate_passages_leaves_other_text():
    assert abbreviate_passages("Question: only") == "Question: only"
    short_body = "Context:\nabc\n\nQuestion: q"
    assert abbreviate_passages(short_body, keep=10) == short_body


def test_question_index_map():
    samples = [{"question": "a"}, {"question": "b"}, {"question": "c"}]
    assert question_index_map(samples, n_scored=2) == {"a": 0, "b": 1}


def test_set_repetition_penalty_copies_dict():
    shared = {"do_sample": False, "repetition_penalty": 1.05}
    presets = {"A": SimpleNamespace(generation_kwargs=shared), "B": SimpleNamespace(generation_kwargs=shared)}
    set_repetition_penalty(presets, ["A"], 1.0)
    assert presets["A"].generation_kwargs["repetition_penalty"] == 1.0
    assert presets["B"].generation_kwargs["repetition_penalty"] == 1.05
    assert shared["repetition_penalty"] == 1.05


def test_eot_to_append():
    assert eot_to_append([5, 6, 151645], [151645, 151643]) == 151645
    assert eot_to_append([5, 6], [151645]) is None
    assert eot_to_append([], [151645]) is None


def test_needs_eot_append():
    assert needs_eot_append(cache_len=109, injected_len=50, prompt_len=50, n_gen=10)
    assert not needs_eot_append(cache_len=110, injected_len=50, prompt_len=50, n_gen=10)
    with pytest.raises(ValueError):
        needs_eot_append(cache_len=120, injected_len=50, prompt_len=50, n_gen=10)


class FakeCache:
    def __init__(self, layers):
        self.layers = [list(pair) for pair in layers]


class FakeModel:
    """Appends one K/V position filled with the token id; records the call."""

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, past_key_values, position_ids, attention_mask, use_cache):
        self.calls.append({"position": int(position_ids[0, 0]), "mask_len": int(attention_mask.shape[1])})
        token = float(input_ids[0, 0])
        for pair in past_key_values.layers:
            k, v = pair
            new = torch.full((k.shape[0], k.shape[1], 1, k.shape[3]), token)
            pair[0] = torch.cat([k, new], dim=2)
            pair[1] = torch.cat([v, new], dim=2)
        return SimpleNamespace(past_key_values=past_key_values)


def test_append_token_to_cache():
    kv = tuple((torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4)) for _ in range(3))
    model = FakeModel()
    out = append_token_to_cache(model, kv, token_id=7, device="cpu",
                                to_tuple=lambda c: tuple(tuple(p) for p in c.layers),
                                to_dynamic_cache=FakeCache)
    assert len(out) == 3
    assert out[0][0].shape[2] == 6
    assert float(out[2][1][0, 0, 5, 0]) == 7.0
    assert model.calls == [{"position": 5, "mask_len": 6}]
