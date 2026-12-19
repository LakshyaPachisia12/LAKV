"""OLMo-2 support for the zero-key check (RESULTS_LOG R-095): registry entries, and the span-mask hooks on OLMo-2's own
attention class (QK-norm on the full q/k projection, MHA with 32 KV heads; a tiny random-weight model, CPU only)."""
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lakv.span_mask import _attention_modules, relay_span_mask  # noqa: E402

OLMO = "allenai/OLMo-2-1124-7B-Instruct"


def matrix():
    return yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))


def test_olmo2_is_a_cloud_model_with_frozen_settings_and_three_cells():
    raw = matrix()
    assert raw["models"]["olmo2"] == {"name": OLMO, "machine": "C"}
    import modal_runner      # noqa: E402  (imports modal; the module guards its local-only parts)
    assert modal_runner.GPU_FOR_MODEL["olmo2"] == "L40S"
    cells = {c["id"]: c for c in raw["cells"] if c["model"] == "olmo2"}
    assert set(cells) == {"zk_intact_olmo2_n100", "zk_zeroed10_olmo2_n100", "zk_masked10_olmo2_n100"}
    assert cells["zk_intact_olmo2_n100"]["arms"] == ["real", "none"]
    assert cells["zk_zeroed10_olmo2_n100"]["overrides"] == {"frac_zeroed": 0.1}
    assert cells["zk_masked10_olmo2_n100"]["overrides"] == {"frac_zeroed": 0.1, "mask_damaged": True}
    assert all(c["n"] == 100 and c["layout"] == "chain" for c in cells.values())
    frozen = json.loads((ROOT / "configs" / "frozen" / "OLMo-2-1124-7B-Instruct.json").read_text(encoding="utf-8"))
    assert frozen["cache"]["prompt_template"] == "v2_neutral_c" and frozen["cache"]["max_new_tokens"] == 512
    llama = json.loads((ROOT / "configs" / "frozen" / "Llama-3.1-8B-Instruct.json").read_text(encoding="utf-8"))
    assert {k: {a: b for a, b in v.items() if a != "_note"} for k, v in frozen.items()} == \
           {k: {a: b for a, b in v.items() if a != "_note"} for k, v in llama.items()}


def tiny_olmo2():
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    config = Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=4, max_position_embeddings=256)
    model = Olmo2ForCausalLM(config).eval()
    model.config._attn_implementation = "eager"
    for m in model.modules():
        if hasattr(m, "config"):
            m.config._attn_implementation = "eager"
    return model


def test_span_mask_finds_every_olmo2_attention_layer():
    assert sorted(_attention_modules(tiny_olmo2())) == [0, 1, 2]


def test_masked_olmo2_slots_get_zero_attention_in_every_layer_and_change_the_output():
    from transformers import DynamicCache
    model = tiny_olmo2()
    ids = torch.randint(1, 60, (1, 12))
    with torch.no_grad():
        cache = model(input_ids=ids[:, :9], use_cache=True).past_key_values
        plain = model(input_ids=ids[:, 9:], past_key_values=cache, use_cache=True, output_attentions=True)
    spans = {layer: (6, 9) for layer in range(3)}
    with torch.no_grad():
        cache = model(input_ids=ids[:, :9], use_cache=True).past_key_values
        with relay_span_mask(model, spans):
            masked = model(input_ids=ids[:, 9:], past_key_values=cache, use_cache=True, output_attentions=True)
    for layer in range(3):
        assert float(masked.attentions[layer][0, :, -1, 6:9].abs().max()) == 0.0
        assert float(plain.attentions[layer][0, :, -1, 6:9].sum()) > 0.0
        assert float(masked.attentions[layer][0, :, -1, :].sum(dim=1).min()) == pytest.approx(1.0, abs=1e-5)
    assert not torch.allclose(plain.logits, masked.logits, atol=1e-6)
    assert not any(m._forward_pre_hooks for m in model.modules())
