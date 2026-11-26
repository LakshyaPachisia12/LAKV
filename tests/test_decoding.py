"""CPU tests for harness/decoding.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.decoding import (  # noqa: E402
    bool_default,
    decoding_differences,
    int_default,
    pick_generation_config,
    repetition_penalty_literals,
)


def test_identical_arms_have_no_differences():
    entry = {"generation_kwargs": {"do_sample": False}, "final_max_new_tokens": 512}
    per_arm = {"real": dict(entry, audit_mode="none"), "none": dict(entry, audit_mode="dropped")}
    assert decoding_differences(per_arm) == []


def test_differences_and_missing_records_are_listed():
    per_arm = {"real": {"final_max_new_tokens": 512}, "none": {"final_max_new_tokens": 256}, "wrong": None}
    problems = decoding_differences(per_arm)
    assert any(p.startswith("wrong: no decoding record") for p in problems)
    assert any(p.startswith("final_max_new_tokens") for p in problems)


def test_pick_generation_config():
    picked = pick_generation_config({"do_sample": True, "top_k": 20, "bos_token_id": 1})
    assert picked["do_sample"] is True and picked["top_k"] == 20
    assert picked["repetition_penalty"] is None
    assert "bos_token_id" not in picked


def test_source_parsers():
    src = ("def __init__(self, max_turns: int = 10, root_max_new_tokens: int = 300,\n"
           "             kv_decision_cue: bool = True):\n"
           "    repetition_penalty = 1.05\n"
           "    model.generate(do_sample=False, repetition_penalty=1.05)\n")
    assert int_default(src, "max_turns") == 10
    assert int_default(src, "root_max_new_tokens") == 300
    assert int_default(src, "missing") is None
    assert bool_default(src, "kv_decision_cue") is True
    assert repetition_penalty_literals(src) == [1.05, 1.05]


def _script():
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("decoding_settings", root / "scripts" / "decoding_settings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fmt_record():
    ds = _script()
    assert ds.fmt_record(None) == "**no record**"
    text = ds.fmt_record({"generation_kwargs": {"do_sample": False, "repetition_penalty": 1.05},
                          "intermediate_max_new_tokens": 512, "final_max_new_tokens": 512, "n_agents": 3})
    assert "do_sample=False" in text and "512/512" in text and "n_agents=3" in text


def test_rlm_constants_from_real_source():
    ds = _script()
    constants = ds.rlm_constants()
    assert constants["max_turns"] == 10
    assert constants["root_max_new_tokens"] == 300
    assert constants["child_max_new_tokens"] == 200
    assert constants["kv_decision_cue"] is True


def test_chain_records_with_fake_loader(tmp_path, monkeypatch):
    ds = _script()
    from types import SimpleNamespace
    record = {"generation_kwargs": {"do_sample": False}, "final_max_new_tokens": 512}

    def load_arm(spec):
        return {"meta": {"decoding_per_config": {spec["config"]: dict(record, audit_mode=spec["config"])}}}

    cells = ds.chain_records(SimpleNamespace(load_arm=load_arm))
    assert len(cells) == 7
    assert all(cell["differences"] == [] for cell in cells)


def test_render_has_sections():
    ds = _script()
    cells = [{"name": "cell", "per_arm": {"real": None}, "differences": ["real: no decoding record in run metadata"]}]
    text = ds.render(cells, {"m": {k: None for k in ("do_sample", "temperature", "top_p", "top_k",
                                                      "repetition_penalty", "eos_token_id")}},
                     {"m": {"rendered": "<t>", "tokenizer_eos": 2}}, {"max_turns": 10}, {"run": {"n": 50}})
    assert "### cell" in text and "**no record**" in text
    assert "## What actually takes effect" in text
    assert "## Differences between arms" in text
