"""Decision D4 (docs/PROTOCOL_V2.md): one neutral system prompt per hop, shared by every arm (--fix_d4).

The neutral set is PROMPT_SETS["hotpotqa_neutral"], copied in from commit 62baedf of feat/mask-relay. What is checked:
- the copy is exact, and no sentence of it makes a claim that a none, zeroed or random arm could falsify;
- the original prompts still make those claims (so the switch has something to remove);
- the switch puts the neutral prompts on the chain pipelines, the ablation pipelines and the text relay, and on
  nothing else; with it off nothing changes;
- it is refused where there is no neutral set (GSM8K) or the prompts are replaced by another mechanism (two_agent).
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import (  # noqa: E402
    ARM_CONFIGS,
    HopIds,
    PROMPT_CLAIMS,
    build_probe_pipeline,
    force_stop_at_step,
    make_tiny_model,
)
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.pipeline import PROMPT_SETS, neutral_prompt_set  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

D4 = ProtocolSwitches(fix_d4=True)
OFF = ProtocolSwitches()


def tiny_evaluator(switches):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    return Evaluator(model, TemplateTokenizer("qwen"), device="cpu", switches=switches)


# ── the prompt set ──────────────────────────────────────────────────────────

def test_the_neutral_set_has_one_prompt_per_hop_and_keeps_the_reasoner_prompt():
    neutral = PROMPT_SETS["hotpotqa_neutral"]
    assert len(neutral) == 3
    assert neutral[0] == PROMPT_SETS["hotpotqa"][0]
    assert neutral[1] != PROMPT_SETS["hotpotqa"][1]
    assert neutral[2] != PROMPT_SETS["hotpotqa"][2]


def test_the_neutral_prompts_make_none_of_the_claims_a_cache_less_arm_would_falsify():
    neutral = PROMPT_SETS["hotpotqa_neutral"]
    for claim in PROMPT_CLAIMS:
        hop = 1 if claim["agent"] == "Verifier" else 2
        assert claim["phrase"] not in neutral[hop]


def test_the_original_prompts_still_make_those_claims():
    original = PROMPT_SETS["hotpotqa"]
    for claim in PROMPT_CLAIMS:
        hop = 1 if claim["agent"] == "Verifier" else 2
        assert claim["phrase"] in original[hop]


def test_the_copy_is_exactly_the_text_of_commit_62baedf():
    """Compares with the source commit when this checkout has it (skipped otherwise)."""
    shown = subprocess.run(["git", "show", "62baedf:lakv/pipeline.py"], capture_output=True, text=True,
                           encoding="utf-8", cwd=ROOT)
    if shown.returncode != 0:
        pytest.skip("commit 62baedf is not in this checkout")
    namespace = {"PROMPT_SETS": {"hotpotqa": PROMPT_SETS["hotpotqa"]}}
    lines = shown.stdout.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith('PROMPT_SETS["hotpotqa_neutral"] = ['))
    end = next(i for i in range(start, len(lines)) if lines[i] == "]")
    exec("\n".join(lines[start:end + 1]), namespace)
    assert namespace["PROMPT_SETS"]["hotpotqa_neutral"] == PROMPT_SETS["hotpotqa_neutral"]


def test_2wikimultihopqa_uses_the_same_neutral_set_as_hotpotqa():
    assert PROMPT_SETS["2wikimultihopqa_neutral"] == PROMPT_SETS["hotpotqa_neutral"]


def test_neutral_prompt_set_returns_a_copy_and_refuses_a_dataset_without_one():
    prompts = neutral_prompt_set("hotpotqa")
    prompts[1] = "changed"
    assert neutral_prompt_set("hotpotqa")[1] != "changed"
    with pytest.raises(ValueError):
        neutral_prompt_set("squad")


# ── the switch ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("arm", ["real", "none", "zeroed", "random"])
def test_every_arm_gets_the_same_neutral_prompts_with_the_switch(arm):
    pipe = build_probe_pipeline(tiny_evaluator(D4).model, TemplateTokenizer("qwen"), ARM_CONFIGS[arm], switches=D4)
    assert pipe.config.system_prompts == PROMPT_SETS["hotpotqa_neutral"]


def test_without_the_switch_the_original_prompts_stay():
    pipe = build_probe_pipeline(tiny_evaluator(OFF).model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"],
                                switches=OFF)
    assert pipe.config.system_prompts == PROMPT_SETS["hotpotqa"]


def test_the_neutral_prompt_changes_the_receiver_tokens_and_not_the_reasoner_tokens():
    model = tiny_evaluator(OFF).model
    prompt_ids = {}
    for name, switches in (("off", OFF), ("on", D4)):
        pipe = build_probe_pipeline(model, TemplateTokenizer("qwen"), ARM_CONFIGS["real"], switches=switches)
        recorder = HopIds(pipe)
        recorder.install()
        try:
            pipe.run(fake_question(0))
        finally:
            recorder.uninstall()
        prompt_ids[name] = [hop["prompt_ids"] for hop in recorder.hops]
    assert prompt_ids["on"][0] == prompt_ids["off"][0]
    assert prompt_ids["on"][1] != prompt_ids["off"][1]
    assert prompt_ids["on"][2] != prompt_ids["off"][2]


def test_the_ablation_pipelines_get_the_neutral_prompts_too(monkeypatch):
    import lakv.evaluator as evaluator_module

    monkeypatch.setattr(evaluator_module, "resolve_ablation_indices", lambda spec, n_layers: [0, 1])
    evaluator = tiny_evaluator(D4)
    pipe, _kind = evaluator._build_pipeline("C_top20", None, dataset="hotpotqa", greedy=True)
    assert pipe.config.system_prompts == PROMPT_SETS["hotpotqa_neutral"]


def test_the_text_relay_gets_the_neutral_prompts_too():
    on, _kind = tiny_evaluator(D4)._build_pipeline("text_agent", None, dataset="hotpotqa", greedy=True)
    off, _kind = tiny_evaluator(OFF)._build_pipeline("text_agent", None, dataset="hotpotqa", greedy=True)
    assert on.config.system_prompts == PROMPT_SETS["hotpotqa_neutral"]
    assert off.config.system_prompts == PROMPT_SETS["hotpotqa"]


def test_the_single_agent_baseline_keeps_its_own_prompt():
    on, _kind = tiny_evaluator(D4)._build_pipeline("single_agent", None, dataset="hotpotqa", greedy=True)
    off, _kind = tiny_evaluator(OFF)._build_pipeline("single_agent", None, dataset="hotpotqa", greedy=True)
    assert on.config.system_prompt == off.config.system_prompt


def test_the_switch_is_refused_without_a_neutral_set_and_with_the_two_agent_arch(monkeypatch):
    monkeypatch.setitem(PROMPT_SETS, "squad", PROMPT_SETS["hotpotqa"])   # a dataset with prompts but no neutral set
    evaluator = tiny_evaluator(D4)
    with pytest.raises(ValueError):
        evaluator._build_pipeline("A", None, dataset="squad", greedy=True)
    with pytest.raises(ValueError):
        evaluator._build_pipeline("A", None, arch="two_agent", dataset="hotpotqa", greedy=True)


def test_the_sanity_check_uses_the_switches(monkeypatch):
    """run_sanity_check builds its own pipelines; with the switches on they must carry them."""
    import lakv.evaluator as evaluator_module

    built = []

    class Stub:
        def __init__(self, model, tokenizer, config, device):
            self.config = config
            built.append(config)

        def run(self, question):
            return SimpleNamespace(answer="The answer is: x", total_compressed_mb=1.0, overall_compression_ratio=1.0)

    monkeypatch.setattr(evaluator_module, "LAKVPipeline", Stub)
    switches = ProtocolSwitches(fix_d3=True, fix_d1_hop0=True, fix_d1_receivers=True, fix_d4=True)
    evaluator = tiny_evaluator(switches)
    evaluator.run_sanity_check(None, dataset=[{"question": "q", "answer": "a"}], n_samples=1,
                               dataset_name="hotpotqa", greedy=True)
    assert len(built) == 2
    for config in built:
        assert (config.fix_d3, config.fix_d1_hop0, config.fix_d1_receivers) == (True, True, True)
        assert config.system_prompts == PROMPT_SETS["hotpotqa_neutral"]
