"""CPU pipeline tests for the novelty-wave hooks (tiny random Qwen2, stub tokenizer). RESULTS_LOG R-096 to R-099."""
import pytest
import torch

from harness.condition_plan import make_plan
from harness.condition_runner import apply_plan_overrides
from lakv import novelty_arms as na
from lakv.pipeline import LAKVPipeline, PipelineConfig
from tests.test_maskzero import StubTok, tiny_model  # noqa: F401  (fixture)

BLOB = "Context:\nalpha beta\n\nQuestion: who?"


class Recorder(StubTok):
    """Keeps every chat template it is asked to render, so tests can read the prompts."""
    def __init__(self):
        self.seen = []

    def apply_chat_template(self, messages, **kw):
        text = super().apply_chat_template(messages, **kw)
        self.seen.append(text)
        return text


def make_pipe(model, n_agents=3, **kw):
    cfg = PipelineConfig(use_layer_selection=False, compression_mode="none", use_offset_correction=False,
                         reconstruction_strategy="zeros", dataset="hotpotqa", n_agents=n_agents,
                         intermediate_max_new_tokens=6, final_max_new_tokens=6, fix_d3=False, **kw)
    cfg.generation_kwargs = dict(cfg.generation_kwargs, do_sample=False)
    return LAKVPipeline(model, Recorder(), cfg, device="cpu")


def test_defaults_unchanged(tiny_model):
    a = make_pipe(tiny_model).run(BLOB)
    b = make_pipe(tiny_model, agent0_max_new_tokens=None, agent0_task=None, agent0_system_suffix="").run(BLOB)
    assert a.answer == b.answer and a.hop_texts == b.hop_texts


def test_sender_cap_limits_only_agent0(tiny_model):
    pipe = make_pipe(tiny_model, agent0_max_new_tokens=2)
    res = pipe.run(BLOB)
    assert len(pipe._run_trace[0]["gen_ids"]) <= 2
    assert len(res.hop_texts) == 2


def test_cap_zero_relays_prompt_cache_only(tiny_model):
    pipe = make_pipe(tiny_model, agent0_max_new_tokens=0)
    res = pipe.run(BLOB)
    assert res.hop_texts[0] == "" and pipe._run_trace[0]["gen_ids"] == []
    prompt_len = len(pipe._run_trace[0]["prompt_ids"])
    # the receiver was handed exactly the sender's prompt cache (fix_d3 is off here, so no stop token is added)
    assert pipe.last_run_relay_lens[1] == prompt_len


def test_cap_zero_only_for_a_sender(tiny_model):
    pipe = make_pipe(tiny_model)
    ids = pipe._agent_input_ids(BLOB, 0)
    with pytest.raises(ValueError):
        pipe._generate_intermediate_with_hidden(ids, pipe._to_tuple(tiny_model(ids, use_cache=True).past_key_values), max_new=0)


def test_sender_task_and_suffix_change_agent0_only(tiny_model):
    plain = make_pipe(tiny_model)
    swapped = make_pipe(tiny_model, agent0_task="count", agent0_system_suffix=na.SENDER_SYSTEM_SUFFIXES["marker"])
    assert not torch.equal(plain._agent_input_ids(BLOB, 0), swapped._agent_input_ids(BLOB, 0))
    for agent in (1, 2):
        assert torch.equal(plain._agent_input_ids(BLOB, agent), swapped._agent_input_ids(BLOB, agent))
    text = swapped.tokenizer.seen[-1] if swapped.tokenizer.seen else ""
    swapped._agent_input_ids(BLOB, 0)
    seen = swapped.tokenizer.seen[-1]
    assert na.ROLE_MARKER in seen and na.SENDER_TASKS["count"] in seen and "who?" not in seen and "alpha beta" in seen


def test_depth_four_runs_five_agents(tiny_model):
    plan = make_plan(dict(model="qwen25", dataset="hotpotqa", layout="chain", relay="cache", arm="real",
                          prompt_template="v2_neutral_c", max_new_tokens=6, depth=4))
    pipe = make_pipe(tiny_model)
    tiny_model.config.num_hidden_layers = 2
    apply_plan_overrides(pipe, plan, tiny_model)
    assert pipe.config.n_agents == 5 and len(pipe.config.system_prompts) == 5
    res = pipe.run(BLOB)
    assert len(res.hop_texts) == 4 and len(res.hop_stats) == 4


def test_band_zero10_changes_only_band_layers(tiny_model):
    pipe = make_pipe(tiny_model, band_layers=(0,), band_op="zero10")
    pipe.run(BLOB)
    log = [e for e in pipe.last_run_audit_logs if e["mode"] == "band_zero10"]
    assert len(log) == 2 and all(e["band_layers"] == [0] for e in log)


def test_band_wrong_needs_a_donor_mode(tiny_model):
    pipe = make_pipe(tiny_model, band_layers=(0,), band_op="wrong")
    with pytest.raises(ValueError, match="donor"):
        pipe.run(BLOB)


def test_band_config_validation():
    base = dict(use_layer_selection=False, compression_mode="none", use_offset_correction=False,
                reconstruction_strategy="zeros", dataset="hotpotqa")
    with pytest.raises(ValueError):
        PipelineConfig(**base, band_layers=(0,))
    with pytest.raises(ValueError):
        PipelineConfig(**base, band_layers=(0,), band_op="bogus")


def test_apply_overrides_sets_band_layers_from_model_depth(tiny_model):
    plan = make_plan(dict(model="qwen25", dataset="hotpotqa", layout="chain", relay="cache", arm="real",
                          prompt_template="v2_neutral_c", max_new_tokens=6, band="top", band_op="zero10"))
    pipe = make_pipe(tiny_model)
    tiny_model.config.num_hidden_layers = 28
    apply_plan_overrides(pipe, plan, tiny_model)
    tiny_model.config.num_hidden_layers = 2
    assert pipe.config.band_layers == tuple(range(19, 28)) and pipe.config.band_op == "zero10"


# ── the text pipeline ──
def make_text(model, **kw):
    from lakv_v2.pipeline.text_agent import TextAgentPipeline, TextAgentPipelineConfig
    cfg = TextAgentPipelineConfig(dataset="hotpotqa", intermediate_max_new_tokens=6, final_max_new_tokens=6,
                                  receiver_sees_passages=False, **kw)
    return TextAgentPipeline(model, Recorder(), cfg, device="cpu")


def test_text_sender_cap_zero_relays_empty_message(tiny_model):
    pipe = make_text(tiny_model, agent0_max_new_tokens=0)
    res = pipe.run(BLOB)
    assert res.hop_texts[0] == "" and pipe.last_run_hop_records[0]["gen_ids"] == []


def test_text_sender_task_and_suffix(tiny_model):
    pipe = make_text(tiny_model, agent0_task="count", agent0_system_suffix=na.SENDER_SYSTEM_SUFFIXES["caps"])
    pipe.run(BLOB)
    first = pipe.tokenizer.seen[0]
    assert na.SENDER_TASKS["count"] in first and "UPPERCASE" in first and "who?" not in first
    assert all("UPPERCASE" not in text for text in pipe.tokenizer.seen[1:])


def test_text_depth_roles(tiny_model):
    pipe = make_text(tiny_model, n_agents=5)
    pipe.config.system_prompts = na.chain_prompts(pipe.config.system_prompts, 4)
    res = pipe.run(BLOB)
    assert len(res.hop_texts) == 4
    assert "Verifier's response" in pipe.tokenizer.seen[3] and "Reasoner's response" in pipe.tokenizer.seen[1]


def test_band_wrong_mixes_donor_layers_into_real(tiny_model):
    pipe = make_pipe(tiny_model, band_layers=(1,), band_op="wrong", causal_audit_mode="length_matched")
    real = tuple((torch.zeros(1, 2, 10, 4), torch.zeros(1, 2, 10, 4)) for _ in range(2))
    donor = tuple((torch.ones(1, 2, 9, 4), torch.ones(1, 2, 9, 4)) for _ in range(2))
    pipe.last_run_audit_logs = []
    mixed = pipe._apply_band(donor, real, agent_idx=1)
    assert mixed[0][0].sum() == 0 and mixed[1][0].shape[2] == 10
    assert mixed[1][0][:, :, :9].min() == 1 and mixed[1][0][:, :, 9:].sum() == 0
    assert pipe.last_run_audit_logs[-1]["donor_len"] == 9


def test_kivi_nopass_chain_config_builds(tiny_model):
    from lakv.evaluator import Evaluator
    from lakv.protocol import resolve_switches
    ev = Evaluator(tiny_model, StubTok(), device="cpu", switches=resolve_switches("v2", {"d4_wording": "b1_explicit", "b1": False}))
    pipe, _ = ev._build_pipeline("B_int4_kivi_nopass", None, dataset="musique", greedy=True)
    assert pipe.config.compression_mode == "uniform_int4_kivi_k_channel" and not pipe.config.receiver_sees_passages
