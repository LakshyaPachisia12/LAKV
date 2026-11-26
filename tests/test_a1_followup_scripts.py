"""CPU tests for the A1 follow-up scripts' own functions (fake models, no weights)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── a1_cache_equals_text: flags exist, defaults unchanged ───────────────────

def test_a1_flags_and_defaults(monkeypatch):
    a1 = _load("a1_cache_equals_text")
    monkeypatch.setattr(sys, "argv", ["a1"])
    args = a1.parse_args()
    assert args.model == "Qwen/Qwen2.5-7B-Instruct"
    assert args.dtype == "bfloat16"
    assert args.n == 50
    assert args.repetition_penalty == 1.0
    assert args.dry_run is False
    monkeypatch.setattr(sys, "argv", ["a1", "--model", "Qwen/Qwen2.5-3B-Instruct", "--dtype", "float32"])
    args = a1.parse_args()
    assert (args.model, args.dtype) == ("Qwen/Qwen2.5-3B-Instruct", "float32")


# ── a1_followup_analysis ────────────────────────────────────────────────────

def test_splice_distance_and_prompt_tokens():
    fa = _load("a1_followup_analysis")
    assert fa.splice_distance(95, 126) == 221
    assert fa.splice_distance(95, None) is None
    fake_tok = lambda text, add_special_tokens=False: {"input_ids": text.split()}
    assert fa.count_prompt_tokens(fake_tok, "a b c") == 3


def test_short_escapes_pipes_and_truncates():
    fa = _load("a1_followup_analysis")
    assert fa.short("a|b\nc") == "a\\|b c"
    assert fa.short("x" * 100, limit=10) == "x" * 10 + "..."


def test_followup_render_mentions_rules_and_lists():
    fa = _load("a1_followup_analysis")
    summary = {"verdict": {"passed": False, "failures": ["answer agreement"], "n_questions": 50,
                           "n_same_parsed_answer": 46, "n_continuity_problems": 0, "n_length_problems": 0,
                           "n_questions_low_top1": 0, "n_questions_high_kl": 0},
               "top1_agreement": {}}
    divs = [{"idx": 13, "same_parsed_answer": False, "cache_answer": "No", "text_answer": "Yes",
             "cache_correct": 1, "text_correct": 0, "intermediate_first_divergence": [None, 126]}]
    text = fa.render("run", summary, [13], [13], False, divs, {13: 221}, [])
    assert "added after the first gate result" in text
    assert "Parsed answer differs (1): [13]" in text
    assert "| 13 | True | No | Yes | 1 | 0 | 126 | 221 |" in text
    assert "**No.**" in text
    assert "at distances [221]" in text


# ── a1_divergence_margins ───────────────────────────────────────────────────

def test_near_tie_verdict():
    dm = _load("a1_divergence_margins")
    reports = [{"hop": 1, "text_margin": 0.1}, {"hop": 1, "text_margin": 0.3}, {"hop": 2, "text_margin": 0.2},
               {"hop": 1, "text_margin": 0.4}, {"hop": 1, "text_margin": 2.0}, {"hop": None}]
    verdict = dm.near_tie_verdict(reports)
    assert verdict["n_diverging"] == 5
    assert verdict["n_near_tie"] == 4
    assert verdict["fraction"] == pytest.approx(0.8)
    assert verdict["near_tie_flip"] is True
    reports[0]["text_margin"] = 0.9
    assert dm.near_tie_verdict(reports)["near_tie_flip"] is False


def test_near_tie_verdict_no_divergence():
    dm = _load("a1_divergence_margins")
    verdict = dm.near_tie_verdict([{"hop": None}])
    assert verdict["fraction"] is None
    assert verdict["near_tie_flip"] is False


def test_divergence_defaults():
    dm = _load("a1_divergence_margins")
    args = dm.parse_args([])
    assert args.indices == [13, 19, 22, 23, 30, 43, 44]
    assert args.repetition_penalty == 1.0


class FakeSpy:
    def __init__(self):
        self.events = []

    def start(self, label):
        self.events.append(("start", label))

    def stop(self):
        self.events.append(("stop",))


def test_hop_labeler_labels_each_hop():
    dm = _load("a1_divergence_margins")
    pipe = SimpleNamespace(_generate_intermediate_with_hidden=lambda *a, **k: "mid",
                           _generate=lambda *a, **k: "final")
    spy = FakeSpy()
    labeler = dm.HopLabeler(pipe, spy, "cache")
    labeler.install()
    assert pipe._generate_intermediate_with_hidden(1) == "mid"
    assert pipe._generate_intermediate_with_hidden(2) == "mid"
    assert pipe._generate(3) == "final"
    starts = [e[1] for e in spy.events if e[0] == "start"]
    assert starts == ["cache_hop0", "cache_hop1", "cache_hop2"]
    labeler.reset()
    assert labeler.hop == 0


def test_text_chain_steps_builds_stream():
    dm = _load("a1_divergence_margins")
    seen_inputs = []

    def generate(input_ids, max_new_tokens, **kwargs):
        seen_inputs.append(input_ids[0].tolist())
        return torch.cat([input_ids, torch.tensor([[7, 8]])], dim=1)

    pipe = SimpleNamespace(
        config=SimpleNamespace(n_agents=2, final_max_new_tokens=5, intermediate_max_new_tokens=5,
                               generation_kwargs={}),
        device="cpu", model=SimpleNamespace(generate=generate),
        _agent_input_ids=lambda q, k: torch.tensor([[100 + k]]))
    spy = FakeSpy()
    ids = dm.text_chain_steps(pipe, spy, "q")
    assert ids == [[7, 8], [7, 8]]
    # hop 1 sees hop 0's prompt + all generated tokens but the last, then its own prompt
    assert seen_inputs[1] == [100, 7, 101]
    assert [e[1] for e in spy.events if e[0] == "start"] == ["text_hop0", "text_hop1"]


# ── a1_noise_floor ──────────────────────────────────────────────────────────

def test_noise_floor_verdict():
    nf = _load("a1_noise_floor")
    v = nf.noise_floor_verdict(gate_same=46, gate_n=50, text_same=48, text_n=50)
    assert v["comparable"] and v["gap_questions"] == 2 and v["at_noise_floor"] is True
    assert nf.noise_floor_verdict(46, 50, 49, 50)["at_noise_floor"] is False
    assert nf.noise_floor_verdict(46, 50, 46, 40)["comparable"] is False


def test_read_gate(tmp_path):
    nf = _load("a1_noise_floor")
    (tmp_path / "summary.json").write_text(json.dumps({"verdict": {"n_same_parsed_answer": 46, "n_questions": 50}}))
    assert nf.read_gate(tmp_path) == {"same": 46, "n": 50}


def test_set_attention_checks_result():
    nf = _load("a1_noise_floor")
    model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    model.set_attn_implementation = lambda name: setattr(model.config, "_attn_implementation", name)
    nf.set_attention(model, "eager")
    assert model.config._attn_implementation == "eager"
    broken = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"),
                             set_attn_implementation=lambda name: None)
    with pytest.raises(RuntimeError):
        nf.set_attention(broken, "eager")


def test_compare_hops_switches_attention():
    nf = _load("a1_noise_floor")
    model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
    model.set_attn_implementation = lambda name: setattr(model.config, "_attn_implementation", name)

    def logits_from_text(m, stream, token_ids, device):
        return torch.eye(len(token_ids), 4) * 5.0, None

    fake_a1 = SimpleNamespace(logits_and_cache_from_text=logits_from_text, DECISIVE_MARGIN_LOGITS=1.0)
    hops = [{"prompt_ids": [1], "gen_ids": [2, 3], "n_gen_in_cache": 1},
            {"prompt_ids": [4], "gen_ids": [5], "n_gen_in_cache": 0}]
    comps = nf.compare_hops(fake_a1, model, hops, "cpu")
    assert len(comps) == 1 and comps[0]["hop"] == 1
    assert comps[0]["logits"]["top1_agree"] == 1.0
    assert model.config._attn_implementation == "sdpa"


def test_noise_floor_defaults_match_a1():
    nf = _load("a1_noise_floor")
    args = nf.parse_args([])
    assert args.n == 50 and args.repetition_penalty == 1.0 and args.model == "Qwen/Qwen2.5-7B-Instruct"
