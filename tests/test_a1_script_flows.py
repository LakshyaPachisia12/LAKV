"""CPU tests for flows in the A1 scripts that had no tests (scripts are not edited, only imported).

Covered here:
  - scripts/a1_divergence_margins.py: run_question (no divergence, top positions, a diverging text arm)
    and dry_run;
  - the step recorder keeping the stop-token step (fp32 and bf16) and recorded ids == generated ids
    (the CPU check cited in logs/A1_FOLLOWUP2.md);
  - torch.topk vs torch.argmax on an exact tie on CPU (same id; says nothing about CUDA);
  - dry_run of scripts/a1_noise_floor.py, scripts/a1_cache_equals_text.py, scripts/eot_token_test.py,
    and dry_run_pipelines of scripts/rep_penalty_rerun.py.

A tiny random Qwen2 model and a character-level fake tokenizer are used, so nothing is downloaded.
"""

import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from harness.a1_divergence import StepLogitSpy, chosen_ids  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402

EOS_IDS = [257, 258]
VOCAB = 300


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"flows_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    """Character-level tokenizer. Ids >= 256 are special (stop tokens)."""

    eos_token_id = EOS_IDS[0]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        text = ""
        for message in messages:
            text += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        return text + "<|im_start|>assistant\n"

    def _ids(self, text):
        return [ord(c) if ord(c) < 256 else 63 for c in text]

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = self._ids(text)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids])}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        pieces = []
        for token_id in ids:
            if token_id < 256:
                pieces.append(chr(token_id))
            elif not skip_special_tokens:
                pieces.append(f"<{token_id}>")
        return "".join(pieces)


def tiny_model(dtype, stop_step=None, seed=0):
    """Tiny random Qwen2. If stop_step is set, the stop token wins at that decode step of every hop."""
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                         rope_theta=1e6, tie_word_embeddings=True, eos_token_id=EOS_IDS,
                         bos_token_id=EOS_IDS[1], pad_token_id=EOS_IDS[1])
    model = Qwen2ForCausalLM(config).eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(30.0)
    model = model.to(dtype)
    model.generation_config.eos_token_id = EOS_IDS
    model.generation_config.pad_token_id = EOS_IDS[1]
    if stop_step is not None:
        force_stop_at_step(model, stop_step)
    return model


def force_stop_at_step(model, stop_step):
    """Wrap model.forward: prefill or prime = decode step 0, each 1-token forward = the next step."""
    state = {"step": 0}
    original = model.forward

    def biased(*args, **kwargs):
        out = original(*args, **kwargs)
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids.shape[1] > 1:
            state["step"] = 0
        else:
            state["step"] += 1
        if state["step"] == stop_step:
            out.logits[:, -1, EOS_IDS[0]] += 1000.0
        return out

    model.forward = biased


QUESTION = "Context:\n[A] Alpha is a thing.\n\n[B] Gamma lives in Paris.\n\nQuestion: Where does Gamma live?"
SAMPLE = {"question": QUESTION, "answer": "Paris"}


def build_flow(dtype=torch.float32, stop_step=None, budget=24):
    a1 = load_script("a1_cache_equals_text")
    dm = load_script("a1_divergence_margins")
    model = tiny_model(dtype, stop_step)
    tokenizer = FakeTokenizer()
    pipe, _kind = Evaluator(model, tokenizer, device="cpu")._build_pipeline(
        "A_nopass", None, dataset="hotpotqa", greedy=True)
    pipe.config.generation_kwargs = dict(pipe.config.generation_kwargs, do_sample=False, repetition_penalty=1.0)
    pipe.config.intermediate_max_new_tokens = budget
    pipe.config.final_max_new_tokens = budget
    recorder = a1.HopRecorder(pipe)
    recorder.install()
    spy = StepLogitSpy(model)
    spy.install()
    labeler = dm.HopLabeler(pipe, spy, "cache")
    labeler.install()
    return SimpleNamespace(a1=a1, dm=dm, model=model, tok=tokenizer, pipe=pipe, recorder=recorder,
                           spy=spy, labeler=labeler)


# ── the step recorder and the stop token ────────────────────────────────────

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_recorder_keeps_stop_token_step_and_matches_generated_ids(dtype):
    flow = build_flow(dtype=dtype, stop_step=6)
    row = flow.dm.run_question(flow.a1, flow.pipe, flow.recorder, flow.labeler, flow.spy, 0, SAMPLE, 0, "cpu")
    for hop in range(3):
        steps = flow.spy.steps[f"cache_hop{hop}"]
        assert len(steps) == 7
        assert steps[-1]["top1_id"] == EOS_IDS[0]
    for hop in range(2):
        generated = list(flow.recorder.hops[hop]["gen_ids"])
        assert chosen_ids(flow.spy.steps[f"cache_hop{hop}"]) == generated
        assert generated[-1] == EOS_IDS[0]
    for hop in range(3):
        assert len(flow.spy.steps[f"text_hop{hop}"]) == 7
    assert row["chosen_vs_generated_mismatches"] == 0
    assert row["hop"] is None


def test_topk_and_argmax_agree_on_an_exact_bf16_tie_on_cpu():
    logits = torch.zeros(1, 50, dtype=torch.bfloat16)
    logits[0, 40] = 8.0
    logits[0, 7] = 8.0
    assert int(logits.argmax(-1)) == torch.topk(logits[0].float(), 2).indices[0].item() == 7


# ── run_question ────────────────────────────────────────────────────────────

def test_run_question_without_divergence_has_no_top_positions():
    flow = build_flow(stop_step=6)
    row = flow.dm.run_question(flow.a1, flow.pipe, flow.recorder, flow.labeler, flow.spy, 5, SAMPLE, 0, "cpu")
    assert row["idx"] == 5
    assert row["hop"] is None and row["index"] is None
    assert "top_positions" not in row


def test_run_question_with_top_positions():
    flow = build_flow(stop_step=6)
    row = flow.dm.run_question(flow.a1, flow.pipe, flow.recorder, flow.labeler, flow.spy, 0, SAMPLE, 3, "cpu")
    positions = row["top_positions"]
    assert 1 <= len(positions) <= 3
    diffs = [item["max_abs_diff"] for item in positions]
    assert diffs == sorted(diffs, reverse=True)
    for item in positions:
        assert item["hop"] in (1, 2)
        assert item["distance_from_splice"] == item["position"]
        assert "input_token" in item


def test_run_question_reports_a_diverging_text_arm(monkeypatch):
    flow = build_flow(stop_step=6)

    def fake_text_chain_steps(pipe, spy, question):
        generated = []
        for hop in range(3):
            steps = copy.deepcopy(flow.spy.steps[f"cache_hop{hop}"])
            if hop == 1:
                steps[3] = {"top1_id": 99, "top2_id": 100, "top1": 5.0, "top2": 1.0}
            spy.steps[f"text_hop{hop}"] = steps
            generated.append(chosen_ids(steps))
        return generated

    monkeypatch.setattr(flow.dm, "text_chain_steps", fake_text_chain_steps)
    row = flow.dm.run_question(flow.a1, flow.pipe, flow.recorder, flow.labeler, flow.spy, 2, SAMPLE, 0, "cpu")
    assert (row["hop"], row["index"]) == (1, 3)
    assert row["text_margin"] == pytest.approx(4.0)
    assert row["text_top1_id"] == 99
    assert row["text_top1_token"] == "c"
    cache_step_3 = flow.spy.steps["cache_hop1"][3]
    assert row["cache_margin"] == pytest.approx(cache_step_3["top1"] - cache_step_3["top2"])
    assert row["cache_top1_id"] == cache_step_3["top1_id"]


# ── dry runs (fake tokenizer, config and dataset; no downloads) ─────────────

def fake_samples(n):
    return [{"question": f"Context:\n[A] Passage number {i}.\n\nQuestion: What is item {i}?", "answer": f"a{i}"}
            for i in range(n)]


@pytest.fixture
def patched_loading(monkeypatch):
    import run
    import transformers

    tokenizer = FakeTokenizer()
    config = SimpleNamespace(num_hidden_layers=4, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                             intermediate_size=64, vocab_size=VOCAB, tie_word_embeddings=True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: config)
    monkeypatch.setattr(transformers.GenerationConfig, "from_pretrained",
                        lambda *a, **k: SimpleNamespace(eos_token_id=EOS_IDS))
    monkeypatch.setattr(run, "load_dataset_samples", lambda dataset, split, n=None, **k: fake_samples(n))
    return SimpleNamespace(tokenizer=tokenizer)


def test_divergence_margins_dry_run(patched_loading, capsys):
    dm = load_script("a1_divergence_margins")
    dm.dry_run(dm.parse_args(["--indices", "1", "3"]))
    out = capsys.readouterr().out
    assert "indices: [1, 3]" in out
    assert "rule 4: near-tie flip if 80% of diverging questions" in out
    assert "--- idx 1: prompt tokens per agent" in out
    assert "--- idx 3: prompt tokens per agent" in out
    assert "What is item 3?" in out


def test_noise_floor_dry_run(patched_loading, capsys):
    nf = load_script("a1_noise_floor")
    nf.dry_run(nf.parse_args([]))
    out = capsys.readouterr().out
    assert "attention implementations: ('sdpa', 'eager')" in out
    assert "rule 3: at noise floor if" in out
    assert "===== question 0" in out and "===== question 2" in out


def test_a1_dry_run(patched_loading, capsys, monkeypatch):
    a1 = load_script("a1_cache_equals_text")
    monkeypatch.setattr(sys, "argv", ["a1", "--n", "3", "--dtype", "float32"])
    a1.dry_run(a1.parse_args())
    out = capsys.readouterr().out
    assert "dtype float32" in out
    assert "frozen pass rule:" in out and "'min_answer_agreement': 0.95" in out
    assert "peak memory estimate (GB, arithmetic):" in out
    assert "===== question 0" in out


def test_eot_dry_run(patched_loading, capsys):
    eot = load_script("eot_token_test")
    eot.dry_run(eot.parse_args([]))
    out = capsys.readouterr().out
    assert "end-of-turn token ids: [257, 258]" in out
    assert "as_is:" in out and "eot_kept:" in out


def test_rep_penalty_dry_run_pipelines(patched_loading):
    rp = load_script("rep_penalty_rerun")
    pipes = rp.dry_run_pipelines("any-model", "hotpotqa", ["real", "none", "wrong"])
    assert list(pipes) == ["real", "none", "wrong"]
    for pipe in pipes.values():
        assert pipe.config.receiver_sees_passages is False
        assert pipe.config.n_agents == 3
