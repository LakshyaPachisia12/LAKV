"""scripts/a1_noise_floor.py: rule 3 only against a gate of the same model, --fix_d3 (the D3 stream), and the refusal in
scripts/a1_cache_equals_text_v2.py of a noise floor made on another stream. Tiny random model on CPU, fp32; the model
loader and the dataset are replaced, nothing is downloaded."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name + "_under_test", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nf = load_script("a1_noise_floor")
v2 = load_script("a1_cache_equals_text_v2")
GATE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def write_gate(directory, model=GATE_MODEL, same=46, n=50):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps({"verdict": {"n_same_parsed_answer": same,
                                                                    "n_questions": n}}), encoding="utf-8")
    if model is not None:
        (directory / "meta.json").write_text(json.dumps({"model": model}), encoding="utf-8")
    return directory


# ── rule 3 ──────────────────────────────────────────────────────────────────

def test_rule3_compares_with_a_gate_of_the_same_model(tmp_path):
    gate = write_gate(tmp_path / "gate")
    result = nf.rule3_result(GATE_MODEL, False, gate, text_same=48, text_n=50)
    assert result == nf.noise_floor_verdict(46, 50, 48, 50)
    assert result["comparable"] is True and "skipped" not in result


def test_rule3_is_skipped_for_another_models_gate_and_says_so(tmp_path):
    gate = write_gate(tmp_path / "gate")
    result = nf.rule3_result("mistralai/Mistral-7B-Instruct-v0.3", False, gate, 48, 50)
    assert result["comparable"] is False and result["skipped"] is True
    assert GATE_MODEL in result["reason"] and "mistralai/Mistral-7B-Instruct-v0.3" in result["reason"]


def test_rule3_is_skipped_when_the_gate_does_not_name_its_model(tmp_path):
    gate = write_gate(tmp_path / "gate", model=None)
    result = nf.rule3_result(GATE_MODEL, False, gate, 48, 50)
    assert result["skipped"] is True and "unknown model" in result["reason"]


def test_rule3_is_skipped_on_the_d3_stream_even_for_the_same_model(tmp_path):
    gate = write_gate(tmp_path / "gate")
    result = nf.rule3_result(GATE_MODEL, True, gate, 48, 50)
    assert result["skipped"] is True and "old stream" in result["reason"]


def test_gate_model_reads_the_saved_gate():
    saved = ROOT / "logs" / "a1_20261126_103113"
    if not (saved / "meta.json").exists():
        pytest.skip("the saved gate is not in this checkout")
    assert nf.gate_model(saved) == GATE_MODEL
    assert nf.rule3_result(GATE_MODEL, False, saved, 48, 50)["comparable"] is True
    assert nf.rule3_result("mistralai/Mistral-7B-Instruct-v0.3", False, saved, 48, 50)["skipped"] is True


def test_the_defaults_are_unchanged_and_fix_d3_is_off():
    args = nf.parse_args([])
    assert args.fix_d3 is False and args.model == GATE_MODEL and args.gate_run_dir == "logs/a1_20261126_103113"
    assert nf.parse_args(["--fix_d3"]).fix_d3 is True


def test_meta_args_leave_fix_d3_out_unless_it_is_on():
    assert "fix_d3" not in nf.meta_args(nf.parse_args([]))
    assert nf.meta_args(nf.parse_args(["--fix_d3"]))["fix_d3"] is True


# ── the D3 stream on a tiny Mistral-style model ─────────────────────────────

def tiny_pipe(style="mistral"):
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    force_stop_at_step(model, STOP_IDS[style][0], 6)
    tokenizer = TemplateTokenizer(style)
    pipe, _ = Evaluator(model, tokenizer, device="cpu", switches=ProtocolSwitches(fix_d3=True))._build_pipeline(
        "A_nopass", None, dataset="hotpotqa", greedy=True)
    return model, tokenizer, pipe


def test_the_d3_text_chain_has_one_bos_and_the_old_chain_has_one_per_turn():
    import a1_cache_equals_text as a1

    _model, tokenizer, pipe = tiny_pipe("mistral")
    text_chain, _stream = nf.d3_stream_functions(pipe)
    bos = tokenizer.bos_token_id
    d3_hops = text_chain(pipe, fake_question(0), None)
    old_hops = a1.run_text_chain(pipe, fake_question(0), None)
    assert [hop["prompt_ids"][0] == bos for hop in d3_hops] == [True, False, False]
    assert [hop["prompt_ids"][0] == bos for hop in old_hops] == [True, True, True]


def test_the_d3_stream_ends_each_relayed_turn_with_its_stop_token_and_the_old_stream_does_not():
    import a1_cache_equals_text as a1

    _model, tokenizer, pipe = tiny_pipe("mistral")
    text_chain, d3_stream = nf.d3_stream_functions(pipe)
    stop = tokenizer.eos_token_id
    d3_hops = text_chain(pipe, fake_question(0), None)
    old_hops = a1.run_text_chain(pipe, fake_question(0), None)
    assert d3_stream(d3_hops, 1)[-1] == stop
    assert nf.old_stream(old_hops, 1)[-1] != stop
    assert old_hops[0]["gen_ids"][-1] == stop


def test_compare_hops_on_the_d3_stream_agrees_between_sdpa_and_eager_in_fp32():
    import a1_cache_equals_text as a1

    model, _tokenizer, pipe = tiny_pipe("mistral")
    text_chain, d3_stream = nf.d3_stream_functions(pipe)
    hops = text_chain(pipe, fake_question(0), None)
    comparisons = nf.compare_hops(a1, model, hops, "cpu", d3_stream)
    assert [c["hop"] for c in comparisons] == [1, 2]
    assert all(c["logits"]["top1_agree"] == 1.0 for c in comparisons)
    assert model.config._attn_implementation == "sdpa"


# ── whole script on the tiny model ──────────────────────────────────────────

@pytest.fixture
def tiny_script_env(monkeypatch, tmp_path):
    import a1_cache_equals_text as a1
    import run

    def tiny_loader(model_name, device, dtype):
        model = make_tiny_model(VOCAB, STOP_IDS["mistral"])
        force_stop_at_step(model, STOP_IDS["mistral"][0], 6)
        return model, TemplateTokenizer("mistral")

    monkeypatch.setattr(a1, "load_model_with_dtype", tiny_loader)
    monkeypatch.setattr(run, "load_dataset_samples",
                        lambda dataset, split, n=None, **k: [{"question": fake_question(i), "answer": "Paris"}
                                                             for i in range(n)])
    return tmp_path


def run_noise_floor(env_dir, *extra, name="out"):
    out = env_dir / name
    nf.main(["--model", "tiny/mistral", "--dtype", "float32", "--n", "2", "--device", "cpu",
             "--output_dir", str(out), *extra])
    (run_dir,) = list(out.iterdir())
    return run_dir


def test_a_default_run_has_no_stream_key_and_skips_rule_3_for_another_model(tiny_script_env):
    run_dir = run_noise_floor(tiny_script_env)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert "stream" not in summary
    assert "fix_d3" not in summary["meta"]["args"]
    assert summary["rule3"]["skipped"] is True and "tiny/mistral" in summary["rule3"]["reason"]
    assert summary["parsed_answer_agreement"]["n"] == 2


def test_a_fix_d3_run_is_marked_as_the_d3_stream_and_skips_the_old_stream_gate(tiny_script_env):
    run_dir = run_noise_floor(tiny_script_env, "--fix_d3")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stream"] == "d3" and summary["meta"]["args"]["fix_d3"] is True
    assert summary["rule3"]["skipped"] is True
    rows = [json.loads(line) for line in (run_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and [c["hop"] for c in rows[0]["hop_comparisons"]] == [1, 2]


def test_the_v2_script_accepts_a_d3_noise_floor_and_refuses_the_default_one_from_the_same_script(tiny_script_env):
    d3_dir = run_noise_floor(tiny_script_env, "--fix_d3", name="d3")
    old_dir = run_noise_floor(tiny_script_env, name="old")
    assert v2.read_noise_floor(str(d3_dir), "tiny/mistral")["stream"] == "d3"
    with pytest.raises(SystemExit, match="old stream"):
        v2.read_noise_floor(str(old_dir), "tiny/mistral")


def test_the_v2_script_refuses_a_noise_floor_without_the_d3_stream_marker(tmp_path):
    summary = {"parsed_answer_agreement": {"n": 50, "same": 46}, "meta": {"args": {"model": "m"}}}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(SystemExit, match="old stream"):
        v2.read_noise_floor(str(tmp_path), "m")


def test_the_v2_script_refuses_a_noise_floor_made_for_another_model():
    summary = {"stream": "d3", "meta": {"args": {"model": "other"}}}
    with pytest.raises(SystemExit, match="measured for other"):
        v2.check_noise_floor_summary(summary, "m", "x")
    v2.check_noise_floor_summary({"stream": "d3", "meta": {"args": {"model": "m"}}}, "m", "x")
    v2.check_noise_floor_summary({"stream": "d3"}, "m", "x")


def test_the_v2_script_accepts_no_noise_floor_at_all():
    assert v2.read_noise_floor(None, "m") is None


def test_the_saved_old_stream_noise_floor_is_refused():
    saved = ROOT / "logs" / "a1_noise_floor_20261126_111245"
    if not (saved / "summary.json").exists():
        pytest.skip("the saved noise floor is not in this checkout")
    with pytest.raises(SystemExit, match="old stream"):
        v2.read_noise_floor(str(saved), GATE_MODEL)
