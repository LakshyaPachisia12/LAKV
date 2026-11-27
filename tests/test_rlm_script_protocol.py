"""scripts/rlm_repl_kv_check.py: --protocol, --rlm_cue, D10 and the saved file, on a tiny random-weight model (CPU).

The model loader and the dataset are replaced; the script's import-time determinism flags are undone after each test.
With no protocol option the saved transcripts.json must be exactly what it was before these options existed."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer  # noqa: E402
from harness.arm_parity import STOP_STEP, force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402


@pytest.fixture
def script(monkeypatch):
    """The RLM script as a module, with the model loader and dataset replaced and torch's global flags restored."""
    saved_flags = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
                   torch.backends.cudnn.benchmark)
    spec = importlib.util.spec_from_file_location("rlm_check_under_test", ROOT / "scripts" / "rlm_repl_kv_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def tiny_loader(model_name, device="cuda"):
        model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
        force_stop_at_step(model, STOP_IDS["qwen"][0], STOP_STEP)
        return model, TemplateTokenizer("qwen")

    data = [{"question": "Where does Beta live?", "answer": "city", "passages": ["[A] Alpha.", "[B] Beta lives in a city."]}
            for _ in range(8)]
    monkeypatch.setattr(module, "load_model", tiny_loader)
    monkeypatch.setattr(module, "load_hotpotqa_structured", lambda split="validation", n=None: data[:n])
    built = []
    real_session = module.RLMKVSession

    class RecordingSession(real_session):
        def __init__(self, *args, **kwargs):
            built.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(module, "RLMKVSession", RecordingSession)
    module.sessions_built = built
    yield module
    torch.use_deterministic_algorithms(saved_flags[0])
    torch.backends.cudnn.deterministic = saved_flags[1]
    torch.backends.cudnn.benchmark = saved_flags[2]


def run_script(module, monkeypatch, tmp_path, *extra):
    argv = ["rlm_repl_kv_check.py", "--n", "2", "--channels", "kv", "text", "--max_turns", "2", "--device", "cpu",
            "--output_dir", str(tmp_path / "out"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    (run_dir,) = list((tmp_path / "out").glob("run_*"))
    return json.loads((run_dir / "transcripts.json").read_text(encoding="utf-8"))


def args_of(module, *extra):
    parser_args = ["--n", "2"] + list(extra)
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--no_kv_decision_cue", action="store_true")
    from lakv.protocol import add_protocol_arguments

    add_protocol_arguments(parser)
    return parser.parse_args(parser_args)


# ── the pure helpers ────────────────────────────────────────────────────────

def test_cue_variant_for_is_none_for_legacy_and_the_variant_otherwise(script):
    assert script.cue_variant_for(args_of(script), ProtocolSwitches()) is None
    assert script.cue_variant_for(args_of(script), ProtocolSwitches(rlm_cue="none")) == "none"
    assert script.cue_variant_for(args_of(script), ProtocolSwitches(rlm_cue="neutral")) == "neutral"


def test_the_neutral_cue_and_no_kv_decision_cue_conflict(script):
    with pytest.raises(ValueError, match="conflicts"):
        script.cue_variant_for(args_of(script, "--no_kv_decision_cue"), ProtocolSwitches(rlm_cue="neutral"))
    assert script.cue_variant_for(args_of(script, "--no_kv_decision_cue"), ProtocolSwitches(rlm_cue="none")) == "none"


def test_session_options_carry_the_cue_and_d10(script):
    assert script.session_options(args_of(script), ProtocolSwitches()) == {
        "kv_decision_cue": True, "cue_variant": None, "fix_d10": False}
    assert script.session_options(args_of(script, "--no_kv_decision_cue"), ProtocolSwitches()) == {
        "kv_decision_cue": False, "cue_variant": None, "fix_d10": False}
    assert script.session_options(args_of(script), ProtocolSwitches(fix_d10=True, rlm_cue="neutral")) == {
        "kv_decision_cue": True, "cue_variant": "neutral", "fix_d10": True}


def test_protocol_given_is_false_only_when_nothing_was_asked_for(script):
    assert script.protocol_given(args_of(script), ProtocolSwitches()) is False
    assert script.protocol_given(args_of(script, "--protocol", "v2"), ProtocolSwitches()) is True
    assert script.protocol_given(args_of(script, "--rlm_cue", "legacy"), ProtocolSwitches()) is True
    assert script.protocol_given(args_of(script), ProtocolSwitches(fix_d10=True)) is True


def test_timeout_stats_counts_sessions_that_ran_out_of_turns_among_the_scored_ones(script):
    records = [{"hit_max_turns": True}, {"hit_max_turns": False}, {"hit_max_turns": True},
               {"skipped": True, "hit_max_turns": True}]
    assert script.timeout_stats(records) == {"n_timeouts": 2, "timeout_rate": 2 / 3}
    assert script.timeout_stats([]) == {"n_timeouts": 0, "timeout_rate": 0.0}


def test_saved_args_are_the_old_ones_without_protocol_options_and_gain_the_switches_with_them(script):
    namespace = SimpleNamespace(model_name="m", n=2, device="cuda", protocol="v1", rlm_cue=None, fix_d3=None,
                                fix_d1_hop0=None, fix_d1_receivers=None, fix_d4=None, fix_d2=None, fix_d11=None,
                                report_d9=None, fix_d7=None, fix_d10=None)
    assert script.saved_args(namespace, ProtocolSwitches()) == {"model_name": "m", "n": 2}
    on = script.saved_args(namespace, ProtocolSwitches(fix_d10=True))
    assert on["protocol_switches"]["fix_d10"] is True and on["model_name"] == "m"
    cpu = SimpleNamespace(**{**vars(namespace), "device": "cpu"})
    assert script.saved_args(cpu, ProtocolSwitches())["device"] == "cpu"


# ── the whole script on the tiny model ──────────────────────────────────────

def test_without_protocol_options_the_saved_file_has_no_new_keys(script, monkeypatch, tmp_path):
    saved = run_script(script, monkeypatch, tmp_path)
    assert set(saved) == {"args", "summary", "records", "length_matched_pool_timing"}
    for name in ["protocol", "rlm_cue", "fix_d3", "fix_d10", "protocol_switches"]:
        assert name not in saved["args"], name
    assert set(saved["summary"]["kv"]) == {"n_correct", "n", "mean_f1", "confidence"}
    assert script.sessions_built[0]["cue_variant"] is None and script.sessions_built[0]["fix_d10"] is False
    assert script.sessions_built[0]["kv_decision_cue"] is True and script.sessions_built[0]["device"] == "cpu"


def test_protocol_v2_runs_the_sessions_with_the_cue_off_and_d10_on_and_saves_timeouts_and_the_d6_flag(
        script, monkeypatch, tmp_path):
    saved = run_script(script, monkeypatch, tmp_path, "--protocol", "v2")
    assert all(options["cue_variant"] == "none" and options["fix_d10"] is True for options in script.sessions_built)
    assert saved["args"]["protocol_switches"]["rlm_cue"] == "none" and saved["cue_variant"] == "none"
    for channel in ("kv", "text"):
        entry = saved["summary"][channel]
        assert entry["n_timeouts"] == sum(1 for r in saved["records"][channel] if r["hit_max_turns"])
        assert entry["timeout_rate"] == entry["n_timeouts"] / 2
    assert saved["flags"]["text_channel"].startswith("D6")


def test_rlm_cue_alone_sets_the_variant_and_records_timeouts(script, monkeypatch, tmp_path):
    saved = run_script(script, monkeypatch, tmp_path, "--rlm_cue", "neutral")
    assert all(options["cue_variant"] == "neutral" and options["fix_d10"] is False for options in script.sessions_built)
    assert saved["cue_variant"] == "neutral" and "timeout_rate" in saved["summary"]["kv"]


def test_naming_the_legacy_cue_runs_the_old_behaviour_and_still_records_timeouts(script, monkeypatch, tmp_path):
    saved = run_script(script, monkeypatch, tmp_path, "--rlm_cue", "legacy")
    assert all(options["cue_variant"] is None for options in script.sessions_built)
    assert saved["cue_variant"] == "legacy" and "timeout_rate" in saved["summary"]["kv"]


def test_the_neutral_cue_with_no_kv_decision_cue_is_refused(script, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="conflicts"):
        run_script(script, monkeypatch, tmp_path, "--rlm_cue", "neutral", "--no_kv_decision_cue")


def test_the_switch_list_is_printed_first(script, monkeypatch, tmp_path, capsys):
    run_script(script, monkeypatch, tmp_path, "--protocol", "v2")
    assert "protocol switches on:" in capsys.readouterr().out
