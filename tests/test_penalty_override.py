"""run.py --repetition_penalty (lakv/penalty_override.py): no GPU, no model."""

import argparse
import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lakv.evaluator import PRESETS  # noqa: E402
from lakv.penalty_override import apply_repetition_penalty, chain_base_name, check_penalty_configs  # noqa: E402


@pytest.fixture
def presets():
    return {"A": copy.deepcopy(PRESETS["A"]), "D": copy.deepcopy(PRESETS["D"])}


@pytest.mark.parametrize("cfg_name, expected", [
    ("A", "A"), ("A_nopass", "A"), ("A_nopass_audit_length_matched", "A"), ("A_nopass_text", "A"),
    ("A_nopass_text_audit_length_matched", "A"), ("A_nopass_audit_filler_a", "A"),
    ("D", "D"), ("B_int8", "B_int8"), ("text_agent_nopass", "text_agent"), ("single_agent", "single_agent"),
])
def test_chain_base_name(cfg_name, expected):
    assert chain_base_name(cfg_name) == expected


def test_no_value_changes_nothing(presets):
    before = dict(presets["A"].generation_kwargs)
    assert apply_repetition_penalty(presets, None) is False
    assert presets["A"].generation_kwargs == before


def test_a_value_is_set_on_the_chain_preset_only(presets):
    d_before = dict(presets["D"].generation_kwargs)
    assert apply_repetition_penalty(presets, 1.0) is True
    assert presets["A"].generation_kwargs["repetition_penalty"] == 1.0
    assert presets["D"].generation_kwargs == d_before


def test_other_generation_settings_are_kept(presets):
    before = dict(presets["A"].generation_kwargs)
    apply_repetition_penalty(presets, 1.2)
    after = dict(presets["A"].generation_kwargs)
    before.pop("repetition_penalty", None)
    after.pop("repetition_penalty", None)
    assert before == after


def test_the_copy_in_the_fixture_is_not_the_real_preset(presets):
    apply_repetition_penalty(presets, 1.0)
    assert presets["A"] is not PRESETS["A"]
    assert PRESETS["A"].generation_kwargs.get("repetition_penalty") != 1.0


@pytest.mark.parametrize("value", [0, -1.0])
def test_a_non_positive_value_is_refused(presets, value):
    with pytest.raises(ValueError):
        apply_repetition_penalty(presets, value)


def test_chain_configs_pass_the_check():
    check_penalty_configs(["A_nopass", "A_nopass_audit_length_matched", "A_nopass_text"], 1.0)


def test_other_presets_are_refused_when_a_value_is_set():
    with pytest.raises(ValueError, match="text_agent_nopass"):
        check_penalty_configs(["A_nopass", "text_agent_nopass"], 1.0)


def test_other_presets_are_fine_without_a_value():
    check_penalty_configs(["D", "B_int8", "text_agent_nopass"], None)


def test_run_py_has_the_flag_with_default_none():
    import run

    parser = argparse.ArgumentParser()
    run.add_penalty_argument(parser)
    assert parser.parse_args([]).repetition_penalty is None
    assert parser.parse_args(["--repetition_penalty", "1.0"]).repetition_penalty == 1.0


def test_apply_penalty_from_args_sets_the_real_preset_and_checks_the_configs(monkeypatch):
    import run

    monkeypatch.setitem(PRESETS, "A", copy.deepcopy(PRESETS["A"]))
    args = argparse.Namespace(repetition_penalty=1.0, configs=["A_nopass"])
    run.apply_penalty_from_args(args)
    assert PRESETS["A"].generation_kwargs["repetition_penalty"] == 1.0
    with pytest.raises(ValueError):
        run.apply_penalty_from_args(argparse.Namespace(repetition_penalty=1.0, configs=["D"]))


def test_apply_penalty_from_args_without_the_flag_does_nothing(monkeypatch):
    import run

    monkeypatch.setitem(PRESETS, "A", copy.deepcopy(PRESETS["A"]))
    before = dict(PRESETS["A"].generation_kwargs)
    run.apply_penalty_from_args(argparse.Namespace(repetition_penalty=None, configs=["D"]))
    assert PRESETS["A"].generation_kwargs == before


def test_apply_penalty_from_args_accepts_a_namespace_without_the_flag():
    import run

    run.apply_penalty_from_args(argparse.Namespace())
