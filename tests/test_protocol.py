"""lakv/protocol.py: switch resolution, command-line flags and the token-sequence helpers."""

import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lakv.protocol import (  # noqa: E402
    V2_BUNDLE,
    ProtocolSwitches,
    add_protocol_arguments,
    relay_tail,
    relayed_turn_ids,
    resolve_switches,
    strip_leading_bos,
    switch_names,
    switches_from_args,
)

STOP = 9
EOS_IDS = [9, 8]


def parse(argv):
    parser = argparse.ArgumentParser()
    add_protocol_arguments(parser)
    return parser.parse_args(argv)


def test_every_switch_is_off_by_default():
    assert ProtocolSwitches().enabled() == []


def test_protocol_v1_is_everything_off():
    assert resolve_switches("v1", {}) == ProtocolSwitches()


def test_protocol_v2_turns_on_the_bundle():
    assert resolve_switches("v2", {}).as_dict()["fix_d3"] is True


def test_a_single_switch_can_be_turned_off_under_v2():
    assert resolve_switches("v2", {"fix_d3": False}).fix_d3 is False


def test_a_single_switch_can_be_turned_on_under_v1():
    assert resolve_switches("v1", {"fix_d3": True}).fix_d3 is True


def test_an_unset_override_does_not_change_the_bundle():
    assert resolve_switches("v2", {"fix_d3": None}).fix_d3 is True


def test_unknown_protocol_and_unknown_switch_are_refused():
    with pytest.raises(ValueError):
        resolve_switches("v3", {})
    with pytest.raises(ValueError):
        resolve_switches("v1", {"fix_d99": True})


def test_the_bundle_only_names_real_switches():
    assert set(V2_BUNDLE) <= set(switch_names())


def test_command_line_default_is_v1_with_nothing_on():
    assert switches_from_args(parse([])) == ProtocolSwitches()


def test_command_line_fix_d3_flag_and_negation():
    assert switches_from_args(parse(["--fix_d3"])).fix_d3 is True
    assert switches_from_args(parse(["--protocol", "v2", "--no-fix_d3"])).fix_d3 is False
    assert switches_from_args(parse(["--protocol", "v2"])).fix_d3 is True


def test_enabled_lists_only_switches_that_are_on():
    assert ProtocolSwitches(fix_d3=True).enabled() == ["fix_d3"]


# ── token-sequence helpers ──────────────────────────────────────────────────

def test_relay_tail_after_a_natural_stop_is_the_stop_token():
    assert relay_tail([5, 6, 9], EOS_IDS, STOP) == ([9], False)


def test_relay_tail_after_a_cap_is_the_last_token_then_the_stop_token():
    assert relay_tail([5, 6, 7], EOS_IDS, STOP) == ([7, STOP], True)


def test_relay_tail_when_the_first_token_was_the_stop_is_just_the_stop_token():
    assert relay_tail([], EOS_IDS, STOP) == ([STOP], False)


def test_relay_tail_accepts_any_stop_id_in_the_set():
    assert relay_tail([5, 8], EOS_IDS, STOP) == ([8], False)


def test_relayed_turn_ids_for_a_natural_stop():
    assert relayed_turn_ids([1, 2], [5, 6, 9], EOS_IDS, STOP) == [1, 2, 5, 6, 9]


def test_relayed_turn_ids_for_a_capped_turn_adds_one_stop_token():
    assert relayed_turn_ids([1, 2], [5, 6, 7], EOS_IDS, STOP) == [1, 2, 5, 6, 7, STOP]


def test_relayed_turn_ids_for_an_empty_generation():
    assert relayed_turn_ids([1, 2], [], EOS_IDS, STOP) == [1, 2, STOP]


def test_strip_leading_bos_only_removes_a_leading_bos():
    assert strip_leading_bos([1, 4, 1, 5], 1) == [4, 1, 5]
    assert strip_leading_bos([4, 1], 1) == [4, 1]
    assert strip_leading_bos([], 1) == []


def test_strip_leading_bos_without_a_bos_id_changes_nothing():
    assert strip_leading_bos([1, 2], None) == [1, 2]


# ── D1 and D4 switches, and the v2 bundle ───────────────────────────────────

def test_the_v2_bundle_is_every_implemented_decision():
    assert V2_BUNDLE == {"fix_d3": True, "fix_d1_hop0": True, "fix_d1_receivers": True, "fix_d4": True,
                         "fix_d2": True, "fix_d11": True, "report_d9": True, "fix_d7": True, "fix_d10": True, "rlm_cue": "none"}
    assert resolve_switches("v2", {}).enabled() == list(V2_BUNDLE)


def test_rlm_cue_is_a_switch_only_when_it_is_not_legacy():
    assert ProtocolSwitches().enabled() == []
    assert ProtocolSwitches(rlm_cue="none").enabled() == ["rlm_cue"]
    assert ProtocolSwitches(rlm_cue="neutral").enabled() == ["rlm_cue"]
    assert ProtocolSwitches(rlm_cue="legacy").enabled() == []


def test_rlm_cue_values_are_checked_and_chosen_on_the_command_line():
    with pytest.raises(ValueError, match="rlm_cue"):
        resolve_switches("v1", {"rlm_cue": "loud"})
    assert switches_from_args(parse(["--rlm_cue", "neutral"])).rlm_cue == "neutral"
    assert switches_from_args(parse(["--protocol", "v2"])).rlm_cue == "none"
    assert switches_from_args(parse(["--protocol", "v2", "--rlm_cue", "legacy"])).rlm_cue == "legacy"
    assert switches_from_args(parse([])).rlm_cue == "legacy"


def test_describe_switches_shows_the_value_of_rlm_cue():
    from lakv.protocol import describe_switches

    assert describe_switches(ProtocolSwitches(fix_d3=True, rlm_cue="neutral")) == (
        "protocol switches on: fix_d3, rlm_cue=neutral")


def test_each_new_switch_can_be_turned_on_alone_under_v1():
    for name in ("fix_d1_hop0", "fix_d1_receivers", "fix_d4", "fix_d2", "fix_d11", "report_d9"):
        assert resolve_switches("v1", {name: True}).enabled() == [name]
    assert resolve_switches("v1", {"rlm_cue": "none"}).enabled() == ["rlm_cue"]


def test_each_new_switch_can_be_turned_off_under_v2():
    for name in V2_BUNDLE:
        off = "legacy" if name == "rlm_cue" else False
        enabled = resolve_switches("v2", {name: off}).enabled()
        assert name not in enabled and len(enabled) == len(V2_BUNDLE) - 1


def test_command_line_flags_for_d1_and_d4():
    assert switches_from_args(parse(["--fix_d1_hop0"])).enabled() == ["fix_d1_hop0"]
    assert switches_from_args(parse(["--fix_d1_receivers"])).enabled() == ["fix_d1_receivers"]
    assert switches_from_args(parse(["--fix_d4"])).enabled() == ["fix_d4"]


def test_the_singular_spelling_of_the_receivers_flag_is_accepted():
    assert switches_from_args(parse(["--fix_d1_receiver"])).fix_d1_receivers is True


def test_command_line_v2_with_one_switch_off():
    args = parse(["--protocol", "v2", "--no-fix_d1_hop0", "--no-fix_d4"])
    expected = [name for name in V2_BUNDLE if name not in ("fix_d1_hop0", "fix_d4")]
    assert switches_from_args(args).enabled() == expected
