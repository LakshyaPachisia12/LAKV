"""CPU-only tests for the KT synthetic knowledge base (kt/facts_lib.py, kt/make_facts.py)."""

import random

from kt.facts_lib import ATTR_VALUES, ATTRS, CITY_COUNTRY, first_match, make_names
from kt.make_facts import build


def test_no_value_is_substring_of_another_within_an_attribute():
    # first_match relies on this; e.g. "Biology" vs "Marine Biology" would be ambiguous
    for a, vals in ATTR_VALUES.items():
        assert len(vals) == len(set(vals)), a
        for v in vals:
            for w in vals:
                if v != w:
                    assert v.lower() not in w.lower(), (a, v, w)


def test_every_city_has_a_country():
    assert set(ATTR_VALUES["birth_city"]) == set(CITY_COUNTRY)


def test_names_unique_and_deterministic():
    a = make_names(500, random.Random(1))
    b = make_names(500, random.Random(1))
    assert a == b and len(set(a)) == 500


def test_build_splits_alt_and_content():
    d = build(n_people=40, n_late=10, n_bios=3, seed=0)
    people = d["people"]
    splits = [p["split"] for p in people]
    assert splits.count("qa_train") == 20 and splits.count("qa_eval") == 20
    assert splits.count("late") == 10
    for p in people:
        for a in ATTRS:
            assert p["attrs"][a] in ATTR_VALUES[a]
            assert p["attrs_alt"][a] != p["attrs"][a]
        for bio in p["bios"]:
            assert p["name"] in bio
            assert all(p["attrs"][a] in bio for a in ATTRS)
        for bio in p["bios_alt"]:
            assert all(p["attrs_alt"][a] in bio for a in ATTRS)
        assert len(p["qa"]) == 4 * 3
        assert all(qa["a"] == p["attrs"][qa["attr"]] for qa in p["qa"])


def test_build_is_deterministic():
    assert build(20, 5, 2, seed=3) == build(20, 5, 2, seed=3)


def test_first_match_picks_earliest_value():
    cities = ATTR_VALUES["birth_city"]
    assert first_match("She was born in Lyon, France.", cities) == "Lyon"
    assert first_match("Either Oslo or Lyon.", cities) == "Oslo"
    assert first_match("I don't know.", cities) is None
    # whole-word only: 'Cork' must not match inside 'corkscrew'
    assert first_match("a corkscrew", cities) is None
    assert first_match("Kuala Lumpur, Malaysia", cities) == "Kuala Lumpur"
