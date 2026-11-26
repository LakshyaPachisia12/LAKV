"""CPU tests for harness/a1_divergence.py (fake models, no weights)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.a1_divergence import (  # noqa: E402
    StepLogitSpy,
    agreement_counts,
    chosen_ids,
    divergence_report,
    first_divergent_hop,
    keep_largest,
    step_margin,
    top_position_diffs,
)


class FakeModel:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def forward(self, input_ids=None, **kwargs):
        logits = torch.tensor(self.rows[self.calls]).reshape(1, 1, -1)
        self.calls += 1
        return SimpleNamespace(logits=logits)


def test_spy_records_top2_only_while_labelled():
    model = FakeModel([[0.0, 3.0, 1.0], [5.0, 0.0, 4.5], [1.0, 2.0, 3.0]])
    spy = StepLogitSpy(model)
    spy.install()
    spy.start("cache_hop1")
    model.forward(input_ids=None)
    model.forward(input_ids=None)
    spy.stop()
    model.forward(input_ids=None)
    steps = spy.steps["cache_hop1"]
    assert len(steps) == 2
    assert steps[0]["top1_id"] == 1 and steps[0]["top2_id"] == 2
    assert step_margin(steps[1]) == pytest.approx(0.5)
    spy.uninstall()
    assert model.forward == spy.original_forward


def test_chosen_ids():
    steps = [{"top1_id": 4}, {"top1_id": 7}]
    assert chosen_ids(steps) == [4, 7]


def test_first_divergent_hop():
    assert first_divergent_hop([[1, 2], [3, 4, 5]], [[1, 2], [3, 9, 5]]) == (1, 1)
    assert first_divergent_hop([[1, 2]], [[1, 2]]) == (None, None)
    assert first_divergent_hop([[1, 2], [3]], [[1, 2], [3, 4]]) == (1, 1)


def _steps(*margins):
    return [{"top1": m, "top2": 0.0, "top1_id": i, "top2_id": i + 100} for i, m in enumerate(margins)]


def test_divergence_report():
    report = divergence_report(1, 2, [_steps(1), _steps(1, 1, 0.3)], [_steps(1), _steps(1, 1, 0.2)])
    assert report["cache_margin"] == pytest.approx(0.3)
    assert report["text_margin"] == pytest.approx(0.2)
    assert report["cache_top1_id"] == 2


def test_divergence_report_none_and_short():
    assert divergence_report(None, None, [], []) == {"hop": None, "index": None}
    report = divergence_report(0, 3, [_steps(1, 1)], [_steps(1, 1, 1, 0.4)])
    assert report["cache_margin"] is None
    assert report["text_margin"] == pytest.approx(0.4)


def test_top_position_diffs():
    text = torch.zeros(4, 3)
    cache = text.clone()
    cache[2, 1] = 2.0
    cache[0, 0] = 0.5
    out = top_position_diffs(cache, text, token_ids=[0, 1, 1, 2], idx=7, hop=1, k=2)
    assert [o["position"] for o in out] == [2, 0]
    assert out[0]["distance_from_splice"] == 2
    assert out[0]["next_token_id"] == 2
    assert out[0]["next_token_prob_text"] == pytest.approx(1 / 3)
    last = top_position_diffs(cache, text, token_ids=[0, 1, 1, 2], idx=7, hop=1, k=4)
    assert any(o["position"] == 3 and o["next_token_id"] is None for o in last)


def test_keep_largest():
    items = [{"max_abs_diff": 1.0}, {"max_abs_diff": 3.0}, {"max_abs_diff": 2.0}]
    assert [i["max_abs_diff"] for i in keep_largest(items, 2)] == [3.0, 2.0]


def test_agreement_counts():
    assert agreement_counts({0: "a", 1: "b", 2: "c"}, {0: "a", 1: "x", 5: "c"}) == {"n": 2, "same": 1}
