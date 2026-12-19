"""CPU tests for lakv/novelty_arms.py and its plan / pipeline hooks (RESULTS_LOG R-096 to R-099)."""
import pytest
import torch

from lakv import novelty_arms as na
from harness.condition_plan import make_plan


def kv(layers=6, length=20, heads=2, dim=4, fill=None):
    out = []
    for i in range(layers):
        k = torch.randn(1, heads, length, dim) if fill is None else torch.full((1, heads, length, dim), float(fill + i))
        out.append((k, k.clone() + 1))
    return tuple(out)


def test_swap_question_keeps_context():
    blob = "Context:\nA. x\nB. y\n\nQuestion: who?"
    out = na.swap_question(blob, "count")
    assert out.startswith("Context:\nA. x\nB. y\n\nQuestion: ")
    assert "who?" not in out and na.SENDER_TASKS["count"] in out


def test_swap_question_errors():
    with pytest.raises(ValueError):
        na.swap_question("no marker", "count")
    with pytest.raises(ValueError):
        na.swap_question("a\n\nQuestion: b", "nope")


def test_caps_and_marker_detectors():
    assert na.follows_conflict("caps", "THE ANSWER IS PARIS")
    assert not na.follows_conflict("caps", "The answer is Paris")
    assert not na.follows_conflict("caps", "42")           # too few letters
    assert na.follows_conflict("marker", f"{na.ROLE_MARKER} Paris")
    assert not na.follows_conflict("marker", "Paris")
    with pytest.raises(ValueError):
        na.follows_conflict("x", "a")


@pytest.mark.parametrize("n,expect", [(28, (9, 10, 9)), (32, (11, 10, 11)), (36, (12, 12, 12))])
def test_bands_partition(n, expect):
    sizes = tuple(len(na.band_layers(n, b)) for b in na.BAND_NAMES)
    assert sizes == expect
    assert sorted(sum((na.band_layers(n, b) for b in na.BAND_NAMES), [])) == list(range(n))


def test_patch_band_only_band_changes_and_fits_length():
    real, other = kv(fill=0), kv(length=18, fill=100)
    mixed = na.patch_band(real, other, [2, 3])
    assert mixed[0][0] is real[0][0] and torch.equal(mixed[5][0], real[5][0])
    assert mixed[2][0].shape[2] == 20
    assert torch.equal(mixed[2][0][:, :, :18], other[2][0]) and mixed[2][0][:, :, 18:].abs().sum() == 0
    longer = na.patch_band(real, kv(length=23, fill=100), [1])
    assert longer[1][0].shape[2] == 20


def test_patch_band_validates():
    with pytest.raises(ValueError):
        na.patch_band(kv(layers=4), kv(layers=5), [0])
    with pytest.raises(ValueError):
        na.patch_band(kv(layers=4), kv(layers=4), [9])


def test_zero_tail_in_band():
    real = kv(fill=1)
    out = na.zero_tail_in_band(real, [1, 2], 10)
    assert out[1][0][:, :, 18:].abs().sum() == 0 and out[1][0][:, :, :18].abs().sum() > 0
    assert torch.equal(out[0][0], real[0][0]) and torch.equal(out[3][1], real[3][1])
    assert real[1][0][:, :, 18:].abs().sum() > 0   # input untouched


def test_chain_prompts():
    base = ["R", "V", "F"]
    assert na.chain_prompts(base, 2) == base
    assert na.chain_prompts(base, 4) == ["R", "V", "V", "V", "F"]
    with pytest.raises(ValueError):
        na.chain_prompts(base, 5)
    assert [na.role_name(i, 5) for i in range(5)] == ["Reasoner", "Verifier", "Verifier", "Verifier", "Finalizer"]
    assert [na.role_name(i, 3) for i in range(3)] == ["Reasoner", "Verifier", "Finalizer"]


BASE = dict(model="qwen25", dataset="hotpotqa", layout="chain", relay="cache", arm="real",
            prompt_template="v2_neutral_c", max_new_tokens=512)


def plan(**kw):
    return make_plan({**BASE, **kw})


def test_plan_default_unchanged():
    p = plan()
    assert p.pipe_overrides == () and p.depth == 2 and p.config_name == "A_nopass"


def test_plan_sender_keys():
    p = plan(sender_tokens=0, sender_task="count", sender_system="caps")
    names = dict(p.pipe_overrides)
    assert names["agent0_max_new_tokens"] == 0 and names["agent0_task"] == "count"
    assert names["agent0_system_suffix"] == na.SENDER_SYSTEM_SUFFIXES["caps"]
    t = plan(relay="text", sender_tokens=8)
    assert t.config_name == "text_agent_nopass" and dict(t.pipe_overrides) == {"agent0_max_new_tokens": 8}


def test_plan_band():
    w = plan(band="middle", band_op="wrong")
    assert w.config_name == "A_nopass_audit_length_matched" and w.needs_donor_pool
    z = plan(band="top", band_op="zero10")
    assert z.config_name == "A_nopass" and not z.needs_donor_pool
    with pytest.raises(NotImplementedError):
        plan(band="top", band_op="zero10", relay="text")
    with pytest.raises(ValueError):
        plan(band="top")


def test_plan_depth_and_compression():
    p = plan(dataset="musique", depth=4, compression="kivi4")
    assert p.depth == 4 and p.config_name == "B_int4_kivi_nopass"
    with pytest.raises(ValueError):
        plan(depth=5)
    with pytest.raises(NotImplementedError):
        plan(compression="kivi4", arm="none")


def test_plan_rejects_novelty_on_other_layouts():
    with pytest.raises(NotImplementedError):
        plan(layout="fanin", sender_tokens=8)
    with pytest.raises(NotImplementedError):
        plan(dataset="gsm8k", sender_task="count")
    with pytest.raises(ValueError):
        plan(sender_tokens=-1)
