"""X4 delegation arms (docs/plans/THESIS_DECISION_DEC7.md): real_prefix (splice the sub-call's whole cache) and
real_bare@text (the answer as bare tokens, framed like the splice). CPU only, tiny random model, scripted root."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_delegation_v2 import PASSAGES, make_session, script_root  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from harness.delegation_arms import DelegationArm, delegation_arm  # noqa: E402
from lakv.rlm_repl_kv import RLMKVSession  # noqa: E402


def test_x4_arms_exist_in_v2_only():
    assert delegation_arm("real_prefix", "cache", "delegation_v2") == DelegationArm("kv", "none", splice_prefix=True)
    assert delegation_arm("real_bare", "text", "delegation_v2") == DelegationArm("text", "none", text_bare=True)
    with pytest.raises(NotImplementedError):
        delegation_arm("real_prefix", "cache", "delegation")
    with pytest.raises(NotImplementedError):
        delegation_arm("real_bare", "text", "delegation")
    assert not delegation_arm("real_prefix", "cache", "delegation_v2").needs_donor_pool


def test_make_plan_names_the_x4_arms_apart_from_the_real_arms():
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "delegation_v2",
            "prompt_template": "v2_neutral_c", "max_new_tokens": 448, "few_shot": 0}
    prefix = make_plan(dict(base, relay="cache", arm="real_prefix"))
    bare = make_plan(dict(base, relay="text", arm="real_bare"))
    real = make_plan(dict(base, relay="cache", arm="real"))
    assert prefix.config_name == "delegation_v2_cache_real_prefix" and prefix.delegation.splice_prefix
    assert bare.config_name == "delegation_v2_text_real_bare" and bare.delegation.text_bare
    assert len({prefix.config_name, bare.config_name, real.config_name}) == 3


def test_session_refuses_the_options_outside_their_channel():
    with pytest.raises(ValueError, match="splice_prefix"):
        make_session(return_channel="text", splice_prefix=True)
    with pytest.raises(ValueError, match="splice_prefix"):
        make_session(causal_audit_mode="zeroed", splice_prefix=True)
    with pytest.raises(ValueError, match="text_bare"):
        make_session(text_bare=True)


def spliced_from(monkeypatch, **options):
    """answer_only_from of every splice of one scripted session."""
    seen = []
    original = RLMKVSession.splice_child_kv

    def spy(root_kv, child_kv, rope_theta, answer_only_from=0, pre_sliced_start=None):
        seen.append(answer_only_from)
        return original(root_kv, child_kv, rope_theta, answer_only_from=answer_only_from,
                        pre_sliced_start=pre_sliced_start)

    monkeypatch.setattr(RLMKVSession, "splice_child_kv", staticmethod(spy))
    script_root(monkeypatch)
    make_session(record_trace=True, cue_variant="none", fix_d10=True, **options).run("Where?", PASSAGES)
    return seen


def test_real_prefix_splices_the_whole_child_cache_and_real_splices_the_answer_region(monkeypatch):
    assert spliced_from(monkeypatch) and all(start > 0 for start in spliced_from(monkeypatch))
    assert spliced_from(monkeypatch, splice_prefix=True) == [0]


def test_text_bare_appends_only_the_answer_then_the_turn_marker(monkeypatch):
    script_root(monkeypatch)
    result = make_session(return_channel="text", text_bare=True, record_trace=True).run("Where?", PASSAGES)
    kinds = [entry["kind"] for entry in result.trace]
    i = kinds.index("child_call")
    assert kinds[i + 1:i + 3] == ["appended_text", "turn_marker"]
    appended = result.trace[i + 1]["text"]
    assert appended == result.child_texts[0] and "[stdout]" not in appended


def test_plain_text_arm_still_uses_the_stdout_label(monkeypatch):
    script_root(monkeypatch)
    result = make_session(return_channel="text", record_trace=True).run("Where?", PASSAGES)
    texts = [entry["text"] for entry in result.trace if entry["kind"] == "appended_text"]
    assert any(t.startswith("[stdout]") for t in texts)


# N5a: real_context splices the sub-call's prompt region (instructions, gold passages, query) without its answer.

def test_real_context_arm_exists_in_v2_only():
    assert delegation_arm("real_context", "cache", "delegation_v2") == DelegationArm("kv", "none", splice_context=True)
    with pytest.raises(NotImplementedError):
        delegation_arm("real_context", "cache", "delegation")
    with pytest.raises(ValueError, match="splice_context"):
        make_session(return_channel="text", splice_context=True)
    with pytest.raises(ValueError, match="splice_context"):
        make_session(splice_prefix=True, splice_context=True)


def test_real_context_splices_exactly_the_child_prompt_region(monkeypatch):
    seen = []
    original = RLMKVSession.splice_child_kv

    def spy(root_kv, child_kv, rope_theta, answer_only_from=0, pre_sliced_start=None):
        seen.append((RLMKVSession._cache_len(child_kv), answer_only_from))
        return original(root_kv, child_kv, rope_theta, answer_only_from=answer_only_from,
                        pre_sliced_start=pre_sliced_start)

    lens = []
    original_child = RLMKVSession._run_child

    def child_spy(self, *a, **k):
        out = original_child(self, *a, **k)
        lens.append(out[2])   # prompt_len
        return out

    monkeypatch.setattr(RLMKVSession, "splice_child_kv", staticmethod(spy))
    monkeypatch.setattr(RLMKVSession, "_run_child", child_spy)
    script_root(monkeypatch)
    make_session(record_trace=True, cue_variant="none", fix_d10=True, splice_context=True).run("Where?", PASSAGES)
    assert seen and lens
    assert [length for length, _ in seen] == lens[:len(seen)]
    assert all(start == 0 for _, start in seen)
