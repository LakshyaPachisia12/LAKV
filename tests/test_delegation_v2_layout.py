"""Delegation v2 layout (docs/rlm_v2_plan.md): scripted root turns on the tiny CPU model, plan and matrix checks."""

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import rlm_scripted  # noqa: E402
from rlm_scripted import PASSAGES, QUESTION, scripted_session  # noqa: E402
from harness import delegation_runner  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from lakv.rlm_repl_kv import LLM_QUERY_NUDGE, RLM_V2_SYSTEM_PROMPT, root_system_prompt  # noqa: E402

ASK = "```python\nx = llm_query('what')\n```"
FINAL = "```python\nfinal_answer('Beta')\n```"
IDLE = "```python\nprint(1)\n```"
GOLD = [PASSAGES[1]]


def run(script, monkeypatch, delegation_v2=True, **run_kwargs):
    monkeypatch.setattr(rlm_scripted, "SCRIPT", script)
    session, appended = scripted_session(delegation_v2=delegation_v2, record_trace=True)
    kwargs = {"gold_passages": GOLD} if delegation_v2 else {}
    return session.run(QUESTION, PASSAGES, **kwargs), appended


def test_no_confirmation_turn_in_v2_but_still_in_the_old_layout(monkeypatch):
    _, appended = run([ASK, FINAL], monkeypatch, delegation_v2=True)
    assert not any(text.startswith("Before finalizing") for text in appended)
    _, appended = run([ASK, FINAL, FINAL], monkeypatch, delegation_v2=False)
    assert any(text.startswith("Before finalizing") for text in appended)


def test_nudge_after_the_third_turn_without_llm_query(monkeypatch):
    result, appended = run([IDLE, IDLE, IDLE, ASK, FINAL], monkeypatch)
    assert result.nudged_llm_query and result.llm_query_calls == 1 and result.answer == "Beta"
    assert appended.count(LLM_QUERY_NUDGE) == 1


def test_no_nudge_when_llm_query_comes_early(monkeypatch):
    result, appended = run([ASK, IDLE, IDLE, IDLE, FINAL], monkeypatch)
    assert not result.nudged_llm_query and LLM_QUERY_NUDGE not in appended


def test_answer_without_llm_query_is_undone_once(monkeypatch):
    result, appended = run([FINAL, ASK, FINAL], monkeypatch)
    assert result.nudged_llm_query and result.llm_query_calls == 1
    assert appended.count(LLM_QUERY_NUDGE) == 1


def test_a_root_that_never_calls_llm_query_is_reported_with_zero_calls(monkeypatch):
    result, _ = run([FINAL, FINAL], monkeypatch)
    assert result.nudged_llm_query and result.llm_query_calls == 0   # nudged once, then answered anyway


def test_sub_agent_reads_the_gold_passages_and_the_root_does_not(monkeypatch):
    result, _ = run([ASK, FINAL], monkeypatch)
    child = [entry for entry in result.trace if entry["kind"] == "child_call"][0]
    root = [entry for entry in result.trace if entry["kind"] == "root_prompt"][0]
    assert GOLD[0] in child["prompt"] and PASSAGES[0] not in child["prompt"]
    assert GOLD[0] not in root["text"] and PASSAGES[0] not in root["text"]
    assert RLM_V2_SYSTEM_PROMPT in root["text"]


def test_v2_needs_gold_passages_and_the_old_layout_refuses_them(monkeypatch):
    monkeypatch.setattr(rlm_scripted, "SCRIPT", [ASK, FINAL])
    session, _ = scripted_session(delegation_v2=True)
    with pytest.raises(ValueError):
        session.run(QUESTION, PASSAGES)
    old, _ = scripted_session()
    with pytest.raises(ValueError):
        old.run(QUESTION, PASSAGES, gold_passages=GOLD)


def test_v2_root_prompt_differs_from_the_old_one():
    assert root_system_prompt("b1_explicit", False) != root_system_prompt("b1_explicit", True)
    assert RLM_V2_SYSTEM_PROMPT in root_system_prompt(None, True)


def test_gold_passages_helper_keeps_passage_order():
    passages = ["[A] a.", "[B] b.", "[C] c."]
    assert delegation_runner.gold_passages(passages, ["C", "A"]) == ["[A] a.", "[C] c."]
    with pytest.raises(ValueError):
        delegation_runner.gold_passages(passages, ["Z"])


def params(arm, layout="delegation_v2", relay="cache"):
    return {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": layout, "relay": relay, "arm": arm,
            "prompt_template": "v2_neutral_c", "max_new_tokens": 448}


def test_plan_has_no_random_arm_in_v2_but_keeps_it_in_the_old_layout():
    assert make_plan(params("real")).config_name == "delegation_v2_cache_real"
    assert make_plan(params("real", relay="text")).config_name == "delegation_v2_text_real"
    with pytest.raises(NotImplementedError):
        make_plan(params("random"))
    assert make_plan(params("random", layout="delegation")).config_name == "delegation_cache_random"
    assert delegation_runner.MAX_TURNS == 10 and delegation_runner.MAX_TURNS_V2 == 20


def test_matrix_cells():
    cells = {cell["id"]: cell for cell in yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text())["cells"]}
    for cell_id, model in (("deleg2_qwen25_hotpot", "qwen25"), ("deleg2_mistral_hotpot", "mistral")):
        cell = cells[cell_id]
        assert cell["layout"] == "delegation_v2" and cell["n"] == 100 and cell["model"] == model
        assert cell["arms"] == ["real", "real@text", "none", "wrong", "zeroed"]
    assert cells["deleg2_mistral_hotpot"]["optional"] and not cells["deleg2_qwen25_hotpot"].get("optional")
    assert cells["deleg_qwen25_hotpot"]["layout"] == "delegation"
