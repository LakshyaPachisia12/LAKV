"""scripts/export_prompts.py: every function, on the real configs/matrix.yaml and on small fakes. No model, no network."""
import os
import sys

import pytest
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import export_prompts as ep  # noqa: E402
from harness.condition_plan import TEMPLATE_WORDINGS  # noqa: E402
from lakv.pipeline import neutral_prompt_set  # noqa: E402


def real_matrix():
    with open(os.path.join(ROOT, "configs", "matrix.yaml")) as f:
        return yaml.safe_load(f)


class FakeTokenizer:
    """Imitates the parts of a Hugging Face tokenizer that the exporter reads."""
    bos_token = "<s>"
    eos_token = "</s>"
    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        text = "".join(f"[{m['role']}]{m['content']}" for m in messages)
        return text + ("[assistant]<think>" if enable_thinking else "[assistant]")


# ── grouping ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_group_cells_merges_arms_of_cells_that_share_layout_dataset_and_b1():
    matrix = {"cells": [
        {"id": "a", "layout": "chain", "dataset": "hotpotqa", "arms": ["real", "none"]},
        {"id": "b", "layout": "chain", "dataset": "hotpotqa", "arms": ["none", "wrong"]},
        {"id": "c", "layout": "chain", "dataset": "hotpotqa", "arms": ["real@text"], "overrides": {"content_matched": True}},
    ]}
    groups = ep.group_cells(matrix)
    assert groups[("chain", "hotpotqa", False)] == ["real", "none", "wrong"]
    assert groups[("chain", "hotpotqa", True)] == ["real@text"]


def test_real_matrix_groups():
    groups = ep.group_cells(real_matrix())
    assert ("chain", "hotpotqa", False) in groups and ("chain", "hotpotqa", True) in groups
    assert ("fanin", "hotpotqa", False) in groups and ("delegation", "hotpotqa", False) in groups
    assert ("chain", "longctx", False) in groups and ("chain", "gsm8k", False) in groups


def test_models_in():
    assert "Qwen/Qwen2.5-7B-Instruct" in ep.models_in(real_matrix())


# ── prompts ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_question_blob_for_each_dataset():
    assert ep.question_blob_for("hotpotqa").startswith("Context:\n[THE 10 PASSAGES]\n\nQuestion: [QUESTION]")
    assert ep.question_blob_for("2wiki") == ep.question_blob_for("hotpotqa")
    assert ep.question_blob_for("gsm8k") == "[QUESTION]"
    quality = ep.question_blob_for("longctx")
    assert "[THE ARTICLE]" in quality and "A. [OPTION A]" in quality and "D. [OPTION D]" in quality


def test_chain_system_prompts_come_from_the_code():
    agents = ep.system_prompts("chain", "hotpotqa", "b1")
    assert [name for name, _ in agents] == ["Reasoner", "Verifier", "Finalizer"]
    assert [prompt for _, prompt in agents] == neutral_prompt_set("hotpotqa", "b1")


def test_system_prompts_per_layout():
    fanin = ep.system_prompts("fanin", "hotpotqa", "b1")
    assert [name for name, _ in fanin] == ["Child 0", "Child 1", "Aggregator"]
    assert fanin[0][1] == fanin[1][1]
    assert "may or may not include findings" in fanin[2][1]
    delegation = ep.system_prompts("delegation", "hotpotqa", "b1")
    assert [name for name, _ in delegation] == ["Root", "Sub-call"]
    assert "After a sub-call, its answer may or may not reach you" in delegation[0][1]
    with pytest.raises(ValueError):
        ep.system_prompts("star", "hotpotqa", "b1")


def test_the_two_templates_give_different_receiver_prompts():
    b = ep.system_prompts("chain", "hotpotqa", TEMPLATE_WORDINGS["v2_neutral_b"])
    c = ep.system_prompts("chain", "hotpotqa", TEMPLATE_WORDINGS["v2_neutral_c"])
    assert b[0] == c[0] and b[1] != c[1] and b[2] != c[2]


def test_chain_users_cache_channel_hides_the_passages_from_receivers():
    users = dict(ep.chain_users("hotpotqa", "cache"))
    assert "[THE 10 PASSAGES]" in users["Reasoner"]
    assert users["Verifier"] == "Question: [QUESTION]"
    assert users["Finalizer"] == "Question: [QUESTION]"


def test_chain_users_gsm8k_receivers_see_the_whole_question():
    users = dict(ep.chain_users("gsm8k", "cache"))
    assert users["Verifier"] == "[QUESTION]"


def test_chain_users_longctx_receivers_see_question_and_options_not_the_article():
    users = dict(ep.chain_users("longctx", "cache"))
    assert "[THE ARTICLE]" in users["Reasoner"]
    assert "[THE ARTICLE]" not in users["Verifier"]
    assert "A. [OPTION A]" in users["Verifier"]


def test_chain_users_text_channel_writes_the_previous_text_in():
    users = dict(ep.chain_users("hotpotqa", "text"))
    assert "Reasoner's response:\n[THE PREVIOUS AGENT'S TEXT]" in users["Verifier"]
    assert "Verifier's response:" in users["Finalizer"]
    assert "[THE 10 PASSAGES]" not in users["Verifier"]


def test_fanin_and_delegation_users():
    cache = dict(ep.fanin_users("cache"))
    assert cache["Aggregator"] == "Question: [QUESTION]"
    assert cache["Child 0"].startswith("Passages:\n")
    text = dict(ep.fanin_users("text"))
    assert "Sub-agent 0: " in text["Aggregator"] and "Sub-agent 1: " in text["Aggregator"]
    deleg = dict(ep.delegation_users())
    assert deleg["Root"].startswith("Question: [QUESTION]")


def test_users_for_dispatches_on_layout():
    assert ep.users_for("chain", "hotpotqa", "cache") == ep.chain_users("hotpotqa", "cache")
    assert ep.users_for("fanin", "hotpotqa", "cache") == ep.fanin_users("cache")
    assert ep.users_for("delegation", "hotpotqa", "cache") == ep.delegation_users()


def test_channel_of():
    assert ep.channel_of("real", False) == "cache"
    assert ep.channel_of("real@text", False) == "text"
    assert ep.channel_of("real@text", True) == "cache"   # the B1 text stream keeps the cache arms' user message


def test_every_arm_of_the_real_matrix_has_relay_text_and_a_facts_key():
    for (layout, dataset, content_matched), arms in ep.group_cells(real_matrix()).items():
        for arm in arms:
            assert ep.relay_text(layout, dataset, arm, content_matched)
            assert ep.FACTS_KEY[arm] in ep.ARM_FACTS


def test_relay_text_examples():
    assert "dropped" in ep.relay_text("chain", "hotpotqa", "none", False)
    assert "decoded text is written" in ep.relay_text("chain", "hotpotqa", "real@text", False)
    assert "a donor question's earlier stream" in ep.relay_text("chain", "hotpotqa", "wrong@text", True)
    assert "child 0 replaced" in ep.relay_text("fanin", "hotpotqa", "one_child_wrong_c0", False)
    assert "turn marker" in ep.relay_text("delegation", "hotpotqa", "zeroed", False)


# ── truth checks ────────────────────────────────────────────────────────────────────────────────────────────────

def test_facts_arms_has_no_repeats():
    assert ep.facts_arms(["real", "one_child_wrong_c0", "wrong", "wrong@text"]) == ["real", "wrong", "text_wrong"]


def test_the_chain_prompts_have_no_false_sentence():
    arms = ["real", "real@text", "none", "wrong", "zeroed", "random"]
    for wording in TEMPLATE_WORDINGS.values():
        for dataset in ("hotpotqa", "2wiki", "longctx", "gsm8k"):
            flags = ep.check_group("chain", dataset, wording, arms)
            assert flags["false"] == [] and flags["unknown"] == [], (dataset, wording)
            assert not ep.has_flags(flags)


def test_the_fanin_aggregator_prompt_is_true_in_every_arm():
    flags = ep.check_group("fanin", "hotpotqa", "b1", ["real", "none", "wrong", "one_child_none_c0", "real@text"])
    assert flags["false"] == [] and flags["unknown"] == []


def test_an_assertion_in_a_receiver_prompt_is_flagged(monkeypatch):
    bad = [("Reasoner", "You are a reader."),
           ("Verifier", "You have access to a prior agent's draft answer in your context. Then state your answer.")]
    monkeypatch.setattr(ep, "system_prompts", lambda layout, dataset, wording: bad)
    flags = ep.check_group("chain", "hotpotqa", "b1", ["real", "none", "wrong"])
    assert len(flags["false"]) == 1
    assert flags["false"][0]["agent"] == "Verifier"
    assert set(flags["false"][0]["arms"]) == {"none", "wrong"}
    assert ep.has_flags(flags)


def test_no_delegation_prompt_has_a_flagged_sentence():
    arms = ["real", "real@text", "none", "wrong", "zeroed", "random"]
    for wording in TEMPLATE_WORDINGS.values():
        flags = ep.check_group("delegation", "hotpotqa", wording, arms)
        assert flags["known_false"] == [] and flags["false"] == [] and not ep.has_flags(flags)


def test_the_old_v1_root_prompt_is_still_flagged_for_the_kv_arms(monkeypatch):
    from lakv.rlm_repl import RLM_SYSTEM_PROMPT
    monkeypatch.setattr(ep, "system_prompts", lambda layout, dataset, wording: [("Root", RLM_SYSTEM_PROMPT)])
    arms = ["real", "real@text", "none", "wrong", "zeroed", "random"]
    flags = ep.check_group("delegation", "hotpotqa", "b1", arms)
    phrases = {row["phrase"] for row in flags["known_false"]}
    assert phrases == {"will be shown back to you", "reason about what comes back", "reports back what happened",
                       "then reports back to you"}
    shown = [row for row in flags["known_false"] if row["phrase"] == "will be shown back to you"][0]
    assert "real@text" not in shown["arms"] and "real" in shown["arms"]
    comes_back = [row for row in flags["known_false"] if row["phrase"] == "reason about what comes back"][0]
    assert comes_back["arms"] == ["none", "zeroed", "random"]
    assert ep.has_flags(flags)


def test_arm_in_known_and_sentence_containing():
    entry = {"arms": ["real", "none"]}
    assert ep.arm_in_known("real", entry) and ep.arm_in_known("none", entry)
    assert not ep.arm_in_known("real@text", entry)
    assert not ep.arm_in_known("zeroed", entry)
    assert ep.sentence_containing("First. The second sentence is here. Third.", "second") == "The second sentence is here."
    assert ep.sentence_containing("no full stop with phrase inside", "phrase") == "no full stop with phrase inside"
    assert ep.sentence_containing("nothing", "absent") == "absent"


def test_flag_lines_say_what_is_wrong_and_where():
    flags = {"false": [{"agent": "Verifier", "sentence": "S.", "arms": ["none"]}], "misleading": [], "unknown": [
        {"agent": "Finalizer", "sentence": "U."}], "known_false": []}
    lines = ep.flag_lines(flags, "delegation")
    assert any(ep.FLAG_MARK in line and "none" in line for line in lines)
    assert any("UNCLASSIFIED" in line for line in lines)


# ── chat templates and generation settings ──────────────────────────────────────────────────────────────────────

def test_chat_template_names():
    assert "ChatML" in ep.chat_template_name("Qwen/Qwen2.5-7B-Instruct")
    assert "thinking" in ep.chat_template_name("Qwen/Qwen3-8B")
    assert "header" in ep.chat_template_name("meta-llama/Llama-3.1-8B-Instruct")
    assert "[INST]" in ep.chat_template_name("mistralai/Mistral-7B-Instruct-v0.3")
    assert "not listed" in ep.chat_template_name("someone/Other-1B")


def test_template_hash():
    class NoTemplate:
        chat_template = None
    assert ep.template_hash(NoTemplate()) == "no chat_template in the tokenizer"
    first = ep.template_hash(FakeTokenizer())
    assert len(first) == 10 and first == ep.template_hash(FakeTokenizer())


def test_render_chat_uses_the_tokenizer_template():
    text = ep.render_chat(FakeTokenizer(), "SYS", "USER", False)
    assert text == "[system]SYS[user]USER[assistant]"
    assert ep.render_chat(FakeTokenizer(), "SYS", "USER", True).endswith("<think>")


def test_chat_template_rows_with_and_without_a_tokenizer():
    rows = ep.chat_template_rows(["Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct"], loader=lambda name: FakeTokenizer())
    assert rows[0]["example"].endswith("[assistant]") and rows[0]["example_thinking"].endswith("<think>")
    assert rows[1]["example_thinking"] is None
    assert rows[0]["bos"] == "<s>" and len(rows[0]["hash"]) == 10
    missing = ep.chat_template_rows(["meta-llama/Llama-3.1-8B-Instruct"], loader=lambda name: None)
    assert missing[0]["example"] is None and "not checked" in missing[0]["hash"]
    none = ep.chat_template_rows(["Qwen/Qwen3-8B"], loader=None)
    assert none[0]["example"] is None


def test_a_tokenizer_that_cannot_render_is_reported_not_fatal():
    class Broken(FakeTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("Cannot use chat template functions because tokenizer.chat_template is not set! more")

    rows = ep.chat_template_rows(["mistralai/Mistral-7B-Instruct-v0.3"], loader=lambda name: Broken())
    assert rows[0]["example"] is None
    assert rows[0]["hash"].startswith("cannot render: Cannot use chat template")


def test_generation_settings_come_from_the_pipeline_config(tmp_path):
    rows = {setting: value for setting, value, _source in ep.generation_settings(real_matrix(), str(tmp_path))}
    assert rows["decoding"].startswith("greedy")
    assert rows["repetition_penalty"].startswith("1.05")
    assert rows["delegation"] == "at most 10 root turns per question"
    assert "not frozen yet" in rows["tuned settings"]


def test_frozen_text_reads_frozen_files(tmp_path):
    (tmp_path / "Qwen2.5-7B-Instruct.json").write_text(
        '{"cache": {"prompt_template": "v2_neutral_b", "max_new_tokens": 320, "_note": "x"}, '
        '"text": {"prompt_template": "v2_neutral_c", "max_new_tokens": 256}}')
    text = ep.frozen_text(real_matrix(), str(tmp_path))
    assert "Qwen/Qwen2.5-7B-Instruct: cache: prompt_template=v2_neutral_b, max_new_tokens=320; text:" in text
    assert "_note" not in text
    assert "Qwen/Qwen3-8B: not frozen yet" in text


# ── the documents ───────────────────────────────────────────────────────────────────────────────────────────────

def test_markdown_has_every_section_and_no_flags():
    md = ep.build_markdown(real_matrix(), "no/such/dir", loader=None)
    for heading in ("## 1. Generation settings", "## 2. Chat templates", "## 3. Sentences that are not true in some arm",
                    "## 4. Prompts", "### chain / hotpotqa", "### fanin / hotpotqa", "### delegation / hotpotqa",
                    "### chain / longctx", "### chain / hotpotqa (content-matched B1 cells)"):
        assert heading in md
    summary = md.split("## 3. Sentences that are not true in some arm")[1].split("## 4.")[0]
    assert summary.strip() == "- none"
    assert ep.FLAG_MARK not in md
    assert "[THE 10 PASSAGES]" in md


def test_markdown_shows_each_template_for_each_group():
    md = ep.build_markdown(real_matrix(), "no/such/dir", loader=None)
    assert md.count("template `v2_neutral_b`") == len(ep.group_cells(real_matrix()))
    assert md.count("template `v2_neutral_c`") == len(ep.group_cells(real_matrix()))


def test_markdown_renders_chat_templates_when_a_tokenizer_is_there():
    md = ep.build_markdown(real_matrix(), "no/such/dir", loader=lambda name: FakeTokenizer())
    assert "Rendered example, Qwen/Qwen3-8B" in md
    assert "thinking on" in md


def test_tex_escape():
    assert ep.tex_escape("a_b & 50% #1 $x {y}") == "a\\_b \\& 50\\% \\#1 \\$x \\{y\\}"
    assert ep.tex_escape("a\\b") == "a\\textbackslash{}b"


def test_latex_has_verbatim_prompts_and_the_flags():
    tex = ep.build_latex(real_matrix(), "no/such/dir", loader=None)
    assert tex.count("\\begin{Verbatim}") == tex.count("\\end{Verbatim}") > 10
    assert "\\subsubsection{delegation / hotpotqa}" in tex
    assert "NOT TRUE IN SOME ARM" not in tex
    assert "fancyvrb" in tex


def test_main_writes_both_files(tmp_path, monkeypatch):
    md = tmp_path / "a.md"
    tex = tmp_path / "a.tex"
    monkeypatch.setattr(sys, "argv", ["export_prompts.py", "--no_tokenizers", "--out_md", str(md), "--out_tex", str(tex),
                                      "--frozen_dir", str(tmp_path / "none")])
    ep.main()
    assert md.read_text().startswith("# Prompts appendix")
    assert tex.read_text().startswith("% Generated by scripts/export_prompts.py")
