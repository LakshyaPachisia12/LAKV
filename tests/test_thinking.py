"""Qwen3 thinking mode: the template flag, the scoring rule and its wiring (harness/thinking.py, docs/PROTOCOL_V2.md, section 7).

Tiny random-weight CPU models and fake template tokenizers. The real Qwen3 tokenizer is used only if its files are in the local
Hugging Face cache (no weights, no network; skipped if absent).
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness import condition_runner as runner  # noqa: E402
from harness import fanin_runner  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from harness.thinking import answer_after_thinking, supports_thinking, text_to_score  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import ProtocolSwitches, resolve_switches  # noqa: E402
from lakv.recursive_pipeline import RecursiveKVPipeline, RecursivePipelineConfig  # noqa: E402
from lakv_v2.pipeline.text_agent import receiver_user_content  # noqa: E402

CLOSED_EMPTY_THINK = "<think>\n\n</think>\n\n"
ANSWER = "<think>\nThe passages say Paris.\n</think>\n\nThe answer is: Paris"
BUDGET = 8


class Qwen3TemplateTokenizer(RoundTripTokenizer):
    """The Qwen template, plus Qwen3's rule: without thinking the template closes an empty <think> block itself.
    Decoding gives back exactly what was encoded, so the tests can compare prompt text."""

    def __init__(self):
        super().__init__("qwen")

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        text = super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)
        if not enable_thinking:
            text += CLOSED_EMPTY_THINK
        return text


# ── the rule (harness/thinking.py) ──────────────────────────────────────────


@pytest.mark.parametrize("output, expected", [
    (ANSWER, "The answer is: Paris"),
    ("<think>a</think>\n\n  The answer is: Paris  \n", "The answer is: Paris"),
    ("<think>a</think>b</think>c", "c"),               # the last </think> counts
    ("<think>a</think>", ""),                          # closed, then nothing
    ("<think>never finished", None),
    ("The answer is: Paris", None),
    ("", None),
])
def test_answer_after_thinking(output, expected):
    assert answer_after_thinking(output) == expected


def test_text_to_score_reads_the_whole_output_without_thinking_mode():
    assert text_to_score(ANSWER, thinking=False) == ANSWER
    assert text_to_score("no think block", thinking=False) == "no think block"


def test_text_to_score_reads_only_the_text_after_the_think_block_in_thinking_mode():
    assert text_to_score(ANSWER, thinking=True) == "The answer is: Paris"
    assert text_to_score("<think>unfinished", thinking=True) is None


@pytest.mark.parametrize("name, expected", [
    ("Qwen/Qwen3-8B", True), ("Qwen/Qwen3-4B", True), ("Qwen/Qwen2.5-7B-Instruct", False),
    ("mistralai/Mistral-7B-Instruct-v0.3", False), ("meta-llama/Llama-3.1-8B-Instruct", False),
])
def test_supports_thinking(name, expected):
    assert supports_thinking(name) is expected


# ── the plan ────────────────────────────────────────────────────────────────


def params(**changes):
    base = {"model": "Qwen/Qwen3-8B", "dataset": "hotpotqa", "layout": "chain", "relay": "cache", "arm": "real",
            "prompt_template": "v2_neutral_b", "max_new_tokens": 2048, "few_shot": 0, "thinking": True}
    base.update(changes)
    return base


@pytest.mark.parametrize("changes", [{}, {"relay": "text"}, {"arm": "wrong"}, {"arm": "none"}, {"layout": "fanin"}])
def test_make_plan_accepts_thinking_for_qwen3_and_keeps_the_budget(changes):
    plan = make_plan(params(**changes))
    assert plan.thinking is True and plan.max_new_tokens == 2048


def test_make_plan_without_the_thinking_key_is_not_thinking():
    plan = make_plan({key: value for key, value in params().items() if key != "thinking"})
    assert plan.thinking is False


@pytest.mark.parametrize("model", ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"])
def test_make_plan_refuses_thinking_for_a_model_without_a_thinking_mode(model):
    with pytest.raises(NotImplementedError, match="no thinking mode"):
        make_plan(params(model=model))


def test_make_plan_refuses_a_thinking_flag_that_is_not_a_boolean():
    with pytest.raises(ValueError, match="thinking must be true or false"):
        make_plan(params(thinking="yes"))


def test_thinking_and_non_thinking_runs_never_share_a_log_file_or_a_donor_pool(tmp_path):
    thinking, plain = make_plan(params()), make_plan(params(thinking=False))
    assert runner.condition_log_path(thinking, 0, tmp_path) != runner.condition_log_path(plain, 0, tmp_path)
    assert runner.donor_pool_dir(thinking, tmp_path, "on_demand") != runner.donor_pool_dir(plain, tmp_path, "on_demand")


# ── the template flag reaches every prompt ──────────────────────────────────


def chain_pipe(thinking):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    evaluator = runner.FixedBudgetEvaluator(model, Qwen3TemplateTokenizer(), "cpu", ProtocolSwitches(), BUDGET,
                                            thinking=thinking)
    pipe, _kind = evaluator._build_pipeline("A_nopass", None, dataset="hotpotqa", greedy=True)
    return pipe


@pytest.mark.parametrize("thinking", [True, False])
def test_fixed_budget_evaluator_sets_the_flag_on_the_chain_pipeline(thinking):
    assert chain_pipe(thinking).config.enable_thinking is thinking


@pytest.mark.parametrize("thinking", [True, False])
def test_chain_prompts_close_an_empty_think_block_only_without_thinking(thinking):
    pipe = chain_pipe(thinking)
    for agent in range(3):
        ids = pipe._agent_input_ids(fake_question(0), agent)[0].tolist()
        assert pipe.tokenizer.decode(ids).endswith(CLOSED_EMPTY_THINK) is (not thinking)
    assert (pipe._prompt_len_for_agent(fake_question(0), ["system"] * 3, 0)
            == len(pipe.tokenizer(pipe._build_prompt(fake_question(0), "system"), add_special_tokens=False)["input_ids"]))


@pytest.mark.parametrize("thinking", [True, False])
def test_text_agent_prompts_follow_the_flag(thinking):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    evaluator = runner.FixedBudgetEvaluator(model, Qwen3TemplateTokenizer(), "cpu", ProtocolSwitches(), BUDGET,
                                            thinking=thinking)
    pipe, _kind = evaluator._build_pipeline("text_agent_nopass", None, dataset="hotpotqa", greedy=True)
    assert pipe.config.enable_thinking is thinking
    ids = pipe._prompt_input_ids("system", "user")[0].tolist()
    assert pipe.tokenizer.decode(ids).endswith(CLOSED_EMPTY_THINK) is (not thinking)


@pytest.mark.parametrize("thinking", [True, False])
def test_fanin_prompts_follow_the_flag(thinking):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    config = RecursivePipelineConfig(enable_thinking=thinking)
    pipe = RecursiveKVPipeline(model, Qwen3TemplateTokenizer(), config, device="cpu")
    ids = pipe._build_prompt_ids("system", "user")[0].tolist()
    assert pipe.tokenizer.decode(ids).endswith(CLOSED_EMPTY_THINK) is (not thinking)


def test_fanin_config_carries_the_flag_and_the_budget_from_the_plan():
    config = fanin_runner.fanin_config(make_plan(params(layout="fanin")), resolve_switches("v2", {}), 0, None)
    assert config.enable_thinking is True and config.child_max_new_tokens == config.aggregator_max_new_tokens == 2048


# ── the think block is relayed as generated ─────────────────────────────────


def test_fanin_text_channel_relays_the_whole_think_block():
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    config = RecursivePipelineConfig(return_channel="text", enable_thinking=True,
                                     switches=resolve_switches("v2", {"d4_wording": "b1"}),
                                     aggregator_max_new_tokens=BUDGET)
    pipe = RecursiveKVPipeline(model, Qwen3TemplateTokenizer(), config, device="cpu")
    _decoded, ids = pipe._aggregate_v2("Where?", None, [ANSWER, "second"])
    assert f"Sub-agent 0: {ANSWER}" in pipe.tokenizer.decode(ids[0].tolist())


def test_text_relay_puts_the_senders_think_block_into_the_receivers_message_unchanged():
    content = receiver_user_content("Question: Where?", "Reasoner", ANSWER, "none", None, True)
    assert ANSWER in content


# ── scoring and the limit flag ──────────────────────────────────────────────


def test_score_final_answer_scores_the_text_after_the_think_block():
    plan = make_plan(params())
    assert runner.score_final_answer(plan, ANSWER, "Paris") == ("Paris", True, 1.0, False)
    predicted, correct, _f1, unclosed = runner.score_final_answer(plan, ANSWER.replace("Paris", "Rome"), "Paris")
    assert (predicted, correct, unclosed) == ("Rome", False, False)


def test_score_final_answer_ignores_an_answer_written_inside_the_think_block():
    plan = make_plan(params())
    inside = "<think>The answer is: Paris</think>\n\nI do not know."
    _predicted, correct, _f1, unclosed = runner.score_final_answer(plan, inside, "Paris")
    assert correct is False and unclosed is False


def test_score_final_answer_without_a_close_is_wrong_and_unclosed():
    plan = make_plan(params())
    assert runner.score_final_answer(plan, "<think>The answer is: Paris", "Paris") == (None, False, 0.0, True)


def test_score_final_answer_reads_the_whole_output_without_thinking_mode():
    plan = make_plan(params(thinking=False))
    assert runner.score_final_answer(plan, "The answer is: Paris", "Paris") == ("Paris", True, 1.0, False)


def test_count_unclosed_thinking_as_limit_hit_marks_the_final_agent_only():
    row = {"think_unclosed": True, "hit_limit_agent0": False, "hit_limit_agent1": False, "hit_limit_agent2": False}
    runner.count_unclosed_thinking_as_limit_hit(row, 3)
    assert [row[key] for key in runner.LIMIT_KEYS] == [False, False, True]


def test_count_unclosed_thinking_as_limit_hit_leaves_a_closed_answer_and_a_question_that_did_not_run_alone():
    closed = {"think_unclosed": False, "hit_limit_agent2": False}
    runner.count_unclosed_thinking_as_limit_hit(closed, 3)
    assert closed["hit_limit_agent2"] is False
    not_run = {"think_unclosed": True}
    runner.count_unclosed_thinking_as_limit_hit(not_run, 0)
    assert "hit_limit_agent0" not in not_run


# ── the runners, end to end on a tiny model ─────────────────────────────────


@pytest.fixture
def context(tmp_path):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    data = [{"question": fake_question(i), "answer": "Paris", "gold_titles": [f"A{i}", f"B{i}"],
             "passages": [f"[T{i}{j}] Alpha {i} text number {j} of the set." for j in range(10)]} for i in range(6)]
    return runner.RunContext(model=model, tokenizer=Qwen3TemplateTokenizer(), data=data, device="cpu",
                             log_root=tmp_path / "logs", pool_root=tmp_path / "pools", donor_start=3, donor_count=3)


def test_chain_run_scores_the_text_after_think_and_counts_a_missing_close_as_a_limit_hit(context, monkeypatch):
    condition = params(max_new_tokens=BUDGET)
    plan = make_plan(condition)
    unclosed = runner.run_plan(plan, condition, [0], 0, context)[0]   # the tiny model never writes </think>
    assert unclosed["score"] == 0 and unclosed["hit_limit_agent2"] is True
    row = runner.read_log(runner.condition_log_path(plan, 0, context.log_root))[0]
    assert row["think_unclosed"] is True and row["predicted"] is None

    real_run = runner.run_pipeline

    def with_think_block(*args, **kwargs):
        result = real_run(*args, **kwargs)
        result.answer = ANSWER
        return result

    monkeypatch.setattr(runner, "run_pipeline", with_think_block)
    closed = runner.run_plan(plan, condition, [1], 0, context)[0]
    assert closed["score"] == 1 and closed["hit_limit_agent2"] is False


def test_fanin_run_scores_the_text_after_think_and_counts_a_missing_close_as_a_limit_hit(context, monkeypatch):
    condition = params(layout="fanin", max_new_tokens=BUDGET)
    plan = make_plan(condition)
    unclosed = fanin_runner.run_fanin_plan(plan, condition, [0], 0, context)[0]
    assert unclosed["score"] == 0 and unclosed["hit_limit_agent2"] is True

    real_run = RecursiveKVPipeline.run

    def with_think_block(self, question, passages):
        result = real_run(self, question, passages)
        result.answer = ANSWER
        return result

    monkeypatch.setattr(RecursiveKVPipeline, "run", with_think_block)
    closed = fanin_runner.run_fanin_plan(plan, condition, [1], 0, context)[0]
    assert closed["score"] == 1 and closed["hit_limit_agent2"] is False


# ── the real Qwen3 tokenizer, if it is cached ───────────────────────────────


@pytest.fixture(scope="module")
def qwen3_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except Exception:
        pytest.skip("the Qwen3 tokenizer is not in the local cache")


def test_real_qwen3_template_closes_an_empty_think_block_only_without_thinking(qwen3_tokenizer):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    on = qwen3_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    off = qwen3_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert on.endswith("<|im_start|>assistant\n")
    assert off == on + CLOSED_EMPTY_THINK


def test_real_qwen3_think_markers_survive_decoding_so_the_scorer_can_find_them(qwen3_tokenizer):
    ids = qwen3_tokenizer(ANSWER, add_special_tokens=False)["input_ids"]
    decoded = qwen3_tokenizer.decode(ids, skip_special_tokens=True)
    assert "</think>" in decoded and answer_after_thinking(decoded) == "The answer is: Paris"
    assert qwen3_tokenizer.convert_tokens_to_ids("</think>") != qwen3_tokenizer.unk_token_id
