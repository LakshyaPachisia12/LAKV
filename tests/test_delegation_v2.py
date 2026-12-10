"""Delegation (RLM root with sub-calls) under protocol v2: lakv/rlm_repl_kv.py additions, harness/delegation_arms.py and
harness/delegation_runner.py. Tiny random-weight CPU model, fake template tokenizer, scripted root turns."""

import functools
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import lakv.rlm_repl_kv as rlm_module  # noqa: E402
from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer  # noqa: E402
from harness import condition_runner as runner  # noqa: E402
from harness import delegation_runner  # noqa: E402
from harness import fanin_runner  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from harness.delegation_arms import DelegationArm, delegation_arm  # noqa: E402
from harness.prompt_truth import check_prompt  # noqa: E402
from lakv.pool_fingerprint import PoolFingerprintError  # noqa: E402
from lakv.protocol import resolve_switches  # noqa: E402
from lakv.rlm_repl import RLM_SYSTEM_PROMPT  # noqa: E402
from lakv.rlm_repl_kv import RLM_NEUTRAL_NOTES, RLMKVSession, rlm_system_prompt  # noqa: E402

BUDGET = 8
DONOR_START = 4
DONOR_COUNT = 4
SCRIPT = ["```python\nx = llm_query('what')\nprint('asked')\n```",
          "```python\nfinal_answer('Paris')\n```", "```python\nfinal_answer('Paris')\n```"]
NO_CALL_SCRIPT = ["```python\nfinal_answer('Paris')\n```"]


def make_model(stop_step=6):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    if stop_step is not None:
        force_stop_at_step(model, STOP_IDS["qwen"][0], stop_step)
    return model


def make_session(model=None, **options):
    settings = dict(device="cpu", max_turns=6, child_max_new_tokens=BUDGET, root_max_new_tokens=BUDGET)
    settings.update(options)
    return RLMKVSession(model or make_model(), RoundTripTokenizer("qwen"), **settings)


def script_root(monkeypatch, script=SCRIPT, pre_pass_script=None):
    """Replace the root's decoding by a fixed list of turns, the same for every session (restarted for each run)."""
    state = {"run": None, "turn": 0}

    def scripted_turn(self, kv, next_logits, max_new_tokens):
        if state["run"] is not self._session_generated_ids:
            state["run"], state["turn"] = self._session_generated_ids, 0
        turns = pre_pass_script if (pre_pass_script is not None and self.record_audit_pool is not None) else script
        response = turns[min(state["turn"], len(turns) - 1)]
        state["turn"] += 1
        return kv, response, None

    monkeypatch.setattr(RLMKVSession, "_generate_from_primed", scripted_turn)


PASSAGES = ["[A] Alpha is a thing.", "[B] Beta lives in a city."]


# ── the arm table ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("arm, relay, expected", [
    ("real", "cache", DelegationArm("kv", "none")),
    ("none", "cache", DelegationArm("kv", "dropped")),
    ("wrong", "cache", DelegationArm("kv", "length_matched")),
    ("zeroed", "cache", DelegationArm("kv", "zeroed")),
    ("random", "cache", DelegationArm("kv", "random")),
    ("real", "text", DelegationArm("text", "none")),
])
def test_delegation_arm_settings(arm, relay, expected):
    assert delegation_arm(arm, relay) == expected


def test_delegation_arm_refuses_what_does_not_exist():
    with pytest.raises(NotImplementedError, match="relay=text"):
        delegation_arm("wrong", "text")
    with pytest.raises(NotImplementedError, match="ring"):
        delegation_arm("ring", "cache")


def test_only_the_wrong_arm_needs_a_donor_pool():
    assert [arm for arm in ("real", "none", "wrong", "zeroed", "random") if delegation_arm(arm, "cache").needs_donor_pool] == ["wrong"]


def deleg_params(**changes):
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "delegation", "relay": "cache",
            "arm": "real", "prompt_template": "v2_neutral_b", "max_new_tokens": BUDGET, "few_shot": 0}
    base.update(changes)
    return base


@pytest.mark.parametrize("arm", ["real", "none", "wrong", "zeroed", "random"])
def test_make_plan_accepts_every_delegation_arm(arm):
    plan = make_plan(deleg_params(arm=arm))
    assert plan.layout == "delegation" and plan.delegation == delegation_arm(arm, "cache")
    assert plan.needs_donor_pool == (arm == "wrong") and plan.config_name == f"delegation_cache_{arm}"
    assert (plan.dataset, plan.d4_wording, plan.max_new_tokens) == ("hotpotqa", "b1", BUDGET)


def test_make_plan_accepts_the_text_relay_and_names_it():
    plan = make_plan(deleg_params(relay="text"))
    assert plan.delegation == DelegationArm("text", "none") and plan.config_name == "delegation_text_real"


@pytest.mark.parametrize("changes, message", [
    ({"dataset": "musique"}, "2Wiki only"),
    ({"model": "Qwen/Qwen3-8B", "thinking": True}, "thinking"),
    ({"hidden_gold": 1}, "hidden_gold"),
    ({"content_matched": True}, "content_matched"),
    ({"frac_zeroed": 0.1}, "frac_zeroed"),
    ({"arm": "ring"}, "ring"),
    ({"relay": "text", "arm": "none"}, "relay=text"),
])
def test_make_plan_refuses_what_the_delegation_does_not_have(changes, message):
    with pytest.raises(NotImplementedError, match=message):
        make_plan(deleg_params(**changes))


# ── the root prompt (D4) ────────────────────────────────────────────────────


def test_rlm_system_prompt_without_a_wording_is_the_v1_prompt():
    assert rlm_system_prompt() == RLM_SYSTEM_PROMPT and rlm_system_prompt(None) == RLM_SYSTEM_PROMPT


def test_rlm_system_prompt_rewrites_the_output_sentences_and_adds_the_wordings_sentence():
    for wording in ("neutral", "b1", "b1_explicit"):
        prompt = rlm_system_prompt(wording)
        assert prompt.endswith(RLM_NEUTRAL_NOTES[wording]) and not prompt.startswith(RLM_SYSTEM_PROMPT)
        assert prompt.startswith(RLM_SYSTEM_PROMPT[:200])
    assert rlm_system_prompt("neutral") == rlm_system_prompt("b1") != rlm_system_prompt("b1_explicit")


ASSERTS_OUTPUT_COMES_BACK = ["will be shown back to you", "reason about what comes back", "reports back what happened",
                             "then reports back to you", "wait for the real result"]


@pytest.mark.parametrize("wording", ["neutral", "b1", "b1_explicit"])
def test_no_delegation_prompt_asserts_that_output_is_returned(wording):
    prompt = rlm_system_prompt(wording)
    for phrase in ASSERTS_OUTPUT_COMES_BACK:
        assert phrase not in prompt, phrase
    assert "may or may not be shown back to you" in prompt
    assert "may or may not follow as a separate message" in prompt


def test_the_v1_prompt_still_asserts_it_so_the_check_above_can_fail():
    assert any(phrase in RLM_SYSTEM_PROMPT for phrase in ASSERTS_OUTPUT_COMES_BACK)


def test_neutral_root_prompt_raises_if_the_v1_text_changed(monkeypatch):
    import lakv.rlm_repl_kv as module
    monkeypatch.setattr(module, "RLM_SYSTEM_PROMPT", "a different prompt")
    with pytest.raises(ValueError, match="NEUTRAL_REWRITES"):
        module.neutral_root_prompt()


def test_rlm_system_prompt_unknown_wording_raises_and_the_session_refuses_it():
    with pytest.raises(ValueError, match="prompt_wording"):
        rlm_system_prompt("other")
    with pytest.raises(ValueError, match="prompt_wording"):
        make_session(prompt_wording="other")


@pytest.mark.parametrize("wording", ["neutral", "b1", "b1_explicit"])
def test_the_added_root_sentences_are_true_in_every_arm(wording):
    report = check_prompt(RLM_NEUTRAL_NOTES[wording], ["real", "none", "wrong", "zeroed", "random", "text_real"])
    assert report["unknown"] == [] and report["false"] == [] and report["misleading"] == []


# ── the trace ───────────────────────────────────────────────────────────────


def kinds(result):
    return [entry["kind"] for entry in result.trace]


def test_trace_is_empty_and_nothing_is_kept_when_it_is_off(monkeypatch):
    script_root(monkeypatch)
    session = make_session()
    result = session.run("Where does Beta live?", PASSAGES)
    assert result.trace == [] and session._trace is None
    assert make_session(record_trace=True)._trace is None   # a list only during run()


def test_trace_records_every_input_of_the_root_and_the_sub_call_in_order(monkeypatch):
    script_root(monkeypatch)
    session = make_session(record_trace=True, cue_variant="none", fix_d10=True)
    result = session.run("Where does Beta live?", PASSAGES)
    assert kinds(result)[:4] == ["root_prompt", "child_call", "splice", "turn_marker"]
    assert result.trace[0]["text"].startswith("<|im_start|>system") and result.trace[0]["ids"]
    child = next(entry for entry in result.trace if entry["kind"] == "child_call")
    assert child["prompt"] and child["prompt_ids"] and child["max_new_tokens"] == BUDGET
    assert [entry["text"] for entry in result.trace if entry["kind"] == "appended_text"][0].startswith("Before finalizing")
    assert result.answer == "Paris"


def test_trace_marks_a_dropped_splice_as_not_relayed(monkeypatch):
    script_root(monkeypatch)
    session = make_session(record_trace=True, causal_audit_mode="dropped")
    splice = next(entry for entry in session.run("Where?", PASSAGES).trace if entry["kind"] == "splice")
    assert splice == {"kind": "splice", "mode": "dropped", "relayed": False}


def test_root_prompt_in_the_trace_carries_the_wordings_sentence(monkeypatch):
    script_root(monkeypatch)
    plain = make_session(record_trace=True).run("Where?", PASSAGES).trace[0]["text"]
    worded = make_session(record_trace=True, prompt_wording="b1").run("Where?", PASSAGES).trace[0]["text"]
    assert RLM_NEUTRAL_NOTES["b1"] in worded and RLM_NEUTRAL_NOTES["b1"] not in plain
    assert "may or may not be shown back to you" in worded and "will be shown back to you" in plain


def test_root_turn_that_uses_its_whole_budget_is_flagged_in_the_trace():
    session = make_session(model=make_model(stop_step=None), record_trace=True)
    session._eos_ids = set()                      # nothing can stop the turn early
    session._session_generated_ids, session._trace = [], []
    kv, logits = session._extend_text(None, "start")
    session._generate_from_primed(kv, logits, 3)
    entry = session._trace[-1]
    assert entry["kind"] == "root_generated" and len(entry["ids"]) == 3 and entry["hit_limit"] is True


def test_root_turn_that_stops_by_itself_is_not_flagged():
    session = make_session(record_trace=True)
    session._session_generated_ids, session._trace = [], []
    kv, logits = session._extend_text(None, "start")
    session._generate_from_primed(kv, logits, 50)
    entry = session._trace[-1]
    assert entry["kind"] == "root_generated" and entry["hit_limit"] is False and len(entry["ids"]) < 50


@pytest.mark.parametrize("budget, flagged", [(3, True), (50, False)])
def test_sub_call_is_flagged_when_it_uses_its_whole_budget(budget, flagged):
    session = make_session(record_trace=True, child_max_new_tokens=budget)
    session._trace = []
    session._run_child("some text for the sub-assistant")
    call = session._trace[-1]
    assert call["kind"] == "child_call" and call["hit_limit"] is flagged and call["max_new_tokens"] == budget


def test_record_does_nothing_when_the_trace_is_off():
    session = make_session()
    session._record({"kind": "x"})
    assert session._trace is None


def test_extend_text_records_the_exact_ids_it_feeds():
    session = make_session(record_trace=True)
    session._trace = []
    session._extend_text(None, "[stdout]\nhello")
    entry = session._trace[0]
    assert entry["kind"] == "appended_text" and session.tokenizer.decode(entry["ids"]) == "[stdout]\nhello"


# ── D11: the random arm's noise is seeded ───────────────────────────────────


def spliced_noise(monkeypatch, **options):
    script_root(monkeypatch)
    seen = []
    original = rlm_module.apply_causal_audit

    def recording(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out[0])
        return out

    monkeypatch.setattr(rlm_module, "apply_causal_audit", recording)
    make_session(causal_audit_mode="random", **options).run("Where does Beta live?", PASSAGES)
    return seen[0]


def test_random_noise_is_the_same_on_every_run_with_d11_and_not_without(monkeypatch):
    first = spliced_noise(monkeypatch, fix_d11=True, audit_donor_seed=3)
    second = spliced_noise(monkeypatch, fix_d11=True, audit_donor_seed=3)
    other_seed = spliced_noise(monkeypatch, fix_d11=True, audit_donor_seed=4)
    unseeded = spliced_noise(monkeypatch, fix_d11=False, audit_donor_seed=3)
    assert torch.equal(first[0][0], second[0][0])
    assert not torch.equal(first[0][0], other_seed[0][0])
    assert not torch.equal(first[0][0], unseeded[0][0])


# ── the runner ──────────────────────────────────────────────────────────────


def sample(index):
    passages = [f"[T{index}{i}] Alpha {index} text number {i} of the set." for i in range(4)]
    return {"question": f"Where does Beta {index} live?", "answer": "Paris", "passages": passages}


@pytest.fixture
def context(tmp_path):
    return runner.RunContext(model=make_model(), tokenizer=RoundTripTokenizer("qwen"), data=[sample(i) for i in range(8)],
                             device="cpu", log_root=tmp_path / "logs", pool_root=tmp_path / "pools",
                             donor_start=DONOR_START, donor_count=DONOR_COUNT)


V2 = resolve_switches("v2", {"d4_wording": "b1"})


def run_results(context, question_ids, seed=0, **changes):
    condition = deleg_params(**changes)
    return delegation_runner.run_delegation_plan(make_plan(condition), condition, question_ids, seed, context)


def logged_rows(context, seed=0, **changes):
    plan = make_plan(deleg_params(**changes))
    return runner.read_log(runner.condition_log_path(plan, seed, context.log_root))


def test_make_session_ties_every_budget_to_the_plan_and_switches_the_v2_options_on(context):
    plan = make_plan(deleg_params(max_new_tokens=192, arm="zeroed"))
    session = delegation_runner.make_session(plan, V2, 5, context, None)
    assert (session.root_max_new_tokens, session.child_max_new_tokens) == (192, 192)
    assert session.return_channel == "kv" and session.causal_audit_mode == "zeroed"
    assert session.cue_variant == "none" and session.fix_d10 and session.fix_d11
    assert session.prompt_wording == "b1" and session.record_trace and session.audit_donor_seed == 5
    assert session.max_turns == delegation_runner.MAX_TURNS


def test_make_session_for_the_donor_pre_pass_records_answer_regions_and_audits_nothing(context):
    plan = make_plan(deleg_params(arm="wrong"))
    pool = object()
    session = delegation_runner.make_session(plan, V2, 0, context, "ignored source", pre_pass_pool=pool)
    assert session.causal_audit_mode == "none" and session.record_audit_pool is pool and session.donor_source is None


def test_score_session_scores_an_answer_and_counts_a_session_without_one_as_wrong():
    plan = make_plan(deleg_params())
    finished = rlm_module.RLMKVRunResult(answer="Paris")
    assert delegation_runner.score_session(plan, finished, "Paris") == {"score": 1, "predicted": "Paris", "f1": 1.0}
    assert delegation_runner.score_session(plan, rlm_module.RLMKVRunResult(answer="Rome"), "Paris")["score"] == 0
    timed_out = rlm_module.RLMKVRunResult(answer=None, hit_max_turns=True)
    assert delegation_runner.score_session(plan, timed_out, "Paris") == {"score": 0, "predicted": None, "f1": 0.0}


TRACE = [{"kind": "root_prompt", "text": "ROOT PROMPT", "ids": [1, 2]},
         {"kind": "root_generated", "ids": [3], "text": "t", "max_new_tokens": 4, "hit_limit": False},
         {"kind": "child_call", "prompt": "CHILD ONE", "prompt_ids": [4], "gen_ids": [5], "output": "o1",
          "max_new_tokens": 4, "hit_limit": False},
         {"kind": "child_call", "prompt": "CHILD TWO", "prompt_ids": [6], "gen_ids": [7], "output": "o2",
          "max_new_tokens": 4, "hit_limit": True}]


def test_agent_entries_list_the_root_then_each_sub_call_with_its_exact_prompt():
    entries = delegation_runner.agent_entries(TRACE, "Paris")
    assert [(entry["agent"], entry["role"]) for entry in entries] == [(0, "root"), (1, "child"), (2, "child")]
    assert entries[0]["prompt"] == "ROOT PROMPT" and entries[0]["prompt_ids"] == [1, 2] and entries[0]["output"] == "Paris"
    assert entries[2]["prompt"] == "CHILD TWO" and entries[2]["output"] == "o2" and entries[2]["gen_ids"] == [7]


def result_with(trace, hit_max_turns=False):
    return rlm_module.RLMKVRunResult(answer=None if hit_max_turns else "x", hit_max_turns=hit_max_turns, trace=trace)


def test_limit_flags_root_agent0_is_a_timeout_or_a_root_turn_that_used_its_budget():
    quiet = [entry for entry in TRACE if entry["kind"] != "child_call"]
    assert delegation_runner.delegation_limit_flags(result_with(quiet))["hit_limit_agent0"] is False
    assert delegation_runner.delegation_limit_flags(result_with(quiet, hit_max_turns=True))["hit_limit_agent0"] is True
    capped = quiet[:1] + [dict(quiet[1], hit_limit=True)]
    assert delegation_runner.delegation_limit_flags(result_with(capped))["hit_limit_agent0"] is True


def test_limit_flags_agent1_is_a_sub_call_that_used_its_budget_and_none_when_there_was_no_sub_call():
    flags = delegation_runner.delegation_limit_flags(result_with(TRACE))
    assert flags == {"hit_limit_agent0": False, "hit_limit_agent1": True, "hit_limit_agent2": None}
    no_calls = delegation_runner.delegation_limit_flags(result_with(TRACE[:2]))
    assert no_calls["hit_limit_agent1"] is None


def test_limit_flags_are_all_none_for_a_session_that_did_not_run():
    assert delegation_runner.delegation_limit_flags(None) == {key: None for key in runner.LIMIT_KEYS}


@pytest.mark.parametrize("changes", [{}, {"relay": "text"}, {"arm": "none"}, {"arm": "zeroed"}, {"arm": "random"}], ids=str)
def test_every_arm_that_needs_no_donor_runs_and_logs_every_agents_exact_prompt(context, monkeypatch, changes):
    script_root(monkeypatch)
    results = run_results(context, [2, 0], **changes)
    rows = logged_rows(context, **changes)
    assert [row["qid"] for row in rows] == [2, 0]
    assert [row["score"] for row in rows] == [result["score"] for result in results]
    for row in rows:
        assert row["seed"] == 0 and row["params"] == deleg_params(**changes) and row["protocol"] == "v2"
        assert row["switches"]["rlm_cue"] == "none" and row["switches"]["fix_d10"] and row["switches"]["d4_wording"] == "b1"
        assert [agent["role"] for agent in row["agents"]] == ["root", "child"]
        assert all(agent["prompt"] and agent["prompt_ids"] for agent in row["agents"])
        assert row["trace"][0]["kind"] == "root_prompt" and row["llm_query_calls"] == 1
        assert row["skip_reason"] is None and set(runner.LIMIT_KEYS) <= set(row)
        assert row["score"] == 1   # the scripted root answers Paris


def test_a_session_that_runs_out_of_turns_is_scored_wrong_and_flagged(context, monkeypatch):
    script_root(monkeypatch, script=["```python\nprint('again')\n```", "```python\nprint('more')\n```"])
    run_results(context, [0])
    row = logged_rows(context)[0]
    assert row["score"] == 0 and row["hit_max_turns"] is True and row["hit_limit_agent0"] is True
    assert row["hit_limit_agent1"] is None


def test_a_donor_arm_builds_the_answer_region_pool_and_splices_a_donor_of_the_same_length(context, monkeypatch):
    script_root(monkeypatch)
    run_results(context, [0, 1], arm="wrong")
    rows = logged_rows(context, arm="wrong")
    assert len(rows) == 2 and all(row["skip_reason"] is None for row in rows)
    for row in rows:
        log = row["audit_logs"][0]
        assert log["mode"] == "length_matched" and log["donor_question_key"]
        assert abs(log["donor_cache_len"] - log["target_cache_len"]) <= 0.05 * log["target_cache_len"]


def test_a_question_with_no_donor_is_skipped_not_scored_wrong(context, monkeypatch):
    script_root(monkeypatch, pre_pass_script=NO_CALL_SCRIPT)   # the donor sessions never call a sub-assistant
    run_results(context, [0], arm="wrong")
    row = logged_rows(context, arm="wrong")[0]
    assert row["score"] is None and row["skip_reason"].startswith("no donor")
    assert [row[key] for key in runner.LIMIT_KEYS] == [None, None, None]


def test_wrong_arm_draws_the_same_donors_whatever_the_chunking(context, monkeypatch):
    script_root(monkeypatch)
    run_results(context, [0, 1, 2], arm="wrong")
    whole = {row["qid"]: row["audit_logs"][0]["donor_question_key"] for row in logged_rows(context, arm="wrong")}
    for log_file in context.log_root.rglob("*.jsonl"):
        log_file.unlink()
    run_results(context, [2], arm="wrong")
    run_results(context, [0, 1], arm="wrong")
    assert {row["qid"]: row["audit_logs"][0]["donor_question_key"] for row in logged_rows(context, arm="wrong")} == whole


def test_build_donor_source_is_none_without_a_wrong_arm_and_refuses_a_scored_donor_question(context):
    assert delegation_runner.build_donor_source(make_plan(deleg_params(arm="zeroed")), V2, [0], 0, context) is None
    with pytest.raises(ValueError, match="donor questions"):
        delegation_runner.build_donor_source(make_plan(deleg_params(arm="wrong")), V2, [DONOR_START], 0, context)


def test_a_complete_pool_is_reused_and_a_pool_for_another_setup_is_refused(context, monkeypatch):
    script_root(monkeypatch)
    plan = make_plan(deleg_params(arm="wrong"))
    first = delegation_runner.open_or_build_pool(plan, V2, 0, context)
    marker = first.dir / "fingerprint.json"
    stamp = marker.stat().st_mtime_ns
    again = delegation_runner.open_or_build_pool(plan, V2, 0, context)
    assert again.dir == first.dir and marker.stat().st_mtime_ns == stamp and again.size(0) == first.size(0) > 0
    context.model.config._name_or_path = "org/other"
    with pytest.raises(PoolFingerprintError):
        delegation_runner.open_or_build_pool(plan, V2, 0, context)


def test_delete_donor_pools_removes_the_delegation_pool(context, monkeypatch):
    script_root(monkeypatch)
    run_results(context, [0], arm="wrong")
    pool_dir = runner.donor_pool_dir(make_plan(deleg_params(arm="wrong")), context.pool_root, "stored")
    index_file = pool_dir / "delegation" / "length_matched" / "index.json"
    assert index_file.exists()
    assert runner.delete_donor_pools(deleg_params(arm="wrong"), context.pool_root) > 0 and not index_file.exists()


def test_run_on_real_harness_sends_a_delegation_condition_to_the_delegation_runner(context, monkeypatch):
    script_root(monkeypatch)
    monkeypatch.setattr(runner, "load_model_once", lambda name: (context.model, context.tokenizer))
    monkeypatch.setattr(fanin_runner, "load_fanin_data", lambda *args: context.data)
    monkeypatch.setattr(runner, "RunContext", functools.partial(
        runner.RunContext, device="cpu", log_root=context.log_root, pool_root=context.pool_root,
        donor_start=DONOR_START, donor_count=DONOR_COUNT))
    results = runner.run_on_real_harness(deleg_params(arm="none"), [0], 0)
    assert len(results) == 1 and set(results[0]) == {"score", *runner.LIMIT_KEYS}
    assert logged_rows(context, arm="none")[0]["config"] == "delegation_cache_none"
