"""harness/condition_runner.py on a tiny random-weight CPU model: real pipelines, real donor pools, real logs."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness import condition_runner as runner  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from lakv.pool_fingerprint import PoolFingerprintError  # noqa: E402

BUDGET = 8
DONOR_START = 4
DONOR_COUNT = 4


def sample(index):
    """Questions of equal length, so every one has a length-matched donor."""
    question = fake_question(1).replace("1", str(index))
    return {"question": question, "answer": "Paris", "gold_titles": [f"A{index}", f"B{index}"]}


@pytest.fixture
def context(tmp_path):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    force_stop_at_step(model, STOP_IDS["qwen"][0], 6)
    return runner.RunContext(model=model, tokenizer=RoundTripTokenizer("qwen"), data=[sample(i) for i in range(8)],
                             device="cpu", log_root=tmp_path / "logs", pool_root=tmp_path / "pools",
                             donor_start=DONOR_START, donor_count=DONOR_COUNT)


def params(**changes):
    base = {"model": "org/tiny", "dataset": "hotpotqa", "layout": "chain", "relay": "cache", "arm": "real",
            "prompt_template": "v2_neutral_b", "max_new_tokens": BUDGET, "few_shot": 0}
    base.update(changes)
    return base


def run_results(context, question_ids, seed=0, **changes):
    condition = params(**changes)
    return runner.run_plan(make_plan(condition), condition, question_ids, seed, context)


def run(context, question_ids, seed=0, **changes):
    return [result["score"] for result in run_results(context, question_ids, seed, **changes)]


def rows(context, seed=0, **changes):
    plan = make_plan(params(**changes))
    return runner.read_log(runner.condition_log_path(plan, seed, context.log_root))


def donors(log_rows):
    return {row["qid"]: [log["donor_question_key"] for log in row["audit_logs"]] for row in log_rows}


@pytest.mark.parametrize("changes", [
    {}, {"arm": "none"}, {"arm": "zeroed"}, {"arm": "random"}, {"arm": "wrong"}, {"relay": "text"},
    {"frac_zeroed": 0.2}, {"frac_zeroed": 0.2, "mask_damaged": True}, {"hidden_gold": 0}, {"hidden_gold": 1}, {"hidden_gold": 2, "arm": "none"},
    {"hidden_gold": 1, "arm": "wrong"}, {"hidden_gold": 2, "arm": "wrong"},
    {"content_matched": True}, {"content_matched": True, "relay": "text"}, {"dataset": "2wiki"},
], ids=str)
def test_every_supported_kind_of_condition_runs_and_logs_everything(context, changes):
    scores = run(context, [2, 0], **changes)
    logged = rows(context, **changes)
    assert len(scores) == 2 and set(scores) <= {0, 1}
    assert [row["qid"] for row in logged] == [2, 0]
    assert [row["score"] for row in logged] == scores
    for row in logged:
        assert row["seed"] == 0 and row["model"] == "org/tiny" and row["params"] == params(**changes)
        assert row["switches"]["fix_d3"] and row["switches"]["fix_d4"] and row["switches"]["d4_wording"] == "b1"
        assert row["generation"]["repetition_penalty"] == 1.05 and row["generation"]["do_sample"] is False
        assert row["git"]["git_commit"] and row["versions"]["torch"] and row["wall_time_s"] > 0
        assert len(row["agents"]) == 3
        for agent in row["agents"]:
            assert agent["prompt_ids"] and agent["output"] is not None
            assert context.tokenizer(agent["prompt"])["input_ids"] == agent["prompt_ids"]


def test_receivers_see_no_passages_by_default_and_all_with_hidden_gold_0(context):
    run(context, [0])
    run(context, [0], hidden_gold=0)
    hidden, visible = rows(context)[0], rows(context, hidden_gold=0)[0]
    assert "Context:" in hidden["agents"][0]["prompt"]
    assert all("Context:" not in agent["prompt"] for agent in hidden["agents"][1:])
    assert all("Context:" in agent["prompt"] for agent in visible["agents"])


def test_every_agent_gets_the_token_budget_on_both_channels(context):
    switches = runner.resolve_switches("v2", {})
    evaluator = runner.FixedBudgetEvaluator(context.model, context.tokenizer, "cpu", switches, BUDGET)
    for config_name in ("A_nopass", "text_agent_nopass"):
        pipe, _kind = evaluator._build_pipeline(config_name, None, dataset="hotpotqa", greedy=True)
        assert (pipe.config.intermediate_max_new_tokens, pipe.config.final_max_new_tokens) == (BUDGET, BUDGET)


def test_donors_do_not_depend_on_chunks_and_are_never_scored_questions(context):
    run(context, [0, 1, 2, 3], arm="wrong")
    together = donors(rows(context, arm="wrong"))
    context.log_root = context.log_root / "chunked"
    for qid in (3, 1, 0, 2):
        run(context, [qid], arm="wrong")
    assert donors(rows(context, arm="wrong")) == together

    held_out = {runner.question_key(context.data[i]["question"])
                for i in range(DONOR_START, DONOR_START + DONOR_COUNT)}
    assert {key for keys in together.values() for key in keys} <= held_out


@pytest.mark.parametrize("content_matched", [False, True])
def test_on_demand_and_stored_pools_give_the_same_results(context, tmp_path, content_matched):
    changes = {"arm": "wrong", "content_matched": content_matched}
    logged = {}
    for kind in runner.DONOR_POOL_KINDS:
        context.pool_kind, context.log_root = kind, tmp_path / f"logs_{kind}"
        if content_matched:
            run(context, [0, 1], content_matched=True)
        run(context, [0, 1], **changes)
        logged[kind] = rows(context, **changes)
    for a, b in zip(logged["on_demand"], logged["stored"]):
        assert a["agents"] == b["agents"] and a["score"] == b["score"]
        assert a["audit_logs"] == b["audit_logs"]
        assert len(a["donor_rebuilds"]) == 2 and all(item["checksum_matches"] for item in a["donor_rebuilds"])
        assert b["donor_rebuilds"] == []


def test_the_pool_kind_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("LAKV_DONOR_POOL", raising=False)
    assert runner.donor_pool_kind() == "on_demand"
    monkeypatch.setenv("LAKV_DONOR_POOL", "stored")
    assert runner.donor_pool_kind() == "stored"
    monkeypatch.setenv("LAKV_DONOR_POOL", "ram")
    with pytest.raises(ValueError, match="LAKV_DONOR_POOL"):
        runner.donor_pool_kind()


def test_deleting_pools_removes_both_kinds_for_these_settings_only(context):
    for kind in runner.DONOR_POOL_KINDS:
        context.pool_kind = kind
        run(context, [0], arm="wrong")
        run(context, [0], arm="wrong", max_new_tokens=BUDGET + 1)
    assert runner.delete_donor_pools(params(arm="wrong"), context.pool_root) > 0
    left = sorted(path.name for path in context.pool_root.glob("*/*"))
    assert len(left) == 2 and all(f"tok{BUDGET + 1}" in name for name in left)
    assert runner.delete_donor_pools(params(arm="wrong"), context.pool_root) == 0


def test_hidden_gold_arms_share_one_view_and_use_their_own_donors(context):
    for arm in ("real", "none", "wrong"):
        run(context, [0, 1], arm=arm, hidden_gold=1)
    real, none, wrong = [rows(context, arm=arm, hidden_gold=1) for arm in ("real", "none", "wrong")]
    for a, b, c in zip(real, none, wrong):
        assert a["hide"] == b["hide"] == c["hide"] and a["hide"]["n_gold_hidden"] == 1
        # Same receiver prompt in every arm: only the cache differs.
        assert a["agents"][1]["prompt"] == b["agents"][1]["prompt"] == c["agents"][1]["prompt"]
        assert len(c["audit_logs"]) == 2

    # Donor chains hide one gold passage from their own receivers. Agent 1's prompt is in the hop-2 cache.
    pool_dir = next(context.pool_root.rglob("A_hidegold1/length_matched"))
    for path in sorted((pool_dir / "hop2").glob("*.calls.json")):
        calls = runner.json.loads(path.read_text(encoding="utf-8"))
        sender, receiver = [context.tokenizer.decode(call) for call in calls if len(call) > 20]
        assert sender.count("lives in a city") + sender.count("is a thing that exists") == 2
        assert receiver.count("lives in a city") + receiver.count("is a thing that exists") == 1


def test_each_hidden_gold_level_has_its_own_pool(context):
    for hidden in (0, 1, 2, "all_passages"):
        run(context, [0], arm="wrong", hidden_gold=hidden)
    names = sorted(path.parent.name for path in context.pool_root.rglob("length_matched"))
    assert names == ["A", "A_hidegold1", "A_hidegold2", "A_nopass"]


def test_a_hidden_gold_pool_built_with_another_seed_is_refused(context):
    run(context, [0], arm="wrong", hidden_gold=1, seed=0)
    with pytest.raises(PoolFingerprintError, match="hide_seed"):
        run(context, [0], arm="wrong", hidden_gold=1, seed=1)


def test_scoring_a_donor_question_with_a_wrong_arm_is_refused(context):
    with pytest.raises(ValueError, match="donor questions"):
        run(context, [0, DONOR_START], arm="wrong")


def test_both_content_matched_wrong_arms_use_the_same_donor(context):
    run(context, [0, 1], content_matched=True)
    run(context, [0, 1], content_matched=True, arm="wrong", relay="text")
    run(context, [0, 1], content_matched=True, arm="wrong")
    text = rows(context, content_matched=True, arm="wrong", relay="text")
    cache = rows(context, content_matched=True, arm="wrong")
    assert [row["b1_donor"] for row in text] == [row["b1_donor"] for row in cache]
    assert donors(text) == donors(cache)
    assert all(row["score"] in (0, 1) for row in text + cache)


def test_a_content_matched_wrong_arm_needs_the_real_cache_arm_first(context):
    run(context, [0], content_matched=True)
    with pytest.raises(RuntimeError, match="real cache arm first"):
        run(context, [0, 1], content_matched=True, arm="wrong")


def test_a_question_without_a_donor_scores_none_and_logs_why(context):
    context.data[0] = {"question": fake_question(60), "answer": "Paris"}
    assert run(context, [0, 1], arm="wrong")[0] is None
    skipped, scored = rows(context, arm="wrong")
    assert skipped["skip_reason"].startswith("no donor") and skipped["skip_log"]
    assert scored["score"] in (0, 1)
    # The first agent ran before the donor was needed, so its prompt and output are still logged.
    assert len(skipped["agents"]) == 1 and skipped["agents"][0]["output"]


@pytest.mark.parametrize("error", [torch.OutOfMemoryError("full"), RuntimeError("CUDA out of memory")])
def test_out_of_memory_scores_none_but_other_errors_stop_the_run(context, monkeypatch, error):
    def fail(*_args):
        raise error

    monkeypatch.setattr(runner, "run_pipeline", fail)
    assert run(context, [0]) == [None]
    assert rows(context)[0]["skip_reason"] == "out of memory"

    error = RuntimeError("a real bug")
    with pytest.raises(RuntimeError, match="a real bug"):
        run(context, [0])


LIMIT_CONDITIONS = [{}, {"arm": "none"}, {"arm": "wrong"}, {"relay": "text"},
                    {"content_matched": True, "relay": "text"}]


@pytest.mark.parametrize("changes", LIMIT_CONDITIONS, ids=str)
@pytest.mark.parametrize("budget, expected", [(BUDGET, False), (4, True)], ids=["stops_itself", "hits_limit"])
def test_limit_hits_are_logged_and_returned_for_every_agent(context, changes, budget, expected):
    # The tiny model stops by itself at step 6, so a budget of 4 cuts every agent off.
    changes = dict(changes, max_new_tokens=budget)
    result = run_results(context, [0], **changes)[0]
    row = rows(context, **changes)[0]
    for key in runner.LIMIT_KEYS:
        assert result[key] is expected and row[key] is expected


def test_only_the_final_agent_can_be_flagged(context, monkeypatch):
    original = runner.HopRecorder._final

    def cut_off(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        self.hops[-1]["gen_ids"] = [50] * BUDGET
        return result

    monkeypatch.setattr(runner.HopRecorder, "_final", cut_off)
    result = run_results(context, [0])[0]
    assert [result[key] for key in runner.LIMIT_KEYS] == [False, False, True]


def test_hit_token_limit_and_limit_flags():
    assert runner.hit_token_limit([5, 6, 7], 3, {9})
    assert not runner.hit_token_limit([5, 6, 9], 3, {9})   # the last allowed token was the stop token
    assert not runner.hit_token_limit([5, 6], 3, {9})
    assert not runner.hit_token_limit([], 3, {9})
    assert runner.limit_flags([{"gen_ids": [5, 6, 7]}], 3, {9}) == {
        "hit_limit_agent0": True, "hit_limit_agent1": None, "hit_limit_agent2": None}


def test_a_repeat_run_gives_the_same_outputs(context):
    for _ in range(2):
        run(context, [1], arm="random")
    first, second = rows(context, arm="random")
    assert [agent["output"] for agent in first["agents"]] == [agent["output"] for agent in second["agents"]]


def test_rope_types_that_depend_on_the_position_are_refused():
    runner.check_rope_type(SimpleNamespace(rope_parameters={"rope_type": "default"}))
    runner.check_rope_type(SimpleNamespace(rope_parameters={"rope_type": "llama3"}))
    runner.check_rope_type(SimpleNamespace(rope_scaling=None))
    for config in (SimpleNamespace(rope_parameters={"rope_type": "dynamic"}),
                   SimpleNamespace(rope_scaling={"type": "longrope"})):
        with pytest.raises(NotImplementedError, match="manual decode loop"):
            runner.check_rope_type(config)


def test_unsupported_params_raise_before_any_model_is_loaded(monkeypatch):
    monkeypatch.setattr(runner, "load_model_once", lambda name: pytest.fail("loaded a model"))
    with pytest.raises(NotImplementedError):
        runner.run_on_real_harness(params(dataset="squad"), [0], 0)


def test_run_on_real_harness_loads_once_and_passes_everything_on(monkeypatch):
    monkeypatch.setattr(runner, "load_model_once", lambda name: ("model", "tokenizer"))
    monkeypatch.setattr(runner, "load_data", lambda dataset: ["data of " + dataset])
    monkeypatch.setattr(runner, "run_plan", lambda plan, p, ids, seed, ctx: (plan.dataset, ids, seed, ctx))
    dataset, ids, seed, ctx = runner.run_on_real_harness(params(), [5], 3)
    assert (dataset, ids, seed, ctx.model, ctx.data) == ("hotpotqa", [5], 3, "model", ["data of hotpotqa"])


def test_a_model_is_loaded_once_and_replaced_by_the_next(monkeypatch):
    import run
    import transformers

    loaded = []

    def fake_load(name, _device):
        loaded.append(name)
        return name + " model", name + " tokenizer"

    default_rope = SimpleNamespace(rope_parameters={"rope_type": "default"})
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda name: default_rope)
    monkeypatch.setattr(run, "load_model", fake_load)
    monkeypatch.setattr(runner, "_loaded", {"name": None, "model": None, "tokenizer": None})
    runner.load_model_once("first")
    assert runner.load_model_once("first") == ("first model", "first tokenizer")
    assert runner.load_model_once("second") == ("second model", "second tokenizer")
    assert loaded == ["first", "second"]


def test_load_data_uses_the_validation_split_with_gold_titles(monkeypatch):
    import run

    calls = []

    def fake_load(dataset, split, with_gold_titles):
        calls.append((dataset, split, with_gold_titles))
        return ["sample"]

    monkeypatch.setattr(run, "load_dataset_samples", fake_load)
    runner.load_data.cache_clear()
    assert runner.load_data("hotpotqa") == ["sample"]
    runner.load_data.cache_clear()
    assert calls == [("hotpotqa", "validation", True)]


def test_models_that_share_a_short_name_get_different_folders():
    assert runner.short_model_name("org/model") != runner.short_model_name("other/model")
    assert runner.short_model_name("org/model").startswith("model_")


def test_log_rows_round_trip(tmp_path):
    path = tmp_path / "new" / "log.jsonl"
    assert runner.read_log(path) == []
    runner.append_log(path, {"qid": 1, "text": "Beyoncé"})
    runner.append_log(path, {"qid": 2})
    assert [row["qid"] for row in runner.read_log(path)] == [1, 2]
    assert runner.read_log(path)[0]["text"] == "Beyoncé"


def test_result_summary_keeps_article_id_only_when_there_is_one():
    from harness.condition_runner import result_summary
    base = {"score": 1, "hit_limit_agent0": False, "hit_limit_agent1": None, "hit_limit_agent2": None}
    assert "article_id" not in result_summary(dict(base))
    assert "article_id" not in result_summary(dict(base, article_id=None))
    assert result_summary(dict(base, article_id="abc"))["article_id"] == "abc"
