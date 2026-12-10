"""2WikiMultihopQA through the fan-in and delegation layouts (batch 3). Fake dataset objects: CPU only, no download."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness.condition_plan import make_plan  # noqa: E402
from harness.condition_runner import condition_log_path  # noqa: E402


def item(i):
    titles = [f"T{i}_{j}" for j in range(10)]
    return {"question": f"q{i}?", "answer": f"a{i}",
            "context": {"title": titles, "sentences": [[f"sentence {j}."] for j in range(10)]},
            "supporting_facts": {"title": [titles[2], titles[7], titles[2]], "sent_id": [0, 0, 1]}}


class FakeDS(dict):
    pass


@pytest.fixture
def fake_datasets(monkeypatch):
    import datasets
    calls = []

    def fake_load(name, *args, **kwargs):
        calls.append(name)
        return FakeDS(validation=[item(i) for i in range(5)])
    monkeypatch.setattr(datasets, "load_dataset", fake_load)
    from harness import fanin_runner
    fanin_runner.load_fanin_data.cache_clear()
    yield calls
    fanin_runner.load_fanin_data.cache_clear()


def test_structured_2wiki_loader_reads_the_2wiki_repo_and_keeps_passages_apart(fake_datasets):
    from lakv.recursive_pipeline import load_structured
    data = load_structured("2wikimultihopqa")
    assert fake_datasets == ["framolfese/2WikiMultihopQA"] and len(data) == 5
    assert data[0]["question"] == "q0?" and data[0]["answer"] == "a0" and len(data[0]["passages"]) == 10
    assert data[0]["passages"][3].startswith("[T0_3] ")


def test_unknown_dataset_is_refused():
    from lakv.recursive_pipeline import load_structured
    with pytest.raises(ValueError, match="no structured loader"):
        load_structured("gsm8k")


def test_fanin_data_is_cached_per_dataset(fake_datasets):
    from harness.fanin_runner import load_fanin_data
    a, b = load_fanin_data("2wikimultihopqa"), load_fanin_data("2wikimultihopqa")
    assert a is b
    assert fake_datasets == ["framolfese/2WikiMultihopQA"]


def test_delegation_v2_2wiki_gold_passages_follow_supporting_titles(fake_datasets):
    from harness.delegation_runner import load_delegation_v2_data
    data = load_delegation_v2_data("2wikimultihopqa")
    assert [p[:6] for p in data[1]["gold_passages"]] == ["[T1_2]", "[T1_7]"]   # distinct titles, passage order
    assert "framolfese/2WikiMultihopQA" in fake_datasets


def fanin_params(**changes):
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "2wiki", "layout": "fanin", "relay": "cache", "arm": "real",
            "prompt_template": "v2_neutral_c", "max_new_tokens": 448, "few_shot": 0}
    base.update(changes)
    return base


@pytest.mark.parametrize("layout, arm", [("fanin", "real"), ("fanin", "merge_right_aligned"), ("delegation_v2", "real_sinks_only"),
                                         ("delegation_v2", "real_prefix"), ("delegation_v2", "none")])
def test_plans_for_2wiki_use_the_2wiki_dataset_name_and_their_own_logs(layout, arm):
    plan = make_plan(fanin_params(layout=layout, arm=arm))
    hot = make_plan(fanin_params(layout=layout, arm=arm, dataset="hotpotqa"))
    assert plan.dataset == "2wikimultihopqa"
    root = Path("logs")
    assert condition_log_path(plan, 0, root) != condition_log_path(hot, 0, root)
    assert "2wikimultihopqa" in condition_log_path(plan, 0, root).name


def test_k_children_works_on_2wiki():
    assert make_plan(fanin_params(n_children=3)).n_children == 3
