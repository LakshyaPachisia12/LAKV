"""d3_capped_hops and d3_relayed_hops must be in the COMPLETED cell summary (experiment_results.json), not only in the running
checkpoint summary: the capped-hop count decides the penalty question of docs/PROTOCOL_V2.md, section 6."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, TemplateTokenizer, fake_question  # noqa: E402
from harness.arm_parity import force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.evaluator import Evaluator, d3_hop_counts  # noqa: E402
from lakv.protocol import ProtocolSwitches  # noqa: E402

DATA = [{"question": fake_question(i), "answer": "Paris"} for i in range(2)]


def test_d3_hop_counts_counts_capped_and_relayed_turns_and_is_empty_without_d3_data():
    samples = [{"d3": [{"capped": True}, {"capped": False}]}, {"d3": [{"capped": True}, {"capped": True}]}]
    assert d3_hop_counts(samples) == {"d3_capped_hops": 3, "d3_relayed_hops": 4}
    assert d3_hop_counts([{"idx": 0}, {"idx": 1}]) == {}
    assert d3_hop_counts([]) == {}


def run_chain(tmp_path, switches, stop_step):
    model = make_tiny_model(VOCAB, STOP_IDS["qwen"])
    if stop_step is not None:
        force_stop_at_step(model, STOP_IDS["qwen"][0], stop_step)
    evaluator = Evaluator(model, TemplateTokenizer("qwen"), device="cpu", switches=switches)
    original = Evaluator._build_pipeline

    def small_budget(self, *args, **kwargs):
        pipe, kind = original(self, *args, **kwargs)
        pipe.config.intermediate_max_new_tokens = 3
        pipe.config.final_max_new_tokens = 3
        return pipe, kind

    Evaluator._build_pipeline = small_budget
    try:
        return evaluator.run_experiment(DATA, None, configs_to_run=["A_nopass"], n_samples=2,
                                        output_dir=str(tmp_path), dataset_name="hotpotqa", greedy=True)
    finally:
        Evaluator._build_pipeline = original


def test_the_completed_summary_carries_the_capped_hop_count_with_d3(tmp_path):
    results = run_chain(tmp_path, ProtocolSwitches(fix_d3=True), stop_step=None)
    summary = results["A_nopass"]["summary"]
    assert summary["status"] == "completed"
    assert summary["d3_capped_hops"] == 4 and summary["d3_relayed_hops"] == 4
    saved = json.loads((tmp_path / "experiment_results.json").read_text(encoding="utf-8"))
    assert saved["A_nopass"]["summary"]["d3_capped_hops"] == 4


def test_a_run_whose_turns_stop_by_themselves_counts_zero_capped_hops(tmp_path):
    results = run_chain(tmp_path, ProtocolSwitches(fix_d3=True), stop_step=1)
    summary = results["A_nopass"]["summary"]
    assert summary["d3_capped_hops"] == 0 and summary["d3_relayed_hops"] == 4


def test_without_d3_the_summary_has_no_d3_keys(tmp_path):
    summary = run_chain(tmp_path, ProtocolSwitches(), stop_step=None)["A_nopass"]["summary"]
    assert "d3_capped_hops" not in summary and "d3_relayed_hops" not in summary
