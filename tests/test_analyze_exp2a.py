"""scripts/analyze_exp2a.py on hand-made summaries."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_exp2a as ae  # noqa: E402


def test_spearman_by_hand():
    assert ae.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert ae.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert abs(ae.spearman([1, 2, 2, 3], [1, 2, 3, 4]) - 0.9486832980505138) < 1e-9
    assert ae.spearman([1, 1, 1], [1, 2, 3]) != ae.spearman([1, 1, 1], [1, 2, 3])      # nan


def write_summaries(tmp, stem, intact_mass, zeroed_mass, below, layers=3, heads=2):
    base = {"n_questions": 5, "damaged_fraction_of_keys_mean": 0.1}
    intact = dict(base, mass_damaged_mean=intact_mass, predicted_zero_capture_mean=zeroed_mass,
                  predicted_zero_capture_per_layer_head=[[zeroed_mass] * heads] * layers,
                  mass_damaged_per_layer_head=[[intact_mass] * heads] * layers,
                  mass_damaged_per_layer=[intact_mass] * layers, frac_below_zero_kept_per_layer=below,
                  kept_logit_quantiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99],
                  kept_logit_quantiles_per_layer=[[-3, -2, -1, 0.5, 1, 2, 3]] * layers)
    zeroed = dict(base, mass_damaged_mean=zeroed_mass, mass_damaged_per_layer=[zeroed_mass * (i + 1) / 2 for i in range(layers)])
    (tmp / f"{stem}_hotpotqa_intact10_logits.summary.json").write_text(json.dumps(intact))
    (tmp / f"{stem}_hotpotqa_zeroed10.summary.json").write_text(json.dumps(zeroed))


def test_main_reports_the_pre_registered_order_and_correlation(tmp_path, capsys):
    write_summaries(tmp_path, "Mistral-7B-Instruct-v0.3", 0.13, 0.45, [0.2, 0.3, 0.4])
    write_summaries(tmp_path, "Qwen2.5-7B-Instruct", 0.13, 0.30, [0.15, 0.25, 0.35])
    write_summaries(tmp_path, "Qwen3-8B", 0.14, 0.01, [0.01, 0.02, 0.03])
    out_json = tmp_path / "out.json"
    assert ae.main(["--dir", str(tmp_path), "--json", str(out_json)]) == 0
    text = capsys.readouterr().out
    assert "P1" in text and "MET" in text.split("P1")[1].splitlines()[0]
    assert "NOT MET" not in text.split("P1")[1].splitlines()[0]
    data = json.loads(out_json.read_text())
    assert data["P1"] is True and data["rho"] > 0.5
    assert abs(data["rows"]["Mistral-7B"]["ratio"] - 0.45 / 0.13) < 1e-9


def test_a_summary_without_the_distribution_is_refused(tmp_path, capsys):
    (tmp_path / "Qwen2.5-7B-Instruct_hotpotqa_intact10_logits.summary.json").write_text(
        json.dumps({"n_questions": 1, "mass_damaged_mean": 0.1}))
    (tmp_path / "Qwen2.5-7B-Instruct_hotpotqa_zeroed10.summary.json").write_text(json.dumps({"mass_damaged_mean": 0.2}))
    assert ae.main(["--dir", str(tmp_path)]) == 1
    assert "predates the logit distribution" in capsys.readouterr().out


def test_three_added_models_extend_the_table_without_changing_the_pre_registered_p1_p2(tmp_path, capsys):
    write_summaries(tmp_path, "Mistral-7B-Instruct-v0.3", 0.13, 0.45, [0.2, 0.3, 0.4])
    write_summaries(tmp_path, "Qwen2.5-7B-Instruct", 0.13, 0.30, [0.15, 0.25, 0.35])
    write_summaries(tmp_path, "Qwen3-8B", 0.14, 0.01, [0.01, 0.02, 0.03])
    write_summaries(tmp_path, "Llama-3.1-8B-Instruct", 0.12, 0.40, [0.3, 0.2, 0.1])
    write_summaries(tmp_path, "Qwen2.5-14B-Instruct", 0.12, 0.25, [0.2, 0.3, 0.4])
    write_summaries(tmp_path, "OLMo-2-1124-7B-Instruct", 0.12, 0.02, [0.01, 0.02, 0.03])
    out_json = tmp_path / "out6.json"
    assert ae.main(["--dir", str(tmp_path), "--json", str(out_json)]) == 0
    text = capsys.readouterr().out
    for name in ("Llama-3.1-8B", "Qwen2.5-14B", "OLMo-2-7B"):
        assert name in text
    assert "exploratory" in text
    data = json.loads(out_json.read_text())
    assert set(data["rows"]) == set(ae.MODELS) and data["P1"] is True
    three = tmp_path / "three"
    three.mkdir()
    for stem in ("Mistral-7B-Instruct-v0.3", "Qwen2.5-7B-Instruct", "Qwen3-8B"):
        for f in tmp_path.glob(f"{stem}_*"):
            (three / f.name).write_text(f.read_text())
    out3 = tmp_path / "out3.json"
    ae.main(["--dir", str(three), "--json", str(out3)])
    assert abs(json.loads(out3.read_text())["rho"] - data["rho"]) < 1e-12      # the registered rho ignores the added models
