"""scripts/am.py on a tiny random Qwen2-style model and a character tokenizer. CPU only, no real weights."""
import json
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import attention_mass as am  # noqa: E402
from arm_parity_fakes import STOP_IDS, TemplateTokenizer, build_probe_context, fake_question  # noqa: E402
from lakv.pipeline import neutral_prompt_set  # noqa: E402

SYSTEMS = tuple(neutral_prompt_set("hotpotqa", "b1")[:2])
SENDER_TOKENS = 6


@pytest.fixture(scope="module")
def tiny():
    model, tokenizer, _special = build_probe_context("qwen")
    model.set_attn_implementation("eager")
    return model, tokenizer


def fake_kv(length=10, layers=2, heads=2, dim=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return tuple((torch.randn(1, heads, length, dim, generator=generator) + 1.0,
                  torch.randn(1, heads, length, dim, generator=generator) + 1.0) for _ in range(layers))


# ── damage ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_zeroed_zeros_the_last_part_and_keeps_the_length():
    kv = fake_kv(10)
    damaged, info, hidden = am.damage_cache(kv, "zeroed", 20)
    assert damaged[0][0].shape[2] == 10
    assert (info["modified_start"], info["modified_end"], info["n_modified"]) == (8, 10, 2)
    assert damaged[0][0][:, :, 8:].abs().sum() == 0 and damaged[1][1][:, :, 8:].abs().sum() == 0
    assert torch.equal(damaged[0][0][:, :, :8], kv[0][0][:, :, :8])
    assert not hidden.any()


def test_padded_appends_zero_positions():
    kv = fake_kv(8)
    damaged, info, hidden = am.damage_cache(kv, "padded", 20)
    # the zeros are 20% of the final cache: 2 of 10
    assert damaged[0][0].shape[2] == 10 and info["n_modified"] == 2
    assert (info["modified_start"], info["modified_end"]) == (8, 10)
    assert damaged[0][1][:, :, 8:].abs().sum() == 0
    assert hidden.shape[0] == 10 and not hidden.any()


def test_masked_hides_exactly_the_zeroed_slots():
    damaged, info, hidden = am.damage_cache(fake_kv(10), "masked", 30)
    assert hidden.tolist() == [False] * 7 + [True] * 3
    assert damaged[0][0][:, :, 7:].abs().sum() == 0


def test_intact_keeps_the_content_and_marks_the_zeroed_range():
    kv = fake_kv(10)
    kept, info, hidden = am.damage_cache(kv, "intact", 20)
    _zeroed, info_zeroed, _h = am.damage_cache(kv, "zeroed", 20)
    assert all(torch.equal(a, b) for layer, ref in zip(kept, kv) for a, b in zip(layer, ref))
    assert (info["modified_start"], info["modified_end"]) == (info_zeroed["modified_start"], info_zeroed["modified_end"])
    assert info["condition"] == "intact" and not hidden.any()
    assert am.damaged_slots_of(info).tolist() == [False] * 8 + [True] * 2


def test_intact_condition_measures_real_slots(tiny):
    intact = measure(tiny, "intact")
    zeroed = measure(tiny, "zeroed")
    assert intact["n_hidden"] == 0 and intact["damaged_start"] == zeroed["damaged_start"]
    assert intact["mass_damaged"] != zeroed["mass_damaged"]   # the content differs, so the weights do
    assert intact["mass_total"][0] == pytest.approx([1.0] * 4, abs=1e-4)


def test_damage_does_not_change_the_input():
    kv = fake_kv(10)
    before = kv[0][0].clone()
    am.damage_cache(kv, "zeroed", 50)
    assert torch.equal(kv[0][0], before)


def test_damage_rejects_bad_condition_and_pct():
    with pytest.raises(ValueError):
        am.damage_cache(fake_kv(), "shuffled", 20)
    for pct in (0, 100):
        with pytest.raises(ValueError):
            am.damage_cache(fake_kv(), "zeroed", pct)


def test_damaged_slots_of_ignores_the_mask():
    _kv, info, hidden = am.damage_cache(fake_kv(10), "zeroed", 20)
    assert am.damaged_slots_of(info).tolist() == [False] * 8 + [True] * 2
    _kv, info_masked, hidden_masked = am.damage_cache(fake_kv(10), "masked", 20)
    assert am.damaged_slots_of(info_masked).tolist() == hidden_masked.tolist()


# ── mass ────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_mass_on_by_hand():
    weights = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.0, 0.25, 0.25]])   # 2 heads, 3 cache slots + 1 own token
    damaged = torch.tensor([False, True, False])
    assert am.mass_on(weights, damaged).tolist() == pytest.approx([0.2, 0.0])


def test_mass_on_rejects_a_mask_longer_than_the_keys():
    with pytest.raises(ValueError):
        am.mass_on(torch.ones(1, 3), torch.ones(4, dtype=torch.bool))


def test_split_mass_adds_up():
    weights = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    on_damaged, rest, own, total = am.split_mass(weights, torch.tensor([False, True, False]))
    assert on_damaged.item() == pytest.approx(0.2)
    assert rest.item() == pytest.approx(0.4)
    assert own.item() == pytest.approx(0.4)
    assert total.item() == pytest.approx(1.0)


# ── the model ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_chat_ids_and_question_only(tiny):
    _model, tokenizer = tiny
    ids, text = am.chat_ids(tokenizer, "SYS", "USER", False)
    assert text.startswith("<|im_start|>system\nSYS") and text.endswith("<|im_start|>assistant\n")
    assert ids == tokenizer(text, add_special_tokens=False)["input_ids"]
    assert am.question_only(fake_question(2)).startswith("Question: Where does Beta 2 live?")
    assert am.question_only("no marker here") == "no marker here"


def test_sender_cache_holds_prompt_answer_and_stop_token(tiny):
    model, tokenizer = tiny
    stop = tokenizer.eos_token_id
    kv, prompt_text, answer = am.sender_cache(model, tokenizer, SYSTEMS[0], fake_question(1), SENDER_TOKENS, stop)
    prompt_length = len(am.chat_ids(tokenizer, SYSTEMS[0], fake_question(1))[0])
    length = kv[0][0].shape[2]
    assert prompt_length < length <= prompt_length + SENDER_TOKENS + 1
    assert len(kv) == 2 and prompt_text.endswith("assistant\n") and isinstance(answer, str)


def test_last_token_weights_are_distributions_over_all_keys(tiny):
    model, tokenizer = tiny
    kv = fake_kv(12, layers=2, heads=2, dim=8)
    receiver_ids = tokenizer("hello there", add_special_tokens=False)["input_ids"]
    weights = am.last_token_weights(model, receiver_ids, kv, torch.zeros(12, dtype=torch.bool))
    assert len(weights) == 2
    assert weights[0].shape == (4, 12 + len(receiver_ids))   # 4 query heads, one weight per key
    for layer in weights:
        assert layer.sum(dim=1).tolist() == pytest.approx([1.0] * 4, abs=1e-4)


def test_a_hidden_slot_gets_no_attention_and_an_open_one_does(tiny):
    model, tokenizer = tiny
    kv = fake_kv(12, layers=2, heads=2, dim=8)
    receiver_ids = tokenizer("hello there", add_special_tokens=False)["input_ids"]
    slots = torch.zeros(12, dtype=torch.bool)
    slots[8:] = True
    open_weights = am.last_token_weights(model, receiver_ids, kv, torch.zeros(12, dtype=torch.bool))
    hidden_weights = am.last_token_weights(model, receiver_ids, kv, slots)
    for open_layer, hidden_layer in zip(open_weights, hidden_weights):
        assert am.mass_on(open_layer, slots).min() > 0.01
        assert am.mass_on(hidden_layer, slots).max() < 1e-6
        assert hidden_layer.sum(dim=1).tolist() == pytest.approx([1.0] * 4, abs=1e-4)   # the rest renormalises


def test_sdpa_attention_is_refused_with_a_clear_message():
    model, _tokenizer, _special = build_probe_context("qwen")
    model.set_attn_implementation("sdpa")
    kv = fake_kv(6, layers=2, heads=2, dim=8)
    with pytest.raises(RuntimeError, match="eager"):
        am.last_token_weights(model, [10, 11, 12], kv, torch.zeros(6, dtype=torch.bool))


def measure(tiny, condition, pct=25):
    model, tokenizer = tiny
    return am.measure_question(model, tokenizer, {"question": fake_question(1)}, SYSTEMS, condition, pct, SENDER_TOKENS)


def test_measure_question_row(tiny):
    row = measure(tiny, "zeroed")
    assert row["condition"] == "zeroed" and row["pct"] == 25
    assert len(row["mass_damaged"]) == 2 and len(row["mass_damaged"][0]) == 4
    assert row["n_damaged"] == row["damaged_end"] - row["damaged_start"] > 0
    assert row["n_hidden"] == 0
    assert row["damaged_end"] == row["cache_length"]
    for layer, total in zip(row["mass_damaged"], row["mass_total"]):
        assert all(0 <= value <= 1 for value in layer)
        assert total == pytest.approx([1.0] * 4, abs=1e-4)
    assert row["receiver_prompt"].endswith("assistant\n") and "Question: Where does Beta 1 live?" in row["receiver_prompt"]
    assert "Context:" not in row["receiver_prompt"]   # the receiver sees no passages


def test_captured_logits_reproduce_the_attention_weights(tiny):
    model, tokenizer = tiny
    row = am.measure_question(model, tokenizer, {"question": fake_question(1)}, SYSTEMS, "intact", 25, SENDER_TOKENS,
                              logits=True)
    assert len(row["logit_stats"]) == 2 and len(row["mass_slot0"]) == 2
    stop_id = tokenizer.eos_token_id
    kv, _p, _t = am.sender_cache(model, tokenizer, SYSTEMS[0], fake_question(1), SENDER_TOKENS, stop_id)
    damaged_kv, info, hidden = am.damage_cache(kv, "intact", 25)
    receiver_ids, _ = am.chat_ids(tokenizer, SYSTEMS[1], am.question_only(fake_question(1)))
    receiver_ids = am.strip_leading_bos(receiver_ids, getattr(tokenizer, "bos_token_id", None))
    weights, logits = am.last_token_weights(model, receiver_ids, damaged_kv, hidden, capture_logits=True)
    for w, l in zip(weights, logits):
        assert torch.allclose(torch.softmax(l[:, :w.shape[1]], dim=-1), w.cpu(), atol=1e-4)


def test_partition_stats_by_hand():
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0], [2.0, 0.0, -1.0, 1.0]])
    damaged = torch.tensor([False, True, True])        # 3 cache slots, 1 receiver token; zeroing replaces slots 1-2
    stats = am.partition_stats(logits, damaged, n_keys=4)
    assert stats["log_m"] == pytest.approx(torch.log(torch.tensor(2.0)).item())
    # head 0: kept keys 0 and 3, Z_kept = 2, predicted = 2 / (2 + 2)
    assert stats["predicted_zero_capture"][0] == pytest.approx(0.5)
    z_kept = torch.exp(torch.tensor(2.0)) + torch.exp(torch.tensor(1.0))
    assert stats["predicted_zero_capture"][1] == pytest.approx((2 / (2 + z_kept)).item())
    assert stats["max_logit"] == pytest.approx([0.0, 2.0])


def test_intact_logits_predict_the_zeroed_runs_layer0_capture_exactly(tiny):
    """X1's core identity: at layer 0 the receiver's query does not depend on the cache, so the attention a zeroed slot
    gets is m / (m + Z_kept) computed from the INTACT run's logits."""
    model, tokenizer = tiny
    intact = am.measure_question(model, tokenizer, {"question": fake_question(1)}, SYSTEMS, "intact", 25, SENDER_TOKENS,
                                 logits=True)
    zeroed = measure(tiny, "zeroed")
    predicted = intact["logit_stats"][0]["predicted_zero_capture"]
    assert zeroed["mass_damaged"][0] == pytest.approx(predicted, abs=1e-4)


def test_logit_probe_only_reads_the_intact_run(tiny):
    model, tokenizer = tiny
    with pytest.raises(ValueError, match="intact"):
        am.measure_question(model, tokenizer, {"question": fake_question(1)}, SYSTEMS, "zeroed", 25, SENDER_TOKENS,
                            logits=True)


def test_summary_carries_the_predicted_capture_and_stem_marks_logits(tiny):
    model, tokenizer = tiny
    rows = [am.measure_question(model, tokenizer, {"question": fake_question(i)}, SYSTEMS, "intact", 25, SENDER_TOKENS,
                                logits=True) for i in (1, 2)]
    summary = am.summarize(rows)
    assert len(summary["predicted_zero_capture_per_layer"]) == 2
    assert 0.0 <= summary["predicted_zero_capture_mean"] <= 1.0
    assert len(summary["mass_slot0_per_layer_head"]) == 2
    assert am.output_stem("Qwen/X", "hotpotqa", "intact", 20, logits=True) == "X_hotpotqa_intact20_logits"


def test_capture_restores_softmax():
    import torch.nn.functional as F
    original = F.softmax
    with am.capture_attention_logits() as capture:
        F.softmax(torch.zeros(1, 2, 3, 4), dim=-1)
    assert F.softmax is original and len(capture.rows) == 1 and capture.rows[0].shape == (2, 4)


def test_masked_condition_has_no_mass_where_zeroed_has_some(tiny):
    zeroed = measure(tiny, "zeroed")
    masked = measure(tiny, "masked")
    assert masked["n_hidden"] == masked["n_damaged"] > 0
    assert max(max(layer) for layer in masked["mass_damaged"]) < 1e-6
    assert min(min(layer) for layer in zeroed["mass_damaged"]) > 0.01
    assert masked["mass_total"][0] == pytest.approx([1.0] * 4, abs=1e-4)


def test_padded_condition_lengthens_the_cache(tiny):
    zeroed = measure(tiny, "zeroed")
    padded = measure(tiny, "padded")
    assert padded["n_hidden"] == 0
    assert padded["damaged_start"] == padded["cache_length"] - padded["n_damaged"]
    assert padded["cache_length"] > zeroed["cache_length"] - 1   # the same sender, longer cache after padding
    assert min(min(layer) for layer in padded["mass_damaged"]) > 0.01


# ── summary and files ───────────────────────────────────────────────────────────────────────────────────────────

def fake_row(values, own, total=1.0, fraction=0.1):
    return {"condition": "zeroed", "pct": 20, "mass_damaged": values, "mass_own_prompt": own,
            "mass_total": [[total, total] for _ in values], "damaged_fraction_of_keys": fraction}


def test_mean_matrix_and_summarize_by_hand():
    rows = [fake_row([[0.2, 0.4], [0.0, 0.2]], [[0.1, 0.1], [0.1, 0.1]], fraction=0.1),
            fake_row([[0.4, 0.4], [0.2, 0.2]], [[0.3, 0.3], [0.3, 0.3]], total=1.0001, fraction=0.3)]
    matrix = am.mean_matrix(rows, "mass_damaged")
    assert matrix[0] == pytest.approx([0.3, 0.4])
    assert matrix[1] == pytest.approx([0.1, 0.2])
    summary = am.summarize(rows)
    assert summary["n_questions"] == 2
    assert summary["mass_damaged_per_layer"] == pytest.approx([0.35, 0.15])
    assert summary["mass_damaged_mean"] == pytest.approx(0.25)
    assert summary["mass_own_prompt_per_layer"] == pytest.approx([0.2, 0.2])
    assert summary["damaged_fraction_of_keys_mean"] == pytest.approx(0.2)
    assert summary["max_total_mass_error"] == pytest.approx(0.0001)


def test_summarize_needs_rows():
    with pytest.raises(ValueError):
        am.summarize([])


def test_output_stem():
    assert am.output_stem("Qwen/Qwen2.5-7B-Instruct", "hotpotqa", "masked", 20) == "Qwen2.5-7B-Instruct_hotpotqa_masked20"


def test_run_writes_one_row_per_question_and_a_summary(tiny, tmp_path):
    model, tokenizer = tiny
    samples = [(0, {"question": fake_question(0), "answer": "x"}), (7, {"question": fake_question(1), "answer": "y"})]
    out = str(tmp_path / "out" / "stem.jsonl")
    rows, summary = am.run(model, tokenizer, samples, SYSTEMS, "zeroed", 25, out, {"model": "tiny", "seed": 0}, SENDER_TOKENS)
    assert len(rows) == 2 and summary["n_questions"] == 2
    lines = [json.loads(line) for line in open(out)]
    assert [line["qid"] for line in lines] == [0, 7]
    assert lines[0]["model"] == "tiny" and lines[0]["gold"] == "x"
    assert "sender_text" in lines[0] and "receiver_prompt" in lines[0]
    saved = json.load(open(out.replace(".jsonl", ".summary.json")))
    assert saved["meta"] == {"model": "tiny", "seed": 0}
    assert saved["max_total_mass_error"] < 1e-3


def test_parse_args_defaults_and_choices():
    args = am.parse_args(["--model", "m", "--dataset", "hotpotqa", "--condition", "masked"])
    assert (args.n, args.pct, args.template) == (20, 20, "v2_neutral_b")
    with pytest.raises(SystemExit):
        am.parse_args(["--model", "m", "--dataset", "hotpotqa", "--condition", "real"])


def test_load_samples_takes_the_first_test_questions(monkeypatch):
    import harness.condition_runner as runner
    monkeypatch.setattr(runner, "load_data", lambda name: [{"question": f"q{i}", "answer": i} for i in range(400)])
    samples = am.load_samples("hotpotqa", 3)
    assert [qid for qid, _ in samples] == [0, 1, 2]
    assert samples[2][1]["question"] == "q2"


def test_antikey_fill_sets_negated_mean_and_keeps_values():
    import torch
    from scripts.attention_mass import antikey_fill
    k = torch.arange(2 * 1 * 6 * 2, dtype=torch.float32).reshape(1, 2, 6, 2)
    v = torch.randn(1, 2, 6, 2)
    out = antikey_fill(((k, v),), start=4, end=6, scale=2.0, window=2)
    ok, ov = out[0]
    want = -2.0 * k[:, :, 2:4, :].mean(dim=2, keepdim=True)
    assert torch.allclose(ok[:, :, 4:6, :], want.expand(1, 2, 2, 2))
    assert torch.equal(ok[:, :, :4, :], k[:, :, :4, :])
    assert torch.equal(ov, v)
    assert torch.equal(k, torch.arange(24, dtype=torch.float32).reshape(1, 2, 6, 2))  # input not modified


def test_antikey_condition_scores_below_zero_key_for_aligned_query():
    import torch
    from scripts.attention_mass import antikey_fill
    k = torch.ones(1, 1, 8, 4) + 0.1 * torch.randn(1, 1, 8, 4)
    q = torch.ones(4)
    out = antikey_fill(((k, torch.zeros_like(k)),), start=6, end=8, scale=1.0)[0][0]
    assert (out[0, 0, 6:8] @ q < 0).all()   # a zero key would score exactly 0


# ── Experiment 2 part A: the real-key logit distribution against 0 (RESULTS_LOG R-095) ──────────────────────────

def test_partition_stats_logit_distribution_by_hand():
    # 1 head; cache of 6 slots, the last 2 are the slots zeroing would replace; 2 receiver tokens follow
    logits = torch.tensor([[-2.0, -1.0, 1.0, 3.0, -4.0, 2.0, 0.5, 0.5]])
    damaged = torch.tensor([False, False, False, False, True, True])
    stats = am.partition_stats(logits, damaged, n_keys=8)
    assert stats["frac_below_zero_kept"] == [0.5]          # kept cache logits: -2, -1, 1, 3 -> two below 0
    assert stats["frac_below_zero_damaged"] == [0.5]       # damaged-range real logits: -4, 2
    q = stats["kept_logit_quantiles"]
    assert len(q) == len(am.LOGIT_QUANTILES)
    assert q[3] == pytest.approx(0.0)                      # median of -2, -1, 1, 3
    assert q == sorted(q)


def test_partition_stats_distribution_is_nan_when_a_group_is_empty():
    logits = torch.zeros(2, 5)
    stats = am.partition_stats(logits, torch.zeros(3, dtype=torch.bool), n_keys=5)
    assert all(math.isnan(x) for x in stats["frac_below_zero_damaged"])
    assert stats["frac_below_zero_kept"] == [0.0, 0.0]


def test_summary_carries_the_logit_distribution(tiny):
    model, tokenizer = tiny
    rows = [am.measure_question(model, tokenizer, {"question": fake_question(1)}, SYSTEMS, "intact", 25, SENDER_TOKENS,
                                logits=True)]
    summary = am.summarize(rows)
    n_layers = len(rows[0]["mass_damaged"])
    assert len(summary["frac_below_zero_kept_per_layer"]) == n_layers
    assert all(0.0 <= x <= 1.0 for x in summary["frac_below_zero_kept_per_layer"])
    assert len(summary["kept_logit_quantiles_per_layer"]) == n_layers
    assert summary["kept_logit_quantiles"] == am.LOGIT_QUANTILES
    assert len(summary["frac_below_zero_kept_per_layer_head"][0]) == len(rows[0]["mass_damaged"][0])
