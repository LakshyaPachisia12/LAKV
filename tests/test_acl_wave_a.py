"""Wave A (docs/reassessment/RESULTS_LOG.md R-064): prune each child's cache before the fan-in merge. CPU only, tiny model.

The two checks the pre-registration leans on:
- p = 100% gives a merged cache bit-identical to the unpruned merge, and the same generated tokens;
- a kept key after pruning and merging equals the key the model computes for that token at its new position.
"""
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "tests", ROOT / "scripts", ROOT / "search"):
    sys.path.insert(0, str(_p))

import analyze_wave_a as wave  # noqa: E402
import estimate_hours  # noqa: E402
import export_prompts  # noqa: E402
import fanin_attention as fa  # noqa: E402
import run_matrix  # noqa: E402
import verify_acl_queue as verify  # noqa: E402
from harness.condition_plan import make_plan  # noqa: E402
from harness.fanin_arms import PRUNE_ARMS, PRUNE_PERCENTS, fanin_arm  # noqa: E402
from hp_common import load_frozen  # noqa: E402
from lakv.context_ablation import rope_shift_k_per_token, select_positions  # noqa: E402
from lakv.fanin_prune import merge_pruned_kv, random_seed  # noqa: E402
from lakv.recursive_pipeline import RecursiveKVPipeline, merge_extra_shifts  # noqa: E402
from test_fanin_v2 import make_pipe, passages, question  # noqa: E402
from test_fanin_runner import context, logged_rows, params, run_results  # noqa: E402,F401  (pytest fixture)

THETA = 1e6
MERGES = ("concat", "right_aligned")


def random_kv(lengths, n_layers=2, heads=2, dim=8, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return [tuple((torch.randn(1, heads, n, dim, generator=g).to(dtype), torch.randn(1, heads, n, dim, generator=g).to(dtype))
                  for _ in range(n_layers)) for n in lengths]


def same_cache(a, b):
    return len(a) == len(b) and all(torch.equal(k1, k2) and torch.equal(v1, v2) for (k1, v1), (k2, v2) in zip(a, b))


# ── which tokens are kept ───────────────────────────────────────────────────

def test_top_at_ten_percent_is_the_delegation_top10_selection():
    scores = torch.rand(60, generator=torch.Generator().manual_seed(0)).tolist()
    assert select_positions(60, 75, "top", scores, frac=0.10) == select_positions(60, 75, "top10", scores)


@pytest.mark.parametrize("mode", ["top", "random"])
def test_one_hundred_percent_keeps_every_position(mode):
    scores = torch.rand(40, generator=torch.Generator().manual_seed(1)).tolist()
    assert select_positions(40, 52, mode, scores, frac=1.0, seed=3) == list(range(52))


@pytest.mark.parametrize("frac", [0.10, 0.20, 0.30])
def test_random_keeps_as_many_tokens_as_top_and_always_the_sinks_and_the_answer(frac):
    scores = torch.rand(90, generator=torch.Generator().manual_seed(2)).tolist()
    top = select_positions(90, 100, "top", scores, frac=frac)
    rnd = select_positions(90, 100, "random", frac=frac, seed=11)
    assert len(top) == len(rnd) == 8 + math.ceil(frac * 90) + 10
    for keep in (top, rnd):
        assert keep[:8] == list(range(8)) and keep[-10:] == list(range(90, 100)) and keep == sorted(set(keep))
    assert rnd != top


def test_the_random_draw_depends_only_on_its_seed():
    a = select_positions(90, 100, "random", frac=0.2, seed=random_seed(0, "q one", 0, 0.2))
    assert a == select_positions(90, 100, "random", frac=0.2, seed=random_seed(0, "q one", 0, 0.2))
    assert a != select_positions(90, 100, "random", frac=0.2, seed=random_seed(0, "q one", 1, 0.2))
    assert a != select_positions(90, 100, "random", frac=0.2, seed=random_seed(0, "q two", 0, 0.2))


def test_random_needs_a_seed_and_frac_must_be_a_share():
    with pytest.raises(ValueError, match="seed"):
        select_positions(30, 40, "random", frac=0.2)
    for frac in (0.0, 1.5):
        with pytest.raises(ValueError, match="frac"):
            select_positions(30, 40, "top", [0.0] * 30, frac=frac)


# ── p = 100%: bit-identical to the unpruned merge ───────────────────────────

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("strategy", MERGES)
@pytest.mark.parametrize("lengths", [[7, 12], [9, 4, 15], [6, 11, 3, 8]])
def test_keeping_everything_is_bit_identical_to_the_unpruned_merge(lengths, strategy, dtype):
    kvs = random_kv(lengths, dtype=dtype)
    extra = merge_extra_shifts(strategy, lengths)
    full = RecursiveKVPipeline.merge_child_kv(kvs, rope_theta=THETA, extra_shifts=extra)
    pruned = merge_pruned_kv(kvs, [list(range(n)) for n in lengths], THETA, extra_shifts=extra)
    assert same_cache(full, pruned)


# ── shifted keys ────────────────────────────────────────────────────────────

KEEPS = [[0, 1, 2, 5, 9, 10, 11], [0, 1, 2, 3, 7, 8, 14], [0, 4, 6, 12, 13], [0, 1, 3, 10]]


def new_positions(strategy, keeps):
    """Where each child's kept tokens must sit, written out independently of merge_extra_shifts."""
    lengths = [len(k) for k in keeps]
    total = sum(lengths)
    if strategy == "concat":
        starts = [sum(lengths[:c]) for c in range(len(lengths))]
    else:
        starts = [total - n for n in lengths]
    return [torch.arange(start, start + n) for start, n in zip(starts, lengths)]


@pytest.mark.parametrize("strategy", MERGES)
@pytest.mark.parametrize("k", [2, 3, 4])
def test_every_kept_key_ends_up_rotated_to_exactly_its_new_position(strategy, k):
    lengths, keeps = [12, 15, 14, 11][:k], KEEPS[:k]
    raw = random_kv(lengths, seed=7)
    cached = [tuple((rope_shift_k_per_token(key, torch.arange(n), THETA), v) for key, v in kv)
              for kv, n in zip(raw, lengths)]
    kept_lengths = [len(x) for x in keeps]
    merged = merge_pruned_kv(cached, keeps, THETA, extra_shifts=merge_extra_shifts(strategy, kept_lengths))
    start = 0
    for c, positions in enumerate(new_positions(strategy, keeps)):
        n = len(keeps[c])
        for layer, (key, value) in enumerate(merged):
            want = rope_shift_k_per_token(raw[c][layer][0][:, :, keeps[c]], positions, THETA)
            assert torch.allclose(key[:, :, start:start + n], want, atol=1e-4), (c, layer)
            assert torch.equal(value[:, :, start:start + n], raw[c][layer][1][:, :, keeps[c]])
        start += n


@pytest.mark.parametrize("strategy", MERGES)
def test_shifted_keys_equal_the_keys_the_model_computes_at_the_new_positions(strategy):
    """Layer 0 keys depend only on the token and its position, so the model itself is the reference."""
    pipe = make_pipe()
    model, theta = pipe.model, pipe._get_rope_theta()
    g = torch.Generator().manual_seed(4)
    streams = [torch.randint(3, model.config.vocab_size, (n,), generator=g) for n in (12, 15, 14)]
    keeps = KEEPS[:3]

    def cache_of(ids, positions):
        with torch.no_grad():
            out = model(input_ids=ids.unsqueeze(0), position_ids=positions.unsqueeze(0), use_cache=True)
        return pipe._to_tuple(out.past_key_values)

    children = [cache_of(ids, torch.arange(len(ids))) for ids in streams]
    kept_lengths = [len(x) for x in keeps]
    merged = merge_pruned_kv(children, keeps, theta, extra_shifts=merge_extra_shifts(strategy, kept_lengths))
    start = 0
    for c, positions in enumerate(new_positions(strategy, keeps)):
        reference = cache_of(streams[c][keeps[c]], positions)[0][0]
        got = merged[0][0][:, :, start:start + len(keeps[c])]
        assert torch.allclose(got, reference, atol=1e-4), c
        # every child moved, so its unshifted keys must NOT match: the check above can fail
        assert not torch.allclose(children[c][0][0][:, :, keeps[c]], reference, atol=1e-4), c
        start += len(keeps[c])


def test_merge_pruned_refuses_bad_positions():
    kvs = random_kv([5, 6])
    for keeps in ([[0, 1]], [[1, 0], [0]], [[0, 0], [0]], [[0, 9], [0]], [[], [0]]):
        with pytest.raises(ValueError):
            merge_pruned_kv(kvs, keeps, THETA)


# ── the pipeline on a tiny model ────────────────────────────────────────────

def merged_cache_of(pipe, monkeypatch, children, strategy, **prune):
    """Run the merge arm and return (result, the cache the aggregator was given)."""
    seen = {}
    original = pipe._aggregate_with_findings

    def spy(q, merged, findings):
        seen["cache"] = tuple((k.clone(), v.clone()) for k, v in merged)
        return original(q, merged, findings)

    monkeypatch.setattr(pipe, "_aggregate_with_findings", spy)
    result = pipe.run_merge_from_saved(question(0), children, strategy, **prune)
    monkeypatch.undo()
    return result, seen["cache"]


@pytest.mark.parametrize("strategy", MERGES)
@pytest.mark.parametrize("k", [2, 4])
def test_the_hundred_percent_arm_reproduces_the_full_merge_token_for_token(monkeypatch, strategy, k):
    pipe = make_pipe(n_children=k)
    children = pipe.run(question(0), passages(0)).agents[:k]
    full, full_cache = merged_cache_of(pipe, monkeypatch, children, strategy)
    pruned, pruned_cache = merged_cache_of(pipe, monkeypatch, children, strategy, prune="top", prune_frac=1.0)
    assert same_cache(full_cache, pruned_cache)
    assert pruned.agents[-1]["gen_ids"] == full.agents[-1]["gen_ids"] and pruned.answer == full.answer


@pytest.mark.parametrize("mode", ["top", "random"])
@pytest.mark.parametrize("strategy", MERGES)
def test_a_pruned_run_logs_the_exact_kept_counts_and_restores_the_attention_backend(strategy, mode):
    pipe = make_pipe(n_children=4)
    children = pipe.run(question(0), passages(0)).agents[:4]
    backend = pipe.model.config._attn_implementation
    result = pipe.run_merge_from_saved(question(0), children, strategy, prune=mode, prune_frac=0.10)
    assert pipe.model.config._attn_implementation == backend
    log = result.audit_logs[0]
    assert log["prune"]["mode"] == mode and len(log["prune"]["per_child"]) == 4
    for counts, full, kept in zip(log["prune"]["per_child"], log["prune"]["full_cache_lens"], log["child_cache_lens"]):
        assert counts["context_kept"] == verify.expected_context_kept(counts["prompt_len"], 0.10)
        assert counts["answer_kept"] == full - counts["prompt_len"]
        assert kept == counts["relayed_tokens"] < full
    assert result.agents[-1]["relayed_cache_len"] == sum(log["child_cache_lens"])
    before = len(verify.failures)
    verify.check_prune_logs("arm", {0: {"audit_logs": result.audit_logs}}, 4, 0.10, mode)
    assert len(verify.failures) == before


def test_the_unpruned_merge_log_has_no_prune_entry_and_other_merges_cannot_be_pruned():
    pipe = make_pipe()
    children = pipe.run(question(0), passages(0)).agents[:2]
    assert "prune" not in pipe.run_merge_from_saved(question(0), children, "concat").audit_logs[0]
    with pytest.raises(ValueError, match="pruning is defined for"):
        pipe.run_merge_from_saved(question(0), children, "reencode", prune="top", prune_frac=0.2)


# ── arms, harness, cells ────────────────────────────────────────────────────

def test_prune_arms_replay_saved_children_and_have_distinct_log_names():
    for arm, (strategy, mode, percent) in PRUNE_ARMS.items():
        spec = fanin_arm(arm, "cache")
        assert (spec.merge, spec.prune, spec.prune_frac) == (strategy, mode, percent / 100)
        assert spec.uses_saved_children and not spec.needs_donor_pool
    names = {make_plan(params(arm=arm)).config_name for arm in PRUNE_ARMS}
    assert len(names) == len(PRUNE_ARMS)
    assert fanin_arm("merge_right_aligned", "cache").prune is None


def test_the_harness_runs_the_pruned_arms_after_the_real_arm(context):
    run_results(context, [0, 1], n_children=4)
    for arm in ("merge_concat", "merge_pruned100_concat", "merge_pruned20_right_aligned", "merge_random20_right_aligned"):
        run_results(context, [0, 1], arm=arm, n_children=4)
    rows = {arm: logged_rows(context, arm=arm, n_children=4)
            for arm in ("merge_concat", "merge_pruned100_concat", "merge_pruned20_right_aligned")}
    assert all(row["skip_reason"] is None for arm_rows in rows.values() for row in arm_rows)
    assert [r["agents"][-1]["gen_ids"] for r in rows["merge_pruned100_concat"]] == \
           [r["agents"][-1]["gen_ids"] for r in rows["merge_concat"]]
    assert all(r["audit_logs"][0]["prune"]["frac"] == 0.2 for r in rows["merge_pruned20_right_aligned"])


def test_the_arm_registries_list_every_prune_arm():
    assert set(export_prompts.PRUNE_ARM_NAMES) == set(PRUNE_ARMS)
    for arm in PRUNE_ARMS:
        assert estimate_hours.arm_kind(arm) == "real" and export_prompts.FACTS_KEY[arm] == "real"
    assert "20% of its prompt tokens" in export_prompts.FANIN_RELAY["merge_pruned20_concat"]
    assert "at random" in export_prompts.FANIN_RELAY["merge_random10_right_aligned"]


def wave_cells():
    with open(ROOT / "configs" / "matrix.yaml", encoding="utf-8") as f:
        return {c["id"]: c for c in yaml.safe_load(f)["cells"] if c["id"].startswith("wavea_")}


def test_wave_a_cells_cover_the_registered_questions_and_run_only_when_named():
    cells = wave_cells()
    assert len(cells) == 2 + 6 + 6
    assert all(c["optional"] and c["arms"][0] == "real" for c in cells.values())
    assert run_matrix.cell_question_ids(cells["wavea_dev_k4_qwen25"]) == list(range(400, 500))
    assert run_matrix.cell_question_ids(cells["wavea_smoke_k4_qwen25"]) == list(range(400, 410))
    for p in PRUNE_PERCENTS:
        for model in ("qwen25", "qwen3_8b"):
            confirm = cells[f"wavea_confirm_p{p}_k4_{model}"]
            assert run_matrix.cell_question_ids(confirm) == list(range(100, 400))
            assert confirm["overrides"] == {"n_children": 4}
            assert {f"merge_pruned{p}_right_aligned", f"merge_pruned{p}_concat", f"merge_random{p}_right_aligned",
                    "merge_right_aligned", "merge_concat", "real@text", "none"} <= set(confirm["arms"])
            assert cells[f"wavea_k3_p{p}_{model}"]["overrides"] == {"n_children": 3}


def test_the_harness_supports_every_arm_of_every_wave_a_cell():
    models = {"qwen25": "Qwen/Qwen2.5-7B-Instruct", "qwen3_8b": "Qwen/Qwen3-8B"}
    for cell in wave_cells().values():
        for arm in cell["arms"]:
            name, relay = run_matrix.split_arm(arm)
            settings = {k: v for k, v in load_frozen(models[cell["model"]], relay).items() if not k.startswith("_")}
            make_plan({"model": models[cell["model"]], "dataset": cell["dataset"], "layout": cell["layout"],
                       "relay": relay, "arm": name, **settings, **cell.get("overrides", {})})


@pytest.mark.parametrize("bad", [{"qid_range": [100, 150], "n": 300}, {"qid_range": [100, 399], "n": 300, "offset": 100}])
def test_a_qid_range_that_does_not_match_n_is_refused(bad):
    with pytest.raises(ValueError, match="qid_range"):
        run_matrix.cell_question_ids(dict(bad, id="x", dataset="hotpotqa"))


# ── analysis ────────────────────────────────────────────────────────────────

def test_the_selection_rule_takes_the_best_p_and_the_smaller_p_on_a_tie():
    assert wave.choose_p({10: 0.40, 20: 0.45, 30: 0.44}) == 20
    assert wave.choose_p({10: 0.45, 20: 0.45, 30: 0.44}) == 10
    assert wave.choose_p({10: 0.30, 20: 0.41, 30: 0.41}) == 20


def write_arm(root, cell, arm, correct):
    folder = root / "results" / "matrix" / cell
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / (arm.replace("@", "_") + ".jsonl"), "w", encoding="utf-8") as f:
        for qid, value in enumerate(correct):
            f.write(json.dumps({"qid": qid, "correct": value}) + "\n")


def test_select_writes_the_chosen_p_and_refuses_an_unfinished_cell(tmp_path, capsys):
    with pytest.raises(SystemExit, match="not complete"):
        wave.main(["select", "--root", str(tmp_path)])
    for arm in ["merge_concat", "merge_right_aligned"] + [f"merge_pruned{p}_{s}" for p in (10, 20, 30) for s in MERGES]:
        hits = 55 if arm == "merge_pruned20_right_aligned" else 40
        write_arm(tmp_path, wave.DEV_CELL, arm, [1] * hits + [0] * (100 - hits))
    wave.main(["select", "--root", str(tmp_path)])
    assert json.loads(wave.selected_path(tmp_path).read_text())["p"] == 20


def test_confirm_runs_the_registered_contrasts(tmp_path, capsys):
    cell = "wavea_confirm_p20_k4_qwen25"
    for arm in wave_cells()[cell]["arms"]:
        hits = 150 if arm == "merge_pruned20_right_aligned" else 120
        write_arm(tmp_path, cell, arm, [1] * hits + [0] * (300 - hits))
    wave.main(["confirm", "--root", str(tmp_path), "--p", "20"])
    out = capsys.readouterr().out
    for text in ("[PRIMARY] pruned vs full right_aligned", "S1 pruned concat vs pruned right_aligned",
                 "S2 pruned concat vs full concat", "[specificity]", "Holm-adjusted", "Qwen3-8B"):
        assert text in out


# ── attention entropy ───────────────────────────────────────────────────────

def test_entropies_are_one_when_attention_is_even_and_zero_when_it_is_all_on_one_key():
    even = fa.relay_entropies(torch.full((2, 10), 0.08), [2, 2, 2, 2])      # 8 relayed keys, 2 own
    assert even["entropy_keys"] == pytest.approx([1.0, 1.0]) and even["entropy_children"] == pytest.approx([1.0, 1.0])
    spike = torch.zeros(1, 10)
    spike[0, 3] = 1.0
    out = fa.relay_entropies(spike, [2, 2, 2, 2])
    assert out["entropy_keys"] == pytest.approx([0.0], abs=1e-9) and out["entropy_children"] == pytest.approx([0.0], abs=1e-9)


def test_entropy_over_keys_does_not_grow_just_because_there_are_more_keys():
    short = fa.relay_entropies(torch.full((1, 20), 0.05), [10, 10])
    long = fa.relay_entropies(torch.full((1, 80), 0.0125), [20, 20, 20, 20])
    assert short["entropy_keys"] == pytest.approx(long["entropy_keys"])


def test_measure_handles_four_children_and_the_pruned_merges():
    pipe = make_pipe(n_children=4)
    pipe.model.set_attn_implementation("eager")
    row = {"qid": 0, "gold": "x", "question": question(0), "agents": pipe.run(question(0), passages(0)).agents}
    names = ["concat", "right_aligned", "pruned_concat", "pruned_right_aligned"]
    result = fa.measure(pipe, row, names, n_children=4, prune_percent=10)
    for name in names:
        m = result["strategies"][name]
        keys = [f"mass_child{i}" for i in range(4)] + ["mass_own"]
        assert sum(m[key][0][0] for key in keys) == pytest.approx(1.0, abs=1e-4)
        assert 0.0 <= m["entropy_keys"][0][0] <= 1.0 + 1e-6 and 0.0 <= m["entropy_children"][0][0] <= 1.0 + 1e-6
    assert result["strategies"]["pruned_concat"]["n_relayed_keys"] < result["strategies"]["concat"]["n_relayed_keys"]
    summary = fa.summarize([result], names)
    assert "mass_child3" in summary["by_strategy"]["pruned_right_aligned"]
    with pytest.raises(ValueError, match="prune percent"):
        fa.measure(pipe, row, ["pruned_concat"], n_children=4)


def test_pick_rows_takes_the_requested_question_block():
    by_qid = {q: {"qid": q} for q in range(0, 300)}
    assert [r["qid"] for r in fa.pick_rows(by_qid, 3, 100)] == [100, 101, 102]
    assert [r["qid"] for r in fa.pick_rows(by_qid, 3)] == [0, 1, 2]
