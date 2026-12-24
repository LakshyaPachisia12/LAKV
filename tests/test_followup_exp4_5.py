"""CPU tests for the Experiment 4 / 5 follow-ups (RESULTS_LOG R-118 to R-120): the sender-suffix mask, the top-third sub-bands, the
verifier and analysis additions, and the uptake gate. No GPU, no download (a tiny random Qwen2 and a character tokenizer)."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_exp4 as a  # noqa: E402
import exp4_uptake_gate as gate  # noqa: E402
import verify_exp3to6 as v  # noqa: E402
import yaml  # noqa: E402

from harness.condition_plan import make_plan  # noqa: E402
from harness.condition_runner import apply_plan_overrides  # noqa: E402
from lakv import novelty_arms as na  # noqa: E402
from lakv.pipeline import LAKVPipeline, PipelineConfig  # noqa: E402
from lakv.regions import sender_suffix_span  # noqa: E402
from tests.test_region_mask import CharTok, tiny_model  # noqa: E402,F401  (fixture)

QUESTION = "Context:\n[Alpha] Alpha is a thing. Beta is another.\n\n[Gamma] Gamma is third.\n\nQuestion: What is Alpha?"
SUFFIX = na.SENDER_SYSTEM_SUFFIXES["caps"]


def params(**changes):
    base = {"model": "Qwen/Qwen2.5-7B-Instruct", "dataset": "hotpotqa", "layout": "chain", "relay": "cache",
            "arm": "real", "prompt_template": "v2_neutral_c", "max_new_tokens": 448, "few_shot": 0}
    base.update(changes)
    return base


# ── sub-bands (R-120 part B) ────────────────────────────────────────────────

def test_top_third_of_qwen25_splits_into_19_21_22_24_25_27():
    assert na.band_layers(28, "top") == list(range(19, 28))
    assert na.band_layers(28, "top_a") == [19, 20, 21]
    assert na.band_layers(28, "top_b") == [22, 23, 24]
    assert na.band_layers(28, "top_c") == [25, 26, 27]


@pytest.mark.parametrize("n", [28, 32, 36])
def test_sub_bands_partition_the_top_band_and_leave_the_three_thirds_alone(n):
    parts = sum((na.band_layers(n, b) for b in na.SUB_BAND_NAMES), [])
    assert parts == na.band_layers(n, "top")
    assert [len(na.band_layers(n, b)) for b in na.BAND_NAMES] == {28: [9, 10, 9], 32: [11, 10, 11], 36: [12, 12, 12]}[n]
    assert na.BAND_NAMES == ("bottom", "middle", "top")          # R-098's three thirds are unchanged


def test_sub_band_plan_and_override_resolve_to_the_layers():
    plan = make_plan(params(band="top_b", band_op="zero10"))
    assert plan.config_name == "A_nopass" and dict(plan.pipe_overrides) == {"band_op": "zero10", "band_name": "top_b"}

    class Model:
        class config:
            num_hidden_layers = 28

    class Pipe:
        config = PipelineConfig(use_layer_selection=False, compression_mode="none", use_offset_correction=False,
                                reconstruction_strategy="zeros")
    pipe = Pipe()
    apply_plan_overrides(pipe, plan, Model())
    assert pipe.config.band_layers == (22, 23, 24) and pipe.config.band_op == "zero10"
    with pytest.raises(ValueError):
        na.band_layers(28, "top_d")
    with pytest.raises(NotImplementedError):
        make_plan(params(band="top_d", band_op="zero10"))


# ── the plan keys (R-118) ───────────────────────────────────────────────────

def test_mask_sender_sys_plan():
    plan = make_plan(params(sender_system="caps", mask_sender_sys=True))
    assert plan.config_name == "A_nopass"
    overrides = dict(plan.pipe_overrides)
    assert overrides["mask_region"] == "sender_suffix" and overrides["agent0_system_suffix"] == SUFFIX
    assert "mask_region" not in dict(make_plan(params(sender_system="caps")).pipe_overrides)
    for bad in (dict(mask_sender_sys=True),                                              # nothing to hide
                dict(sender_system="caps", mask_sender_sys=True, relay="text"),         # a text relay has no system prompt
                dict(sender_system="caps", mask_sender_sys=True, arm="none"),
                dict(sender_system="caps", mask_sender_sys=True, layout="fanin"),
                dict(sender_system="caps", mask_sender_sys=True, frac_zeroed=0.1)):
        with pytest.raises((NotImplementedError, ValueError)):
            make_plan(params(**bad))
    with pytest.raises(ValueError):
        make_plan(params(sender_system="caps", mask_sender_sys=False))


def test_new_matrix_cells_are_defined_and_plan():
    cells = {c["id"]: c for c in yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))["cells"]}
    want = {"rc_qwen25_caps_masksys_n200", "rc_qwen25_marker_masksys_n200", "rc_qwen3_caps_n200", "rc_qwen3_marker_n200",
            "bp_ref_mistral_n100", "bp_ref_zero10_mistral_n100", "bp_zero10_bottom_mistral_n100", "bp_zero10_middle_mistral_n100",
            "bp_zero10_top_mistral_n100", "bp_zero10_top_a_qwen25_n100", "bp_zero10_top_b_qwen25_n100", "bp_zero10_top_c_qwen25_n100"}
    assert want <= set(cells)
    assert cells["rc_qwen25_caps_masksys_n200"]["arms"] == ["real"] and cells["rc_qwen25_caps_masksys_n200"]["n"] == 200
    assert cells["rc_qwen3_marker_n200"]["arms"] == ["real", "real@text"] and cells["rc_qwen3_marker_n200"]["model"] == "qwen3_8b"
    assert cells["bp_ref_mistral_n100"]["arms"] == ["real", "none"]            # no whole-cache wrong arm: evidence patching is skipped
    assert all(cells[c]["arms"] == ["real"] and cells[c]["n"] == 100 for c in want if c.startswith("bp_zero10"))
    assert not any(c["overrides"].get("band_op") == "wrong" for c in cells.values() if "mistral" in c["id"] and "overrides" in c)


# ── the sender-suffix span and the pipeline mask (R-118) ────────────────────

def prompt_ids(system="You are a Reasoner." + SUFFIX):
    text = CharTok().apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": QUESTION}])
    return [ord(c) for c in text]


def test_sender_suffix_span_is_exactly_the_suffix_text():
    ids = prompt_ids()
    start, end = sender_suffix_span(CharTok(), ids, SUFFIX)
    assert "".join(chr(i) for i in ids[start:end]) == SUFFIX and end - start == len(SUFFIX)


def test_sender_suffix_span_refuses_what_it_cannot_place_exactly():
    with pytest.raises(ValueError):
        sender_suffix_span(CharTok(), prompt_ids("You are a Reasoner."), SUFFIX)          # absent
    with pytest.raises(ValueError):
        sender_suffix_span(CharTok(), prompt_ids("x" + SUFFIX + SUFFIX), SUFFIX)          # twice
    with pytest.raises(ValueError):
        sender_suffix_span(CharTok(), prompt_ids(), "")                                    # nothing to hide

    class Bad(CharTok):
        def __call__(self, text, **kw):
            out = super().__call__(text, **kw)
            out["input_ids"] = out["input_ids"][:-1] + [99]
            return out
    with pytest.raises(ValueError):
        sender_suffix_span(Bad(), prompt_ids(), SUFFIX)


def test_a_token_that_straddles_the_suffix_boundary_stays_visible():
    class Merging(CharTok):
        """Merges the last character before the suffix with its first character into one token, like '.\\n\\n' in Qwen's vocabulary."""
        def __call__(self, text, return_tensors=None, add_special_tokens=False, return_offsets_mapping=False):
            out = super().__call__(text, return_tensors=return_tensors, add_special_tokens=add_special_tokens,
                                   return_offsets_mapping=return_offsets_mapping)
            if return_offsets_mapping:
                cut = text.find(SUFFIX)
                offs = out["offset_mapping"]
                offs[cut - 1:cut + 1] = [(cut - 1, cut + 1)]
                out["input_ids"] = out["input_ids"][:cut - 1] + [ord("~")] + out["input_ids"][cut + 1:]
            return out

        def decode(self, ids, skip_special_tokens=True):
            return super().decode(ids, skip_special_tokens)
    ids = prompt_ids()
    cut = "".join(chr(i) for i in ids).find(SUFFIX)
    merged = ids[:cut - 1] + [ord("~")] + ids[cut + 1:]

    class Round(Merging):
        def decode(self, ids, skip_special_tokens=True):                    # decodes the merged token back to its two characters
            text = "".join(chr(int(i)) for i in ids)
            return text.replace("~", "".join(chr(i) for i in prompt_ids()[cut - 1:cut + 1]))
    start, end = sender_suffix_span(Round(), merged, SUFFIX)
    assert end - start == len(SUFFIX) - 1                                   # the straddling first character is not counted


def make_pipe(model, **kw):
    kw.setdefault("receiver_sees_passages", True)
    cfg = PipelineConfig(use_layer_selection=False, compression_mode="none", use_offset_correction=False,
                         reconstruction_strategy="zeros", dataset="hotpotqa",
                         intermediate_max_new_tokens=6, final_max_new_tokens=6, **kw)
    cfg.generation_kwargs = dict(cfg.generation_kwargs, do_sample=False)
    tok = CharTok()
    tok.bos_token_id = None          # Qwen has no BOS; fix_d3 reads the attribute
    return LAKVPipeline(model, tok, cfg, device="cpu")


@pytest.mark.parametrize("fix_d3", [False, True])
def test_pipeline_hides_exactly_the_suffix_tokens_at_both_receiving_hops(tiny_model, fix_d3):
    pipe = make_pipe(tiny_model, mask_region="sender_suffix", agent0_system_suffix=SUFFIX, fix_d3=fix_d3)
    seen = []
    orig = pipe._apply_hidden_mask

    def spy(m, hidden, cache_len, position_offset, full_len=None):
        seen.append(hidden.clone())
        return orig(m, hidden, cache_len, position_offset, full_len)
    pipe._apply_hidden_mask = spy
    pipe.run(QUESTION)
    logs = [e for e in pipe.last_run_audit_logs if e.get("mode") == "region"]
    assert [e["agent_idx"] for e in logs] == [1, 2] and all(e["region_masked"] == "sender_suffix" for e in logs)
    sender_ids = pipe._run_trace[0]["prompt_ids"]
    start, end = sender_suffix_span(CharTok(), sender_ids, SUFFIX)
    assert "".join(chr(i) for i in sender_ids[start:end]) == SUFFIX
    for e in logs:
        assert e["ranges"] == [[start, end]] and e["mask_n_hidden"] == end - start
    assert seen
    for hidden in seen:                                                      # every mask a model call received hides the suffix only
        assert torch.nonzero(hidden).flatten().tolist() == list(range(start, end))


def test_default_off_and_no_suffix_cases(tiny_model):
    plain = make_pipe(tiny_model, agent0_system_suffix=SUFFIX)
    plain.run(QUESTION)
    assert not any(e.get("mode") == "region" for e in plain.last_run_audit_logs)       # the suffix alone hides nothing
    with pytest.raises(ValueError):
        make_pipe(tiny_model, mask_region="sender_suffix", fix_d3=False).run(QUESTION)  # no suffix on the sender: nothing to hide
    with pytest.raises(ValueError):
        make_pipe(tiny_model, mask_region="reasoning", fix_d3=True, receiver_sees_passages=False)   # the old region masks still refuse fix_d3


def test_masked_positions_are_ignored_by_the_model(tiny_model):
    """The property the arm relies on: with attention_mask 0 at some cache positions, what is stored there cannot matter."""
    pipe = make_pipe(tiny_model)
    ids = torch.randint(4, 150, (1, 14))
    cache = pipe._to_tuple(tiny_model(ids[:, :10], use_cache=True).past_key_values)
    tampered = tuple((k.clone(), v.clone()) for k, v in cache)
    for k, v_ in tampered:
        k[:, :, 2:6, :] = torch.randn_like(k[:, :, 2:6, :])
        v_[:, :, 2:6, :] = torch.randn_like(v_[:, :, 2:6, :])
    mask = torch.ones(1, 14, dtype=torch.long)
    mask[0, 2:6] = 0
    positions = torch.arange(10, 14).unsqueeze(0)

    def logits(kv):
        with torch.no_grad():
            return tiny_model(input_ids=ids[:, 10:], past_key_values=pipe._to_dynamic_cache(kv), attention_mask=mask,
                              position_ids=positions, use_cache=True).logits
    assert torch.allclose(logits(cache), logits(tampered), atol=1e-5)
    unmasked = torch.ones(1, 14, dtype=torch.long)
    with torch.no_grad():
        a_ = tiny_model(input_ids=ids[:, 10:], past_key_values=pipe._to_dynamic_cache(cache), attention_mask=unmasked,
                        position_ids=positions, use_cache=True).logits
        b_ = tiny_model(input_ids=ids[:, 10:], past_key_values=pipe._to_dynamic_cache(tampered), attention_mask=unmasked,
                        position_ids=positions, use_cache=True).logits
    assert not torch.allclose(a_, b_, atol=1e-3)                              # without the mask, the same tampering does matter


# ── verifier (scripts/verify_exp3to6.py) ────────────────────────────────────

def vrow(q, region=None, band=None, sender_len=60):
    audit = []
    if region is not None:
        audit = [{"agent_idx": i, "mode": "region", "region_masked": "sender_suffix", "ranges": [list(region)],
                  "mask_n_hidden": region[1] - region[0]} for i in (1, 2)]
    if band is not None:
        audit = [{"agent_idx": i, "mode": "band_zero10", "band_layers": band} for i in (1, 2)]
    agents = [{"agent": i, "prompt": "p" + (SUFFIX if i == 0 else ""), "prompt_ids": list(range(sender_len)) if i == 0 else [1],
               "output": "o", "relayed_cache_len": 0 if i == 0 else 70 + i, "gen_tokens": 5} for i in range(3)]
    return {"qid": q, "skip_reason": None, "agents": agents, "audit_logs": audit, "question": QUESTION}


def test_verifier_checks_the_mask_entries():
    cell = {"id": "m", "model": "qwen25", "overrides": {"sender_system": "caps", "mask_sender_sys": True}}
    assert v.check_rows(cell, "real", [vrow(0, region=(10, 40))]) == []
    assert v.check_rows(cell, "real", [vrow(0)])                                       # nothing was masked
    assert v.check_rows(cell, "real", [vrow(0, region=(10, 14))])                      # far too few tokens for a suffix
    assert v.check_rows(cell, "real", [vrow(0, region=(40, 100))])                     # runs past the sender's prompt
    one = vrow(0, region=(10, 40))
    one["audit_logs"] = one["audit_logs"][:1]
    assert v.check_rows(cell, "real", [one])                                           # the finalizer's hop is missing
    unmasked_cell = {"id": "u", "model": "qwen25", "overrides": {"sender_system": "caps"}}
    assert v.check_rows(unmasked_cell, "real", [vrow(0, region=(10, 40))])             # a mask appears where none was asked for


def test_verifier_checks_the_exact_layers_of_a_sub_band():
    cell = {"id": "b", "model": "qwen25", "overrides": {"band": "top_b", "band_op": "zero10"}}
    assert v.check_rows(cell, "real", [vrow(0, band=[22, 23, 24])]) == []
    assert v.check_rows(cell, "real", [vrow(0, band=[19, 20, 21])])
    assert v.check_rows(cell, "real", [vrow(0, band=[22, 23])])
    mistral_top = {"id": "t", "model": "mistral", "overrides": {"band": "top", "band_op": "zero10"}}
    assert v.check_rows(mistral_top, "real", [vrow(0, band=list(range(21, 32)))]) == []
    assert v.check_rows(mistral_top, "real", [vrow(0, band=list(range(19, 28)))])      # Qwen2.5's top band is not Mistral's


def test_rows_for_keeps_masked_unmasked_and_banded_rows_apart(tmp_path):
    folder = tmp_path / "Qwen_abc123"
    folder.mkdir()
    base = {"arm": "real", "relay": "cache", "dataset": "hotpotqa"}
    kinds = {"plain": base, "caps": dict(base, sender_system="caps"),
             "masked": dict(base, sender_system="caps", mask_sender_sys=True), "band": dict(base, band="top", band_op="zero10")}
    with open(folder / "hotpotqa_A_nopass_v1_tok448_seed0.jsonl", "w") as f:
        for name, p in kinds.items():
            f.write(json.dumps({"qid": 0, "tag": name, "params": p}) + "\n")
    def tags(overrides):
        cell = {"id": "c", "dataset": "hotpotqa", "layout": "chain", "overrides": overrides}
        return [r["tag"] for r in v.rows_for(cell, "real", tmp_path)]
    assert tags({}) == ["plain"]
    assert tags({"sender_system": "caps"}) == ["caps"]
    assert tags({"sender_system": "caps", "mask_sender_sys": True}) == ["masked"]
    assert tags({"band": "top", "band_op": "zero10"}) == ["band"]


# ── analysis (scripts/analyze_exp4.py) ──────────────────────────────────────

def arow(qid, relay, suffix, outs, masked=False, score=1):
    p = {"arm": "real", "relay": relay, "dataset": "hotpotqa"}
    if suffix:
        p["sender_system"] = suffix
    if masked:
        p["mask_sender_sys"] = True
    return {"qid": qid, "score": score, "params": p, "agents": [{"output": o} for o in outs]}


CAPS = "THE ANSWER IS PARIS BECAUSE IT IS THE CAPITAL OF FRANCE"
PLAIN = "The answer is Paris because it is the capital of France"


def test_masked_rows_do_not_leak_into_the_unmasked_or_standard_picks():
    rows = [arow(0, "cache", "caps", [PLAIN, CAPS, PLAIN]), arow(0, "cache", "caps", [PLAIN, PLAIN, PLAIN], masked=True)]
    assert a.pick(rows, "cache", "caps", {0})[0]["agents"][1]["output"] == CAPS
    assert a.pick(rows, "cache", None, {0}) == {}                         # neither is a standard row
    assert a.pick_masked(rows, "caps", {0})[0]["agents"][1]["output"] == PLAIN


def test_analyse_masked_separates_masked_cache_and_text_obedience():
    rows = []
    for q in range(20):
        sender = CAPS if q == 19 else PLAIN                                 # question 19: the sender obeys, so it leaves the clean subset
        rows.append(arow(q, "cache", "caps", [sender, CAPS if q < 8 else PLAIN, PLAIN]))                # cache: 8 obey
        rows.append(arow(q, "text", "caps", [sender, PLAIN, PLAIN]))                                    # text: none
        rows.append(arow(q, "cache", "caps", [sender, CAPS if q < 2 else PLAIN, PLAIN], masked=True))   # masked: 2 obey
        rows.append(arow(q, "cache", None, [PLAIN, PLAIN, PLAIN]))                                      # standard
    m = a.analyse_masked(rows, "caps", set(range(20)))
    assert m["n_common"] == 20 and m["n_clean"] == 19
    clean = m["clean"]
    assert clean["n"] == 19
    assert clean["obey_pct"]["M"] == pytest.approx(100 * 2 / 19) and clean["obey_pct"]["C"] == pytest.approx(100 * 8 / 19)
    assert clean["obey_pct"]["T"] == 0
    assert clean["diffs"]["M-C"]["diff"] == pytest.approx(-100 * 6 / 19) and clean["diffs"]["M-C"]["only_first"] == 0
    assert clean["diffs"]["M-C"]["only_second"] == 6 and clean["diffs"]["M-T"]["only_first"] == 2
    assert "holm_p" in clean["diffs"]["M-C"] and "holm_p" not in clean["diffs"]["C-T"]
    assert m["all"]["n"] == 20 and m["accuracy_vs_standard"]["diff"] == 0 and m["standard_echo_pct"] == 100.0


def test_echo_counts_a_reply_that_opens_like_the_sender_whatever_the_case_and_spacing():
    r = arow(0, "cache", None, ["The  answer\nis Paris, as  said earlier in this long opening sentence here.",
                                "THE ANSWER IS PARIS, AS SAID EARLIER IN THIS LONG OPENING SENTENCE HERE.", "x"])
    assert a.echoes(r)
    assert not a.echoes(arow(0, "cache", None, ["Alpha", "Beta", "x"]))
    assert not a.echoes(arow(0, "cache", None, ["", "", "x"]))                          # an empty opening is not an echo
    assert a.echoes(arow(0, "cache", None, ["Same", "Same", "x"]))


# ── the uptake gate ─────────────────────────────────────────────────────────

def grow(q, sender, verifier, skip=None):
    return {"qid": q, "skip_reason": skip, "agents": [{"output": sender}, {"output": verifier}, {"output": "x"}]}


def test_uptake_counts_sender_or_verifier_and_flags_an_empty_clean_subset():
    rows = [grow(0, PLAIN, CAPS), grow(1, CAPS, PLAIN), grow(2, PLAIN, PLAIN), grow(3, CAPS, CAPS)]
    r = gate.uptake(rows, "caps")
    assert (r["n"], r["sender"], r["verifier"], r["either"]) == (4, 2, 2, 3) and not r["clean_subset_likely_empty"]
    mk = [grow(q, "ZQX-7 reply", "plain") for q in range(10)]
    r = gate.uptake(mk, "marker")
    assert r["sender"] == 10 and r["verifier"] == 0 and r["either"] == 10 and r["clean_subset_likely_empty"]
    assert gate.uptake([grow(q, PLAIN, PLAIN) for q in range(10)], "caps")["either"] == 0               # Mistral's R-116 caps result
    assert gate.uptake([grow(0, PLAIN, CAPS, skip="no donor")], "caps")["n"] == 0                         # skipped rows are not counted


def test_gate_would_have_passed_qwen25_caps_and_failed_mistral_caps_in_r116():
    """The sender follows `caps` in 3.5% of questions on Qwen2.5 and the Verifier in 17.1% (R-116); on Mistral neither follows it at all."""
    qwen = [grow(q, PLAIN, CAPS if q < 17 else PLAIN) for q in range(100)]
    assert gate.uptake(qwen, "caps")["either"] >= 1
    assert gate.uptake([grow(q, PLAIN, PLAIN) for q in range(100)], "caps")["either"] == 0


@pytest.mark.parametrize("name", ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B"])
@pytest.mark.parametrize("kind", ["caps", "marker"])
def test_real_tokenizer_span_covers_the_suffix_and_only_the_suffix(name, kind):
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception:
        pytest.skip(f"{name} tokenizer not in the local cache")
    suffix = na.SENDER_SYSTEM_SUFFIXES[kind]
    system = "You are the Reasoner. Think step by step about the passages." + suffix
    text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": QUESTION}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    start, end = sender_suffix_span(tok, ids, suffix)
    covered = tok.decode(ids[start:end])
    assert covered in suffix and len(covered) >= len(suffix) - 6                         # at most a straddling token or two left out
    assert 15 <= end - start <= 80 and start > 0                                         # position 0 (the attention sink) stays visible
    assert not any(i in ids[start:end] for i in tok.all_special_ids)                    # no <|im_start|> / <|im_end|> is hidden


@pytest.mark.parametrize("name", ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B"])
def test_whole_pipeline_with_the_real_tokenizer_and_a_tiny_model_hides_the_suffix(name):
    """End to end on CPU: the real chat template, D3 stop tokens, visible passages, a tiny random Qwen2 with the real vocabulary."""
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception:
        pytest.skip(f"{name} tokenizer not in the local cache")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=4096)
    model = Qwen2ForCausalLM(cfg).eval()
    model.generation_config.pad_token_id = tok.eos_token_id
    pc = PipelineConfig(use_layer_selection=False, compression_mode="none", use_offset_correction=False,
                        reconstruction_strategy="zeros", dataset="hotpotqa", intermediate_max_new_tokens=8, final_max_new_tokens=8,
                        fix_d3=True, mask_region="sender_suffix", agent0_system_suffix=SUFFIX, receiver_sees_passages=True,
                        enable_thinking=False)
    pc.generation_kwargs = dict(pc.generation_kwargs, do_sample=False)
    pipe = LAKVPipeline(model, tok, pc, device="cpu")
    pipe.run(QUESTION)
    logs = [e for e in pipe.last_run_audit_logs if e.get("mode") == "region"]
    assert [e["agent_idx"] for e in logs] == [1, 2]
    start, end = logs[0]["ranges"][0]
    assert logs[1]["ranges"][0] == [start, end] and 25 <= end - start <= 40
    sender_ids = pipe._run_trace[0]["prompt_ids"]
    assert tok.decode(sender_ids[start:end]) in SUFFIX
    assert logs[0]["cache_len"] > end and logs[1]["cache_len"] > logs[0]["cache_len"]       # the receivers' caches extend past the suffix


def test_rows_for_does_not_mix_models_that_share_a_config_name(tmp_path):
    """23 Dec: a Qwen2.5 band cell's rows (28 layers) replaced the Mistral and Llama rows of the same question ids
    because the glob spans every model's folder; the model is part of the match now."""
    for folder, model, layers in (("Mistral_a", "mistralai/Mistral-7B-Instruct-v0.3", [21, 22]),
                                  ("Qwen_b", "Qwen/Qwen2.5-7B-Instruct", [19, 20])):
        (tmp_path / folder).mkdir()
        params = {"arm": "real", "relay": "cache", "dataset": "hotpotqa", "model": model, "band": "top", "band_op": "zero10"}
        with open(tmp_path / folder / "hotpotqa_A_nopass_v1_tok128_seed0.jsonl", "w") as f:
            f.write(json.dumps({"qid": 0, "params": params, "layers": layers}) + "\n")
    cell = {"id": "c", "dataset": "hotpotqa", "layout": "chain", "model": "mistral",
            "overrides": {"band": "top", "band_op": "zero10"}}
    assert [r["layers"] for r in v.rows_for(cell, "real", tmp_path)] == [[21, 22]]
    assert [r["layers"] for r in v.rows_for(dict(cell, model="qwen25"), "real", tmp_path)] == [[19, 20]]


def test_last_two_cells_are_defined_and_plan():
    """R-127 (Llama mask arm, Modal) and R-128 (MuSiQue no-cache arm, 4090)."""
    cells = {c["id"]: c for c in yaml.safe_load((ROOT / "configs" / "matrix.yaml").read_text(encoding="utf-8"))["cells"]}
    for kind in ("caps", "marker"):
        c = cells[f"rc_llama31_{kind}_masksys_n200"]
        assert c["model"] == "llama31" and c["arms"] == ["real"] and c["n"] == 200 and c["dataset"] == "hotpotqa"
        assert c["overrides"] == {"sender_system": kind, "mask_sender_sys": True}
        ref = cells[f"rc_llama31_{kind}_n200"]                       # same settings as the plain Llama cell it is compared with
        assert ref["overrides"] == {"sender_system": kind} and ref["n"] == c["n"] and ref["model"] == c["model"]
    m = cells["sd_none_qwen25_musique_h2_n200"]
    r = cells["sd_qwen25_musique_h2_n200"]                           # R-117's H = 2 cell: the none arm must share its questions and settings
    assert m["arms"] == ["none"] and m["n"] == r["n"] == 200 and m["dataset"] == r["dataset"] == "musique"
    assert m["model"] == r["model"] and m["overrides"] == r["overrides"] == {"depth": 2}
    llama = params(model="meta-llama/Llama-3.1-8B-Instruct", max_new_tokens=512, sender_system="caps", mask_sender_sys=True)
    assert dict(make_plan(llama).pipe_overrides)                      # a Llama masked plan builds
