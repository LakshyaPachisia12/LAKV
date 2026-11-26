# Verification notes (2026-11-25)

Read-only checks, recorded with how each was verified.

## 1. Architecture facts relevant to the QK-norm hypothesis

Checked in the installed `transformers` 5.16.1 source
(`modeling_qwen2/qwen3/mistral.py`, the `*Attention.__init__` and `forward`
methods) and in the cached HF `config.json` files.

| Model | q/k/v bias | QK-norm | Order in forward | Layers / KV heads / head dim | rope_theta |
|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | **yes** (`bias=True` on q, k, v) | no | proj → RoPE | 28 / 4 / 128 | 1e6 |
| Qwen3-8B | no (`attention_bias: false`) | **yes**: `q_norm`, `k_norm` (RMSNorm over head_dim) | proj → q_norm/k_norm → RoPE | 36 / 8 / 128 | 1e6 |
| Mistral-7B-Instruct-v0.3 | no | no | proj → RoPE | 32 / 8 / 128 | 1e6 |

QK-norm is hard-coded in the model class; it is **not** a config field.

**What this does and does not support.**

- Observed: in the historical zeroed and padded conditions, Qwen3-8B was
  barely affected, while Qwen2.5 and Mistral collapsed.
- The architectures differ in QK-norm, and also in qkv bias, depth, GQA
  ratio, training data and recipe. With three models, **no single factor
  can be attributed**. QK-norm is a hypothesis, not an explanation.
- A plausible mechanism, not yet tested:
  - A zero cache key gets logit q·0 = 0 in every model; QK-norm applies to
    the *real* keys and queries, not to the injected zeros.
  - QK-norm bounds the scale of real logits, which changes how a fixed
    logit of 0 compares with them.
  - Whether a zero block absorbs attention depends on where 0 sits
    relative to the real logit distribution at each head. That is
    measurable directly (the Phase 0 CPU probe measured 38–65% attention
    mass on the zero block for Qwen2.5-1.5B).
- **A more controlled test** than comparing model families:
  - measure, per layer and head, the real-logit distribution versus 0, and
    the attention mass on a zero block, across models;
  - add QK-norm and non-QK-norm models from the same lab where they exist;
  - treat even that as observational.
- A causal test would need an intervention on a single model, such as
  masking the zero block or rescaling logits. That is cheap and runs on CPU
  for small models, but it is not yet designed.
- Literature check: the 2026-11-25 searches found no paper testing QK-norm
  against zero-key or attention-sink robustness. This is a negative search
  result, not proof of absence.

## 2. C2C causal audit construction (`../C2C_external/`, outside this repo)

Read from source: `lakv_pipeline_c2c_audit.py` lines 73–92 and 123–181,
`lakv_pipeline_c2c.py` lines 96–158, `rosetta/model/projector.py` around
line 1009.

- **Zeroed and random arms are invalid as controls.** The projector returns
  `target + gate * scale * projected` (projector.py:~1008–1009). The audit
  wrapper replaces the **whole return value** with zeros or noise
  (`lakv_pipeline_c2c_audit.py:83–87`). That also deletes the receiver's
  own (`target`) KV at those positions. The 0% results therefore show that
  wiping the receiver's own prompt cache breaks it. They do not show the
  bridge is load-bearing. The peer session found this first (recorded in
  `docs/KT_PLAN.md`); I confirmed it independently from source. CLAUDE.md
  finding 17's "the channel is load-bearing" is **not supported**. A
  correct zeroed arm returns `target` unchanged, or zeroes only the
  projected term.
- **Mismatched arm:**
  - Donor = scored item i+1. That is another scored question, not a
    held-out one.
  - The sharer's text is tokenised, then truncated or padded with
    pad-token IDs (attention-mask 0) to the receiver prompt's length
    (`make_length_matched_ids`).
  - The real arm passes through the same function, so real and mismatched
    are resized the same way. This is less confounded than the LAKV
    chain's legacy resize.
  - Not verified: whether the projector honours the sharer mask at padded
    positions.
  - The valid C2C reading remains real ≈ mismatched ≈ no_comm (finding 17's
    accuracy numbers).

## 3. Code paths changed in this phase, and how they were checked

| Change | Check |
|---|---|
| New audit modes, scheduled donors, logging (`lakv/causal_audit.py`) | 30 new unit and end-to-end tests (`tests/test_phase1_audit_modes.py`); legacy RNG draw sequence reproduced exactly (test); legacy resized tensors identical to `_match_seq_len` (test) |
| Final-hop-only application, position offsets, forced manual decode (`lakv/pipeline.py`) | end-to-end on a tiny random Qwen2 with the real Qwen tokenizer, recording every `forward()`'s `position_ids` and cache length |
| Manual loop vs prime-then-`generate()` equivalence | identical answers on the tiny model (test); **unverified on 7B bf16**, which the pilot checks (C5) |
| Text pool entries now dicts with donor keys | the legacy draw gives identical donor texts with plain or dict pools (test); two old tests updated to read `entry["text"]` |
| Evaluator: suffixes, `_neutral`, `__d<r>`, pools, `audit_design.json` | CPU smoke run of `run_experiment` with the tiny model across 12 configs; per-example donor = schedule in every donor arm |
| Integrity checks in `analyze_phase1.py` | fault injection: 7 deliberate corruptions, each caught |
| Phase 0 scripts relocated | output byte-identical to the scratchpad originals (4 scripts compared) |
