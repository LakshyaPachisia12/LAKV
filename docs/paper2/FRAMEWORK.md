# Paper 2: receiver-aware KV communication

Written 2026-12-06. **Updated the same day:** thread 1 (layer selection) is dropped, because KITE (arXiv
2610.08820) already does receiver-side layer selection. Thread 2 (fan-in merge) moved into the 4 Jan ARR plan as a
conditional experiment (`docs/plans/PLAN_JAN4_ARR_RESUBMISSION.md` §3 on `feat/mask-relay`). The text below is the
original design, kept for the record.

Code lives on two branches, because the two code lines this project grew have diverged:

| Thread | Branch | Worktree | Built on |
|---|---|---|---|
| 1. Receiver-aware layer selection (chain) | `paper2/receiver-profile` | `LAKV_wt\paper2-chain` | `feat/mask-relay` (`span_mask`, `C_mask`/`D_mask`, `cache_reliance`) |
| 2. Fan-in merge strategies | `paper2/fanin-merge` | `LAKV_wt\paper2-fanin` | `exp/rlm-v2` (protocol v2, matrix harness, fan-in v2) |

This file is identical on both branches.

## 1. Thesis

KV relay does not beat text relay on accuracy. When both carry the same material they are tied: Qwen2.5 56.7 vs
56.3, 2Wiki 45.0 vs 45.3, Mistral 49.3 vs 49.3 (RESULTS_LOG R-009). So a KV method can only justify itself on
**cost**: bytes moved, tokens the receiver has to prefill again, and latency. It must report those next to accuracy.

Where KV relay loses accuracy, our own experiments trace the loss to decisions made **on the sender's side without
asking the receiver**:
- which layers to send;
- what to put in the slots of the layers that are not sent;
- how to stack caches that were built separately.

The framework moves those decisions to the receiver, and measures each one with the exact counterfactual that only a
KV channel offers: masking a span costs nothing and leaves positions unchanged.

## 2. What the evidence says, and the principle each fact gives

| # | Fact (source) | Principle |
|---|---|---|
| E1 | Zero-filling dropped layers caused most of C/D's loss. Masking them recovers +27 points (Mistral) and +19 (Qwen2.5), with no change on Qwen3 (R-004 to R-007). On Qwen3-8B a fully zeroed relay behaves like no relay (20.3 vs 20.3, same prediction on 200/300, R-010). | **P1. Absent content must be masked, never zero-filled.** Zero keys still take attention mass (38-65% in the Phase 0 probe), and how much depends on the architecture. |
| E2 | With masking, dropping 28-29% of layers costs at most 3 points on all three models (R-007). The current drop sets are the bottom 30% by A·(1−V): sender attention sharpness times sender K/V stability. This was verified on all three profiles (`tests/test_receiver_profile.py`). | **P2. What to send should be decided by what the receiver uses.** No current signal measures receiver use. Any gain from a better signal will only show at harder budgets (50-75% dropped). |
| E3 | Fan-in on Qwen2.5: merged cache 35.3 vs text 48.7 (n=300). The same token stream fed as plain ids scores 49.0 vs 38.0 (n=100), so the loss is in the merge, not the content. The aggregator reads mostly the child placed last: on questions only child 0 can answer, cache 11% vs text 55%, and reversing the order flips it. Mistral shows no significant gap (28.7 vs 30.7). | **P3. Caches built separately do not compose by concatenation.** The last block was computed without seeing the first, so whatever the aggregator reads last never carries the other child's information. |
| E4 | Chain region ablation (passages hidden, n=100): relaying only the reasoning tokens 56% (Qwen2.5) / 51% (Mistral); only the passages 54% / 47%. The fan-in text arm carries only the children's **outputs** and still scores 48.7. | **P4. Conclusions are short and cheap to re-encode; evidence is long and expensive.** Relay the evidence as KV, and re-read the conclusions where they need to see everything. |
| E5 | Wrong-cache harm: wrong ≈ none in the chain (p=0.80, 0.81), but wrong < none in fan-in on both models (p=0.0125, 0.0009) (R-009). | **P5. Robustness work belongs where harm exists: fan-in, not chain.** |
| E6 | Per-question oracle choosing cache or text: only +3.3 to +4.0 over the best fixed policy (R-009 data, in-sample). | A receiver-side **gate** (`lakv/relay_gate.py`) is parked: too little headroom. |

## 3. The framework

A relayed message is a list of **blocks**. Each block has:
- a sender;
- a segment kind: system/prompt, evidence (passages), reasoning, or conclusion;
- the layers it is sent in, and the precision per layer;
- its positions.

The receiver acts on blocks with three operations. Each operation is tested against a fixed, sender-side default.

| Operation | Default today | Receiver-aware version | Status |
|---|---|---|---|
| **SELECT** (which layers and segments of a block to send) | Calibration profile: sender-side A·(1−V) | Per-layer **necessity** measured on the receiver: drop in the answer's log-prob when that layer's relayed span is masked | built, thread 1 |
| **FILL** (what the receiver puts where nothing was sent) | Zeros | Mask (P1) | done: `C_mask`/`D_mask`, R-004 to R-007 |
| **MERGE** (how blocks from several senders combine) | Concatenate in a fixed order, RoPE-shifted | Equal recency (right-aligned), bias toward earlier blocks, or re-encode the conclusions after the merged evidence | built, thread 2 |

Every method reports its cost:
- relayed bytes;
- tokens the receiver prefills itself (`prompt_ids` length in the logs);
- wall time (`wall_time_s`).

## 4. Thread 1: receiver-aware SELECT (chain)

### What was built (`paper2/receiver-profile`)

- **`PipelineConfig.reliance_layer_band` and `run.py --reliance_layer_band k`.** With `--measure_cache_reliance`,
  the last hop scores the produced answer (teacher-forced, same positions) under:
  - each band of k layers masked: `band_necessity = logprob_with − logprob_band_masked`;
  - only that band visible: `band_sufficiency = logprob_band_only − logprob_all_masked`.

  The real decode's own span mask is kept in every pass. Cost per example: 2·ceil(L/k)+1 extra scoring passes.
- **`run.py --sample_offset N`.** Scores items N.. instead of 0.., so calibration never touches the test items.
- **`lakv/receiver_profile.py` and `scripts/build_receiver_profile.py`.** These turn a calibration run into
  LayerProfile JSONs per drop fraction, read by `C_mask`/`D_mask` unchanged, with provenance in `.meta.json`:
  - `receiver_*`: necessity;
  - `attention_*`: the receiver's attention mass, a descriptive stand-in;
  - `sender_*`: the current ranking extended to any budget. At 0.29 it reproduces the existing drop sets exactly,
    as tested;
  - `random{s}_*`.
- **Tests** (`tests/test_receiver_profile.py`, 12):
  - one band over all layers gives necessity = sufficiency = the total gain;
  - masking every layer gives the masked counterfactual;
  - the three real profiles are reproduced;
  - profiles round-trip through `LayerProfile.load`.

  Full suite: 267 pass.

### Experiments (the user runs them; paths assume `LAKV_wt\paper2-chain`)

**T1, calibration** (Qwen2.5, items 400-499, both settings in one run; about 40-60 min):
```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path C:\Users\Student5\Projects\LAKV\profiles\run_20260904_115736\qwen_hotpotqa.json --n_samples 100 --sample_offset 400 --configs A A_nopass --measure_cache_reliance --reliance_counterfactual masked --reliance_layer_band 1 --output_dir results/p2_calib_qwen25
python scripts/build_receiver_profile.py results/p2_calib_qwen25/<run>/experiment_results.json --config A_nopass --base_profile C:\Users\Student5\Projects\LAKV\profiles\run_20260904_115736\qwen_hotpotqa.json --out_dir profiles/p2_qwen25_nopass --drop_fracs 0.29 0.5 0.75 --n_random 2
```
- Before trusting any score:
  - check that `band_necessity` is not all near zero, and that it varies across examples;
  - in the passages-visible setting (`A`) the receiver may barely use the relay. That is why `A_nopass`, where the
    relay is the only route to the evidence, is the primary setting.
- Use `--config A` and a second `--out_dir` for the passages-visible profiles.

**T2, evaluation** (test items 0-99, passages hidden, one run per profile, about 15 min each). First:
```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path C:\Users\Student5\Projects\LAKV\profiles\run_20260904_115736\qwen_hotpotqa.json --n_samples 100 --configs A_nopass --output_dir results/p2_T2/full
```
Then, for each of `receiver`, `sender`, `attention`, `random0` at `drop50` and `drop75`:
```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path profiles/p2_qwen25_nopass/<method>_<dropXX>.json --n_samples 100 --configs C_mask_nopass --output_dir results/p2_T2/<method>_<dropXX>
```
That is 8 runs plus the baseline, about 2.3 h.

**Analysis:**
- paired McNemar and bootstrap across the result files (`python -m lakv.stats`, two files, same items);
- Holm over receiver vs {sender, attention, random} at each budget.

**Kill rule (set now):** receiver must beat both sender and random by at least 5 points, Holm p<0.05, at a budget
where sender loses at least 5 points against full relay. Otherwise thread 1 is a negative result: report it and stop.

**Then, only if T2 passes:**
- **T3.** n=300 and Mistral, the model most sensitive to which layers are kept.
- **T4.** Use necessity for the int8/int4 split, `D_mask_nopass` vs `B_int4_kivi` at equal bytes.
- **T5.** Segment selection: reasoning-only relay, which needs a slice-the-cache mode that does not exist yet.

## 5. Thread 2: receiver-aware MERGE (fan-in)

### What was built (`paper2/fanin-merge`)

- **`RecursiveKVPipeline.run_merge_from_saved(question, children, strategy, bias)`.**
  - The children are **not generated again**. Each child's cache is rebuilt from the real arm's logged ids by
    replaying its exact forward calls (`child_forward_calls` + `rebuild_cache`).
  - Tested bit-identical on CPU, so every strategy sees the same child content and only the merge differs.
- **Strategies** (`MERGE_STRATEGIES`):
  - `concat`: the real arm's merge. It must reproduce the real arm, and that is the correctness gate.
  - `right_aligned`: each child rotated so its last token sits just before the aggregator; equal recency, positions
    overlap as in Parallel Context Windows.
  - `reencode`: the concat cache, plus the children's outputs written into the aggregator's message (text-arm format),
    encoded after the cache so they attend to both children.
  - `reencode_evidence`: as `reencode`, but only the children's prompt caches (evidence) are relayed.
  - `block_bias`: +β on the attention logits of every child block except the last, all layers, using `lakv/span_mask.py`
    (ported from `feat/mask-relay` with its 12 module tests).
- **Matrix arms** (`harness/fanin_arms.py::MERGE_ARMS`):
  - `merge_concat`, `merge_right_aligned`, `merge_reencode`, `merge_reencode_evidence`, `merge_bias_b1/_b2/_b4`;
  - they reuse the real arm's log, like `fanin_text_ids`;
  - cost estimates and prompt-appendix entries were added.
- **Matrix cell** `p2_fanin_merge_qwen25` (tier 4, n=100): `run_matrix.py --dry_run` shows 9/9 arms runnable.
- **Tests** (`tests/test_paper2_merge.py`, 17):
  - exact replay, and concat = real at the pipeline and harness level;
  - the right-aligned rotation equals a direct rotation;
  - bias 0 = concat, and a large bias changes the logits;
  - each strategy's prompt and cache lengths.

  Full suite: 2010 pass.

### Experiment (the user runs it; about 1.5 h)

```
cd C:\Users\Student5\Projects\LAKV_wt\paper2-fanin
python scripts\run_matrix.py --cell p2_fanin_merge_qwen25
```
- Arm order is fixed in the cell: `real` first, because the merge arms read its log; then `merge_concat`.
- **If `merge_concat` differs from `real` on any question, stop.** The replay or the merge has a bug, and no other
  merge arm can be trusted.

**Hypotheses (written before the run).** Arms are on the same 100 questions; real was about 38 on these items.

| Hypothesis | Arms | What it means |
|---|---|---|
| H1. The one-child effect is recency | `merge_right_aligned` > `real` | If not, it is independence, not position. |
| H2. A short re-read fixes it | `merge_reencode` ≥ `real@text`, and > `real` | KV evidence plus re-encoded conclusions at the text arm's prefill cost. Beating text means the relayed evidence adds information. |
| H3. Generated KV is not needed | `merge_reencode_evidence` ≈ `merge_reencode` | The children's generated tokens can be dropped from the relay, which is fewer bytes. |
| H4. Recency can be corrected directly | some `merge_bias_bX` > `real` | Cheapest fix: no extra tokens. |

**Kill rule (set now):** a strategy counts as a fix if it beats `real` with Holm p<0.05 over the six non-concat
arms. Thread 2 continues only if at least one passes.

**Then, only if it passes:**
- n=300;
- Mistral (`fanin_mistral_hotpot` shows no cache/text gap, so a fix there should not hurt);
- the "which child holds the gold" table per strategy (`scripts/check_fanin_gap.py` logic);
- 3-4 children.

## 6. Thread 3: RLM delegation

The redesign proposed in the plan already exists as **delegation v2** on `exp/rlm-v2` (commit `3d877b3`):
- gold passages for the sub-agent;
- 20 turns;
- no confirmation gate;
- forced `llm_query`.

It is an **ARR matrix cell** (`deleg2_qwen25_hotpot`, tier 2, n=100), not paper 2, and has not run yet. Paper 2 waits
for that result before adding anything to the RLM topology.

## 7. Prior art to read before any novelty claim

| Area | Papers |
|---|---|
| MERGE | CacheBlend (selective recompute of concatenated caches); APE (adaptive parallel encoding: shared prefix, attention scaling); Parallel Context Windows; Block-Attention |
| SELECT | KVComm (layer selection by attention importance); CacheBack 2609.32046 (sender-side selection); arXiv 2610.22026 (receiver reading localised by substitution, "keys dead") |
| Content audits | Cheng et al. 2608.04893 (content-specificity in latent communication) |

The likely contribution is not new mechanics. It is:
- measuring these choices with exact masked counterfactuals in multi-agent relay;
- showing which defaults cause the losses;
- reporting cost next to accuracy.

## 8. Risks

- **T1 scores may be flat** if the receiver reads the relay redundantly across layers. In that case every drop set
  looks alike and the kill rule stops thread 1 cheaply (about 1 h of GPU).
- **n=100** gives about ±10-point CIs. Both threads treat n=100 as a screen and confirm at n=300.
- **Single model first** (Qwen2.5). Mistral is the stronger test for thread 1 because it is the most sensitive to
  which layers are kept.
- **Latency is measured, not claimed.** This pipeline is single-process, so bytes saved are not time saved unless a
  transfer is modelled.
