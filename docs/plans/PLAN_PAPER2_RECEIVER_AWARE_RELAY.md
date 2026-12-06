# Plan: paper 2, receiver-aware relay (NOT the 4 Jan ARR paper)

Written 2026-12-06. This is a **separate paper** from the ARR resubmission
(see `PLAN_JAN4_ARR_RESUBMISSION.md`). Nothing here is needed for 4 Jan.

**Open decision:** when this gets GPU time. By default it comes after the
4 Jan queue, because it competes with the unfinished matrix cells.

**Decision 2026-12-06 (latest), after a literature check: this plan is mostly
retired.**
- **Thread 1** (receiver-aware layer selection) is **dropped**. KITE (arXiv
  2610.08820) already selects layers by measuring the receiver. With masking,
  dropping 29% of layers is already nearly free, so little is left to win.
  The code stays on `paper2/receiver-profile`, unused.
- **Thread 2** (fan-in merge) **moves into the ARR paper**, conditional on a
  go/no-go screen by about 12 Dec (`PLAN_JAN4_ARR_RESUBMISSION.md` §3, rows
  3-4). On its own it is too thin for a paper: 2611.29107 and 2611.06397 now
  document the phenomenon in nearby settings.
- **Thread 3** is the ARR cell `deleg2_qwen25_hotpot`.
- Paper 2 has no active work. Revisit after 4 Jan.

**Status 2026-12-06 (later): threads 1 and 2 are built and CPU-tested, not
run on GPU.** The full design, hypotheses, kill rules and exact commands are in
`docs/paper2/FRAMEWORK.md` on branches `paper2/receiver-profile` (worktree
`LAKV_wt\paper2-chain`, commit `04f0844`) and `paper2/fanin-merge` (worktree
`LAKV_wt\paper2-fanin`, commit `0e85ada`).
- Thread 1: `--reliance_layer_band`, `--sample_offset`,
  `scripts/build_receiver_profile.py`.
- Thread 2: `merge_*` fan-in arms on the real arm's saved children, cell
  `p2_fanin_merge_qwen25`.
- Thread 3 (R1) already exists as delegation v2 on `exp/rlm-v2` (commit
  `3d877b3`). It is an ARR cell (`deleg2_qwen25_hotpot`), not paper 2, and has
  not run.
- Changes to the plan below: F1 (block bias) and F3 (aligned positions) are
  built as `merge_bias_b*` and `merge_right_aligned`. A re-encode strategy
  replaces F2's fractional recompute as the first test, because it is cheaper.

Three threads:
- (1) a new tier-scoring method based on what the receiver reads;
- (2) fixing fan-in cache merging;
- (3) a redesigned RLM delegation test.

Each step has a kill rule set before it runs.

## What we start from (verified facts, with sources)

- **Current tier scoring** (`lakv/calibration_profiler.py:141`):
  score = A·(1−V)/bytes.
  - A is the inverse attention entropy on the sender's own calibration
    prompt.
  - V is how much the K/V move when a system prompt is added.
  - Checked on 6 Dec: on the Qwen2.5, Mistral and Qwen3-8B HotpotQA
    profiles, the drop set is exactly the bottom 30% by A·(1−V).
  - **Nothing in the score measures whether the receiver reads a layer.**
- **Masking makes layer dropping nearly free at the current budget**
  (RESULTS_LOG R-004 to R-007): dropping 28-29% of layers costs at most
  3 points on all three models. A better score can only show itself at
  harder budgets (50-75% dropped).
- **The layer-band ablation is confounded.** `s8_layers` (Qwen2.5,
  HotpotQA, passages hidden, n=100, `exp/analysis` commit `3abe980`)
  relayed only the first, middle or last third of layers and gave 2%, 2%
  and 9%. But it zero-filled the other two thirds, so it has the same
  zero-fill artifact as the old C/D. "Which layers does the receiver read"
  is still open under valid masking.
- **Region ablation** (`v9_region`, `v9_region_mistral`, n=100, passages
  hidden, masked by position):
  - passages-only relay: Qwen2.5 54%, Mistral 47%;
  - reasoning-only relay: Qwen2.5 56%, Mistral 51%.
  - Either part alone carries most of the answer, and the reasoning part is
    much shorter.
  - The full-relay baseline on the same items still has to be checked.
  - Caveat: the reasoning K/V were computed while reading the passages.
- **Fan-in mechanism** (`docs/FANIN_GAP.md` on `exp/rlm-v2`;
  `fanin_diag_qwen25`):
  - Qwen2.5's aggregator reads mostly the child placed last: 11% vs 55% on
    questions only child 0 can answer, and reversing the order flips it.
  - The same tokens fed as plain ids score 49.0 against 38.0 for the
    merged cache, so the loss is in merging separately built caches.
  - The answer logits differ by 7.17 between merged cache and stream,
    against a noise floor of 0.76.
  - On Mistral, cache vs text is not significant (28.7 vs 30.7).
- **The delegation cell had no power, by design** (`deleg_qwen25_hotpot`;
  audit commit `f2f8b10`):
  - the root sees the passages anyway;
  - sub-agents return about 34 words;
  - 94 of 300 sessions never delegate;
  - 79 of 89 real limit hits are the 10-turn budget running out.

## Thread 1: receiver-aware tier scoring

**Idea.** Score each layer by how much the receiver's answer depends on it.
Mask that one layer's relayed span (`lakv/span_mask.py`, exact
counterfactual), score the full-relay answer with the layer hidden, and
record the drop in log-probability. This replaces the sender-side proxies
with a direct measurement on the receiver.

| Step | What | GPU cost | Code |
|---|---|---|---|
| T1 | Per-layer necessity scores on the 100-question dev split (`search/hp_common.py`), per model. Also record the receiver's attention mass on the relay per layer (`scripts/attention_mass.py`) as a cheaper stand-in score. | about 0.5 h per model | new scoring script that writes a profile JSON |
| T2 | Drop the lowest-scoring layers at 28%, 50% and 75% budgets with `C_mask`. Compare against the current profile and a random drop set of the same size. Qwen2.5, n=100. | about 2-2.5 h | none (new profile files only) |
| T3 | Confirm the best budget at n=300, on Qwen2.5 and Mistral, with paired tests and Holm. | about 1.5 h per config | none |
| T4 (optional) | The same for precision: quantize one layer at a time to int4 and keep the sensitive layers at int8. Compare against `B_int4_kivi` at equal bytes, in the same run. | about 2 h | small |
| T5 (optional) | Select segments as well as layers: relay only the reasoning tokens (from the region result). Score over layer x segment. | about 1 h | moderate |

**Kill rule (T2):** the new score must beat both the current profile and
the random set by at least 5 points, at a budget where the current profile
loses at least 5 points against `A`. Otherwise report it as negative and
stop thread 1.

**Prior art to check before building:**
- KVComm (layer selection by attention importance);
- arXiv 2610.22026 (localised receiver reading by substitution; keys
  "dead");
- CacheBack 2609.32046 (sender-side selection).

Do not claim novelty until this is done.

## Thread 2: fan-in merging

| Step | What | Cost | Value |
|---|---|---|---|
| F0 | Build the "which child holds the gold" table for Mistral from the existing logs. Does Mistral also read mostly the last child? | free, CPU | tells us whether the effect is general |
| F1 | Bias attention toward the earlier child's block by β (`span_mask` supports a finite bias). Sweep β in {0, +1, +2, +4}. | about 1.2 h | the simplest fix |
| F2 | Selective recompute: re-run 5%, 15% or 30% of child 1's tokens with child 0 in context, then plot accuracy against the fraction recomputed. Text is the 100% end. | about 1.2 h plus real code | the main method candidate |
| F3 | Place both children at the same positions (parallel windows) instead of one after the other. | about 0.3 h | separates recency from independence |
| F4 | 3 and 4 children: is only the last one read? | about 1.5 h | shows whether the problem grows |

**Kill rule (F1/F2):** the fix must recover at least half of the
13-point Qwen2.5 gap (reach at least 42%) at n=100. Otherwise stop
thread 2.

**Novelty:** merging separately built caches is a known RAG problem
(CacheBlend, APE, Parallel Context Windows, Block-Attention). The
contribution is showing it in multi-agent fan-in, where one child is
effectively ignored depending on order, and measuring how much these fixes
recover. Not the fix itself.

## Thread 3: RLM delegation, redesigned

| Step | What | Cost |
|---|---|---|
| R1 | The fix from the delegation audit, all four together: max_turns 20, no confirmation gate, sub-agent gets the gold passages, root cannot read the passages directly (delegation is the only route). Pilot n=100, real and none arms only. | about 1 h plus a small code change |
| R2 | Only if R1 passes: all arms, plus the delegated-and-completed measure (CLAUDE.md Finding 20) as the main outcome, set before the run. | about 6-8 h |

**Kill rule (R1):** real must beat none by at least 10 points. Otherwise
drop the RLM thread and keep the older RLM results as they are.

## Order

1. Free, CPU: F0, the prior-art checks for T1 and F2, and the full-relay
   baseline for the region result.
2. GPU, about 4.5 h: T1, T2, F1, F3.
3. Only if their kill rules pass: T3, F2, R1, then T4, T5, F4, R2.
