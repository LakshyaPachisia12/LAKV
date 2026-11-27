# PLAN.md: ARR resubmission (deadline 4 Jan 2027)

Tick a box only when its test passes. Work on an `exp/...` branch. See
`CLAUDE.md` for the rules.

## Phase 0: check the old pipeline (do first)

- [ ] **A1 cache = text test.** Same model, greedy decoding, about 50
  HotpotQA questions. Compare (a) logits and answers when the cache is
  relayed with (b) the same tokens given as text. Decode the receiver's full
  context for 3 examples. Check position ids and mask continuity.
  Pass: same answers on almost all questions, near-identical logits.
  - Note: `tests/test_cache_relay_parity.py` only checks the cache
    extract/rebuild round trip on one prefix. It is not A1.
  - Built: `scripts/a1_cache_equals_text.py` (helpers in
    `harness/a1_checks.py`, tests in `tests/test_a1_checks.py`).
  - CPU check passed 2026-11-26, Qwen2.5-1.5B fp32, n=3, 24-64 tokens:
    exact relay (K/V rel. error ~2e-7, KL ~7e-9, top-1 100%). This is
    not the gate. The gate is the 7B bf16 GPU run, n=50.
  - Pass rule changed before any GPU run: top-1 agreement is counted at
    decisive positions only (text-arm margin >= 1 logit), because bf16
    rounding flips near-ties (seen in a 1.5B bf16 smoke run).
  - Status 2026-11-27 (box stays open: the gate is not passed): the 7B bf16
    run FAILED the frozen rule (answer agreement 0.92, no continuity or
    length problems; `logs/A1_FOLLOWUP.md`). It PASSED in fp32 on
    Qwen2.5-3B and Qwen3-1.7B (answer agreement 1.0). The A1 v2 variant
    (`scripts/a1_cache_equals_text_v2.py`, D3 stream, answer agreement
    reported not gated) is written and is being run on real weights; its
    result is not in yet.
- [x] **Log audit.** For the headline cells, check that we still have
  per-question results, exact prompts for every agent and condition, seeds
  and package versions. Write what is missing in `logs/AUDIT.md`.
  Done 2026-11-26: `scripts/audit_logs.py`, `logs/AUDIT.md`. All 7 cells
  reproduce from the saved files. Prompts are not logged per question.
  The Qwen2.5 n=100 none arm has no run metadata.
- [ ] **Decision.** If A1 passes and the logs are usable, keep the old
  pipeline. If not, build the thin harness (relay, controls, scoring and
  stats only, no compression modules).

## Phase 1: gates

- [ ] **A2 reproduce three old numbers:** Qwen2.5 HotpotQA real vs none
  (about 51.7 vs 18.7 on 300), the Mistral 2Wiki wrong-cache result, and one
  Qwen3 cell. They must match within sampling error.
- [x] **A3 stats unit test** on fake data with known answers (exact
  McNemar, bootstrap CI). Done 2026-11-26: `harness/stats.py`,
  `tests/test_harness_stats.py` (14 tests: hand-worked McNemar values
  including the reviewer's 0-vs-2 case p=0.5, a scipy cross-check, a
  bootstrap width check against the normal approximation, Holm, and
  timeouts counted two ways).
- [ ] **B4 recompute all stats from discordant counts.** Print discordant
  counts. Report timeouts as wrong and as excluded. Raise the generation
  budget so timeouts are rare. Check the Holm claim in
  `docs/latex/main_v9.tex` against the corrected statistics.
- [x] **Explain "100 (92)":** why paired n is lower than n in some cells.
  Done 2026-11-26: the length-matched arm skips questions with no donor
  within ±5% of their cache length. That is the only skip reason in all 7
  cells. See `logs/AUDIT.md`.
- [ ] **Repetition-penalty asymmetry** (found in the audit, untested):
  with penalty 1.05, the none arm penalizes the receiver's prompt tokens
  and the cache arm does not. Measure it before B2.
- [ ] Optional **A4:** run one cell on the released harness of Cheng et al.
  and compare the direction and size. Check its licence before reusing any
  code.

## Phase 2: reviewer fixes

- [ ] **B1 content-matched text control.** Four arms: real text, real cache,
  wrong text, wrong cache. The wrong donor evidence is the same, with the
  same length and the same format, in both channels. 3 models, n of 300 or
  more.
- [ ] **B2 no-cache prompt.** Identical template in all arms. Run no-cache
  with an empty slot and with same-length neutral filler text. Report both.
- [ ] **B3 Qwen3 thinking and non-thinking.** Larger token budget in
  thinking mode.
- [ ] **B5 fan-in isolation.** Replace one sender at a time with wrong or
  none, permute the order, match total length, and run the shift control.
  Add an aggregator-only baseline.
- [ ] **B6 timing.** Time per phase (prefill, decode, transfer) per hop for
  cache relay versus text relay. Log GPU memory.
- [ ] **Prompts appendix.** Export every prompt template, chat template and
  generation setting into one file.
- [ ] **Release.** Anonymised code, prompts and per-question logs, with a
  README and the exact commands.

## Phase 3: coverage (minimum scope)

- [ ] 5 or more models: Qwen2.5-7B, Qwen3-4B, Qwen3-8B, Llama-3.1-8B,
  Mistral-7B-v0.3. Add Gemma-3-4B if the cache code handles its mixed local
  and global layers.
- [ ] Layouts: sequential chain, fan-in, RLM delegation.
- [ ] Datasets: HotpotQA, 2Wiki, plus one long-context set (QuALITY dev or
  Qasper). GSM8K as a negative control. Check size and licence first.
- [ ] Controls in core cells: real, none, wrong (length-matched), zeroed,
  random. n of 300 or more. Start each new cell at about n=100 and scale
  only what looks interesting.
- [ ] Fill the two missing cells (Need curve and Region ablation for
  Mistral 2Wiki and Qwen3 2Wiki).

## Phase 4: new findings (all of C1 and C2, and one of C7 or C8)

- [ ] **C1 mechanism.** Attention mass on zeroed slots per model. Damage
  versus fraction zeroed. Mask fix on every model. Qwen3 q_norm/k_norm test.
  trunc15 versus fill15 with mask.
- [ ] **C2 graded need.** Hide 0, 1, 2 and all gold passages. Several donor
  draws. Test the interaction between need and condition (logistic
  regression with an interaction term).
- [ ] **C7 hop depth.** Chains of 2, 3, 4 and 5 agents with real, none and
  wrong at every hop.
- [ ] **C8 RLM delegation.** n of 300 or more, depth 1 to 3, 3 models, with
  a text-delegation baseline. Current result at n=48: real 22.9 equals
  wrong 22.9.

Stretch (only if the minimum is on track): C3 interface-versus-content
split, C4 wrongness ladder, C5 conflict test, C6 key/value swap, C9 minimal
sufficient cache, C10 present-versus-used probe, C11 fan-in with more
senders, debate and critic-loop layouts, HiddenBench, compression appendix.

## Phase 5: hyperparameter search

- [ ] Copy `hp_common.py`, `sweep_grid.py`, `search_optuna.py` and
  `plot_results.py` into `search/`. Replace the stub `run_condition()` with a
  call into the harness (it returns one 0 or 1 per question).
- [ ] Grid sweeps for the curves (pad length, fraction zeroed, hidden
  passages, hops).
- [ ] Optuna on the dev split for the fair text baseline (max tokens, prompt
  template, few-shot count). The best setting is run once on test and
  applied to all arms.
- [ ] Never tune the wrong, none, zeroed or random arms. Report all trials.
  Put the search space in the appendix.

## Phase 6: paper

- [ ] **Author response (due 30 Nov):** one general response and one per
  review, each under 5,000 characters, text only, no links. Disclose the
  padding confound, concede the novelty point, correct the statistics, and
  list the planned revisions.
- [ ] Rewrite related work with a table of what Cheng, Zhang & Emu, Baquero
  & Brito and we each test.
- [ ] One main question and a claims table with the strength of evidence.
  Compression goes to the appendix.
- [ ] New title (no question mark), chosen after the results.
- [ ] Explanation-of-revisions PDF, link to #6698, reviewer preference.
- [ ] Submit to ARR on 4 Jan.

## Kill and cut rules

- If A1 fails: stop and fix the harness before any new run.
- If A2 does not reproduce: find the reason before the grid.
- If the minimum scope slips by mid-December: cut stretch items first.
  Never cut the reviewer fixes.
- A null result is still a finding. Report it.
