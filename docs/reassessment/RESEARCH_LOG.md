# Research log

What we discussed and decided, and why. Newest first. Results with numbers
live in `RESULTS_LOG.md` (referenced as R-xxx). Designs live in
`DELIVERABLE_1_AUDIT_AND_ROADMAP.md`, `PHASE1_PILOT_SPEC.md` and
`NEW_DIRECTIONS.md`.

---

## 2026-12-06 (night): fan-in screen GO; right-aligning the children fixes the fan-in loss (R-013)

- The screen passed its gate: replay and concat are exact.
- **Right-aligned** positions, with no extra tokens, recover the full 15-point gap to text on Qwen2.5 (n=100,
  Holm 0.013). This revises `docs/FANIN_GAP.md`: the loss is position, not cache independence.
- Re-encoding the conclusions also reaches text level, but does not beat it.
- Bias over-corrects at +4.
- **Decision:** run the n=300 confirmation on Qwen2.5 and Mistral (cells added, `bce5ce3`). Primary and Mistral
  no-harm rules are pre-registered in R-013.
- **Open for the paper:** why distant blocks are under-read (RoPE decay?). Do 3-4 children make it worse? Cite
  Parallel Context Windows, APE and 2611.06397 for the position and recency link.

---

## 2026-12-06 (evening): CPU work while the GPU runs

All on `exp/matrix-runner`, CPU-tested:
- `ctrl512_mistral_hotpot` / `ctrl512_qwen3_8b_hotpot` (`644c2bf`);
- `think_lite_qwen3_8b_hotpot` (`8928e45`);
- `ctrl512_mistral_hotpot_audit` (`5052e17`);
- `scripts/timing_control.py` (`c5e2c08`): interleaved, CUDA-synced timing. Its timed cache arm reproduces the
  matrix's own answers. Full suite 1965 pass.

Inventory of the 58 older run folders:
- **Correction.** They are verified in `runs_reports/claims_table_verified.md` and `claims_table_v5.md`, not
  unlogged as I said earlier.
- The masking evidence for contribution 2 is already complete: 3 models x 2 datasets, under the older protocol.
- The second-donor-seed check is already done.
- **New conflict (R-012):** Mistral wrong < none under the older protocol at 512 tokens, but wrong = none under v2 at
  128 tokens, on the same questions. Row 1b tests whether the token budget explains it.

Plan updated: `docs/plans/PLAN_JAN4_ARR_RESUBMISSION.md` rows 1b, 5b-5d, 9, §3b.

---

## 2026-12-06 (latest): paper 2 folded into the ARR plan, partly

**Literature check before deciding** (arXiv abstracts and HTML, read by a fetch agent):
- **KITE (2610.08820)** selects KV layers by measuring the receiver: one layer sent at a time, scored by the MSE of
  hidden states against the full-KV trajectory. So paper 2's thread 1 is not novel.
- **Huang et al. (2611.29107)**: blocking cross-worker attention during encoding loses quality even with full
  evidence coverage, on Qwen3-4B/8B and Llama-3.1-8B, MuSiQue and HotpotQA. They propose no fix.
- **Peng et al. (2611.06397)**: in RAG non-prefix reuse, attention peaks on the chunk before the question;
  recomputing the target chunk moved last helps.
- Together these document our fan-in phenomenon in nearby settings. Neither tests a fix in multi-agent fan-in with
  generated reasoning.

**Decision (user: "update the paper 1 arr paper plan now"):**
1. Paper 1 is the focus.
2. The fan-in merge screen (`p2_fanin_merge_qwen25`) becomes a conditional ARR experiment, with its go/no-go
   decided by about 12 Dec.
3. The zero-key attention-mass mechanism (`scripts/attention_mass.py`, 3 models) joins the ARR plan.
4. Thread 1 is dropped.

Full plan with decision rules: `docs/plans/PLAN_JAN4_ARR_RESUBMISSION.md` §3.

**Why fold in rather than keep separate:**
- The reviewers' main criticism was novelty ("empirical extension").
- A diagnosed failure plus a tested fix is a method contribution.
- The fan-in result alone is too thin for its own paper.
- The merge arms share the matrix's protocol, harness and frozen settings (`exp/rlm-v2`), so the results are
  comparable. `merge_concat == real` checks this.

---

## 2026-12-06 (later): paper 2 framework built (not the ARR paper)

**Decision (user):** build paper 2's code now, kept separate from the ARR work.
- The two code lines have diverged: span-mask/C_mask live on `feat/mask-relay`, while protocol v2 and the fan-in
  harness live on `exp/rlm-v2`. So there are two branches, each in its own worktree:
  - `paper2/receiver-profile` (`LAKV_wt\paper2-chain`, `04f0844`), thread 1;
  - `paper2/fanin-merge` (`LAKV_wt\paper2-fanin`, `0e85ada`), thread 2.
- Design, hypotheses, kill rules and commands: `docs/paper2/FRAMEWORK.md` on both branches.

**Framing.** KV ties text when the content matches (R-009), so paper 2 argues on cost and fixes the
sender-side defaults that cause KV's losses:
- what is sent: layers chosen by a sender-side score;
- what fills the gaps: zeros;
- how caches from parallel senders are merged: concatenation.

**Built and CPU-tested, no GPU run yet:**
- Thread 1: per-band receiver necessity and sufficiency scores; profiles built from them, plus sender,
  attention-mass and random baselines. 267 tests pass.
- Thread 2: five merge strategies on the real arm's saved children, using an exact cache replay checked
  bit-identical. `merge_concat == real` is the correctness gate. 2010 tests pass.

**Found:** delegation v2 (the RLM redesign) already exists on `exp/rlm-v2` as ARR cell `deleg2_qwen25_hotpot`.
It has not run.

---

## 2026-12-06: two papers, two plans; Qwen3-8B chain cell logged

**Decision (user): the work splits into two separate papers.**
- **ARR resubmission, deadline 4 Jan 2027:** the protocol v2 matrix,
  B1 content-matched checks, the 512-token control, and what to claim.
  Plan: `docs/plans/PLAN_JAN4_ARR_RESUBMISSION.md`.
- **Paper 2, not for 4 Jan:** receiver-aware tier scoring, fan-in merge
  fixes, redesigned RLM delegation. Plan:
  `docs/plans/PLAN_PAPER2_RECEIVER_AWARE_RELAY.md`.
- Keep them apart. Paper-2 experiments do not go into the ARR paper.
- Open: when paper 2 gets GPU time. By default after the 4 Jan queue.

**Results logged:**
- R-010: Qwen3-8B chain cell, finished 6 Dec 15:06.
- R-009: all other matrix cells, recomputed from the raw rows.

**Corrections to earlier statements in this session:**
- **The "zeroed/random may wipe the receiver's prompt" caveat does not
  apply to this pipeline.**
  - `docs/AUDIT_ARM_REPLACEMENT.md` (branch `exp/rlm-v2`, code reading)
    shows they replace only the relayed cache.
  - Finding 17 is specific to the C2C audit script.
  - The Google Doc's open caveat on this can be closed.
- I first said Mistral and Qwen3-8B tuning had not run. That was based on a
  3 Dec doc; both are done and frozen (b/128 each).
- A hypothesis that the `/est_bytes_norm` term in the calibration score lets
  effective rank dominate the tiers was **checked and is false**. On all
  three HotpotQA profiles, the drop set equals the bottom 30% by A·(1−V).

**Interpretation of the Qwen3-8B cell (R-010):**
- Zeroed equals none (20.3 vs 20.3, same prediction on 200/300). This is the
  third independent sign that Qwen3 ignores zero keys.
- The real vs message-style text gap (+6.7, Holm 0.0037) should be treated
  as format until `b1_qwen3_8b` runs.

**Truncation risk:**
- The Reasoner is cut off at 128 tokens on 129/300 questions (Qwen3-8B)
  and on a similar share for Mistral.
- The 512-token control is now the first run in the 4 Jan plan, with its
  decision rule written before the run.

**Relay gate (C1) parked for 4 Jan:**
- The per-question oracle choosing cache or text gains only +3.3 to +4.0
  points over the best fixed policy (in-sample upper bound).
- The pre-registered kill criterion is ≥ 3 points, so a real gate is
  unlikely to pass.

---

## 2026-11-26 (later): committed; gate built; Findings 7/8 withdrawn

**Decisions (user: "lets do all this")**
- D-1 done. Everything is committed on the new branch `feat/mask-relay` as
  `62baedf` (off `feat/research-extensions`), with the three mask-vs-zero
  result files force-added as proof of runs.
- D-2 approved: build the relay gate (C1). The kill criterion stays as
  pre-registered.

**Bug found and fixed (no saved result affected)**
- `_measure_cache_reliance` ran inside the span-mask context. Its no-cache
  counterfactual therefore also got the span mask: with no cache, span
  [0, injected_len) covers the receiver's own prompt.
- It affected only `--measure_cache_reliance` combined with C_mask, D_mask
  or the masked audit. No saved run used that combination (checked argv
  in the three mask runs).
- Fixed: the mask now applies only to the with-cache passes.
- Regression test `test_reliance_counterfactual_ignores_span_mask` fails
  when the old wrapping is put back, and passes with the fix.

**Built (CPU-tested; 255 tests pass)**
- `lakv/relay_gate.py`:
  - step features (JSD, entropies, top-1 agreement and probabilities);
  - token-level mixing (1−w)·log p_off + w·log p_relay, with a
    plausibility filter for w > 1, plus the AdaCAD schedule w_t = 1 + JSD_t;
  - cross-validated item-level gate (numpy logistic and a single-feature
    threshold), bootstrap CI against the best fixed policy, and
    `passes_kill_criterion`.
- `LAKVPipeline._generate_dual_stream`:
  - the relay stream and an all-layers-masked off stream decoded in
    lockstep;
  - tested: w=1 reproduces ordinary relay decoding, and w=0 reproduces the
    masked-audit decode.
- Config suffixes `__rw<w>` and `__adacad` (final hop only); per-sample
  `dual_stream` records.
- `--reliance_counterfactual masked`: a same-position no-relay
  counterfactual for `--measure_cache_reliance`. The default is unchanged.
- `scripts/fit_relay_gate.py`: gate evaluation per model, and the
  kill-criterion verdict across models.
- `scripts/zero_slot_attention.py`: N4, the attention mass on zero-filled
  vs real vs masked relay slots.

**Re-examined from saved data (R-008)**
- Finding 7: withdrawn.
- Finding 8: withdrawn as an architecture claim; it was a zero-fill symptom
  on both sensitive models.
- Findings 14 and 19: need a rerun on C_mask/D_mask.

**Design choices for the gate pilot (state them in the paper)**
- Base relay = `A`, passages visible (the setting where relay helps on some
  items and hurts on others; R-003). With passages hidden the gate is
  trivial: always relay.
- Dev = items 0–99. Any later confirmation must use fresh items (100+),
  never refit on them.
- Pre-transmission features (sender confidence, receiver-alone confidence
  before decoding) are **not built**. The gate currently uses features
  available only after both streams decode, so its cost is about two
  final-hop decodes. Any latency claim needs end-to-end measurement.
- Novelty check still owed before claiming the token-level variants: AdaCAD
  and CAD already do context-vs-no-context contrast for text. Our
  difference is that the "context" is a relayed KV cache with an exact
  masked counterfactual. It is a baseline as much as a method.

**GPU commands handed to the user:** see the reply of this date. They are
also listed here so they don't get lost:
1. Gate pilot, Qwen2.5 (about 1.2 h): `--configs A A__rw1 A__rw0 A__rw1.5
   A__adacad`, output `results/gate/qwen25`.
2. N4 attention mass, three models, n=20 (about 15 min each): `--configs A C
   C_mask --measure_cache_reliance`, output `results/n4/<model>`.
3. D_mask vs B_int4_kivi, same run (about 1 h).
4. Mistral audit on masked configs, n=50 (about 45 min): `C_mask
   C_mask_audit_masked C_mask_audit_mismatched_natural D_mask
   D_mask_audit_masked D_mask_audit_mismatched_natural`, with balanced
   donors.

## 2026-11-26: mask-vs-zero replicated on Qwen2.5 and Qwen3 (R-005, R-006, R-007)

**What happened**
- Qwen2.5: masking recovers C from 43% to 62% (Holm 0.005) and D from 50%
  to 61% (Holm 0.058). The masked configs score above A (56%), not
  significantly.
- Qwen3: no effect either way. C 63, C_mask 61, D and D_mask both 60, A 63.
- Verified: mask on every hop of every item; A/C/D on Qwen2.5 reproduce
  the old numbers exactly; no corruption.

**What it means**
- Finding 3 is now rewritable. Layer selection is cheap on all three models
  once dropped layers are masked. What differs between architectures is
  **sensitivity to zero-filled layers**: Mistral +27, Qwen2.5 +19, Qwen3
  about 0.
- That gives a cleaner cross-model story than Finding 3 had. It also links
  to Finding 15 (Qwen3 tolerated a fully zeroed cache) and to the C2C
  correction (zeroed arms are malformed, not empty).
- The project's headline compression config changes. On Qwen2.5, D_mask
  (61%, 37.3 MB, 3.87× vs A) now leads `B_int4_kivi` (52%, 36.4 MB) on F1
  (CI excludes 0), but only in a cross-run comparison and not on EM
  (p=0.078).
- Untested hypothesis: QK-norm explains Qwen3's insensitivity. N4
  (attention mass on zero slots, per model) would test it directly.

**Findings now needing re-examination**, since they all used zero-filled
C/D:
- 3: rewrite per R-007;
- 7: the correlation is moot, because the degradation it correlated is
  gone;
- 8: Mistral's verbose failures were a zero-fill symptom;
- 14 and 19: Mistral's "attenuated" C/D audits blamed a degraded baseline,
  which was zero-fill;
- the D vs C, D vs B_int4_kivi and A vs D comparisons in CLAUDE.md and the
  paper draft.

**Decision:** pending the user (see "next steps" in the reply of this
date).

## 2026-11-25 (evening): mask-vs-zero result on Mistral (R-004)

**What happened**
- The Mistral run of `A C C_mask D D_mask` came back. Masking dropped
  layers instead of zero-filling them recovered C from 23% to 50% (A is
  53%) and D from 27% to 44%.
- Verified:
  - the mask was applied to the right layers at both hops;
  - no corruption artefacts;
  - Holm-corrected significance.

**Literature check prompted by it.** KVComm's official code (selective
layer sharing, ICLR'26) does not zero-fill unsent layers. It keeps only
the sender's first token there and drops the rest. So:
- **C3 ("mask, don't zero") is not a novel method.** It is the established
  practice, and our zero-fill was the outlier. It is downgraded from
  "candidate contribution" to "correction + quantified warning about zero
  reconstruction".
- **Finding 3 (Mistral layer-selection collapse) must be rewritten.** It
  was mostly the zero-fill artifact.
- Findings 7, 8, 14 and 19 rest on zero-filled C/D and need re-examination.

**Open idea.** KVComm also always keeps sender layer 0 and a sink token.
Mistral's profile drops layer 0. A "mask + keep sink token" variant would
match KVComm exactly. It is not built: it would need a tiny extra payload
(token 0 of each dropped layer).

**Decision:** pending the user. Replicate on Qwen2.5 and Qwen3 first.

## 2026-11-25 (afternoon): research-upgrade brief, deliverable 1

- Wrote `DELIVERABLE_1_AUDIT_AND_ROADMAP.md`: audit, reviewer matrix,
  contributions C1–C4, roadmap, registry, cost (~145–175 GPU-hours) and
  decisions D-1 to D-10.
- **Literature:** KVComm-selective, Q-KVComm and the text/KV
  media-selection paper all **always** communicate, with fixed or
  latency-driven choices. None models accuracy risk or abstains.
  - This is the gap for C1: a per-input, risk-aware receiver gate using
    the exact masked counterfactual.
  - Risk: it reads as "AdaCAD for KV". AdaCAD on the text transcript is a
    required baseline.
- **Statistics audit:** the timeout claim is wrong in two places (R-002).
- **Pre-registered kill criterion for C1:** the gate beats the best fixed
  policy by ≥3 points on dev (95% CI excluding 0) on ≥2 of 3 models.

## 2026-11-25 (midday): new directions; masking infrastructure

- **Built:**
  - `lakv/span_mask.py` (per-layer mask or bias on the relayed span);
  - `C_mask`/`D_mask`;
  - the `masked` audit mode;
  - `relay_segments` logging;
  - `text_transcript` (content-matched text control).
- 242 CPU tests pass.
- **Cheng et al. read (§1–7 verbatim):**
  - Their calibrated regime already shows content matters when the relay
    is the only route. Our route-dependence claim is **not novel**.
  - Their zero arm shows the same architecture split as ours (Nemo and
    phi-4 at 0/500), unexplained.

## 2026-11-25 (morning): Phase 0 approved; Phase 1 infrastructure

- **Withdrawn (user decision):** the 30/23-point wrong-cache harm claim and
  "KV amplifies harm vs text". Both were zero-padding/truncation artifacts.
- **Built:**
  - natural-length donors, zero-tail and position-gap controls;
  - balanced donor schedules;
  - neutral prompts;
  - full per-hop logging;
  - the analysis scripts.
- The n=20 pilot was specified. It has **not been run**.

## Standing rules (from the user)

- The user runs all GPU jobs. I hand over exact commands.
- No invented results. Untested hypotheses are never called findings.
- No novelty claims without a direct literature comparison.
- Keep this log and `RESULTS_LOG.md` updated after every result or
  decision.
