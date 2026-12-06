# Plan: ARR resubmission (deadline 4 Jan 2027)

Written 2026-12-06. This plan is for the **ARR resubmission paper only**.
The receiver-aware tier scoring, fan-in fixes and new RLM work are a
**separate paper**: see `PLAN_PAPER2_RECEIVER_AWARE_RELAY.md`. Do not mix
the two.

Where the work lives:
- The experiment matrix (protocol v2) runs from the `exp/matrix-runner` worktree:
  `C:\Users\Student5\Projects\LAKV_wt\matrix-runner`.
- The newest code is on `exp/rlm-v2` (worktree `LAKV_wt\audit_checks`).
- Results: `results\matrix\<cell>\<arm>.jsonl`. Per-question logs:
  `logs\run_condition\<model>_<hash>\`.
- The human-readable run log is the Google Doc "Causal Audit Results 2".
  The paper-ready entries are in `docs/reassessment/RESULTS_LOG.md`
  (R-009, R-010).

## 1. Where we are (6 Dec 2026, 15:06)

Finished cells (n=300 unless noted):

| Cell | Model | Status |
|---|---|---|
| chain_qwen25_hotpot, chain_qwen25_2wiki | Qwen2.5 | done |
| chain_mistral_hotpot | Mistral | done |
| chain_qwen3_8b_hotpot | Qwen3-8B | done 6 Dec 15:06 (R-010) |
| b1_qwen25, b1_qwen25_2wiki, b1_mistral | Qwen2.5, Mistral | done |
| fanin_qwen25_hotpot, fanin_mistral_hotpot | Qwen2.5, Mistral | done |
| b5_fanin_iso_qwen25, fanin_diag_qwen25 (n=100) | Qwen2.5 | done |
| deleg_qwen25_hotpot | Qwen2.5 | 5 of 6 arms; random stopped at 25 rows |
| longctx_pilot_qwen25 (n=50) | Qwen2.5 | stopped by hand; full cell infeasible on 24 GB |

Tuning (Optuna GridSampler, 14 combos, dev n=100) is done and frozen for
Qwen2.5 (c/448), Mistral (b/128) and Qwen3-8B (b/128). Text and cache share
one setting per model on purpose (disclosed).

## 2. Next runs, in order (the user runs them)

1. **512-token control, Mistral and Qwen3-8B, real arm, n=100.**
   - Why: at 128 tokens the Reasoner is cut off on 41-43% of questions
     (Mistral real 122/300 any agent; Qwen3-8B 129/300 at the Reasoner in
     every arm). Every Mistral and Qwen3-8B number depends on this setting.
   - Cost: about 20-30 min per model.
   - Needs: a new cell in `configs/matrix.yaml` with
     `overrides: {max_new_tokens: 512}` (not written yet). `run_matrix.py`
     has no command-line override.
   - Decision rule (set now, before the run): if real at 512 differs from
     real at 128 by 5 points or more on the same questions, rerun the
     Mistral and Qwen3-8B cells at the larger budget before 4 Jan. If not,
     keep 128 and report the control.
2. **b1_qwen3_8b** (about 3.5 h). The content-matched text check on a third
   model. Qwen2.5 and Mistral both show cache = text when text carries the
   same material. This also tests whether Qwen3-8B's real vs text gap
   (60.7 vs 54.0, p=0.004) is format, as on the other two.
3. **chain_qwen3_8b_2wiki** (about 8.6 h). Only after the 512 decision.
4. **Remaining tier-1 cells**, as GPU time allows: chain_mistral_2wiki,
   Llama-3.1-8B (needs tuning first, gated access), Qwen3-4B (light tuning).

Deferred, not for 4 Jan unless something changes:
- the Qwen3-8B thinking cells (about 29 h each);
- the full long-context cell (the wrong arm needs about 14.7 h per 25
  questions on 24 GB);
- deleg_mistral_hotpot;
- the C1/C2 grids;
- the delegation redesign (moved to the paper-2 plan).

## 3. What we can claim, and what we cannot

Safe, replicated on several models and datasets:
1. A real relayed cache carries the question's information. On HotpotQA chain,
   real beats none: Qwen2.5 56.7 vs 18.3, Mistral 49.3 vs 21.7,
   Qwen3-8B 60.7 vs 20.3.
2. When text carries the same material (B1), cache and text are tied:
   Qwen2.5 56.7 vs 56.3, 2Wiki 45.0 vs 45.3, Mistral 49.3 vs 49.3
   (all p=1.0). The gap against the message-style text baseline is format,
   not channel.
3. In the chain, a wrong cache is about as bad as none on Qwen2.5 and
   Mistral (p=0.80 and 0.81). On Qwen3-8B wrong is below none as scored
   (15.3 vs 18.8, p=0.021) but not with limit hits counted as wrong
   (p=0.5). Report both views.
4. In fan-in, a wrong cache is worse than none on both models
   (p=0.0125 and p=0.0009).
5. Fan-in on Qwen2.5 loses 13 points to text (35.3 vs 48.7). The aggregator
   reads mostly the child placed last. The same tokens as plain ids score
   49.0, so the loss is in merging separate caches. On Mistral there is no
   significant gap (28.7 vs 30.7). Report this as a limitation with the
   mechanism evidence (`docs/FANIN_GAP.md`). The fix experiments belong to
   paper 2.

Do not claim:
- that cache beats text on accuracy;
- any speed benefit (not measured in these cells);
- anything from the delegation cell except "no power to detect an effect";
- the long-context pilot (74 vs 50) as established (n=50, article-cluster
  CI [0, +50]).

Settled (no longer a caveat):
- **Zeroed and random do NOT wipe the receiver's own prompt in this
  pipeline.** They replace only the relayed cache (code reading,
  `docs/AUDIT_ARM_REPLACEMENT.md` on `exp/rlm-v2`). Finding 17 applies only
  to the C2C audit script. Their 0% on Qwen2.5 and Mistral means "no usable
  relay gives no answer". It is not evidence about which part of the
  content matters.
- **On Qwen3-8B, zeroed is the same as none** (20.3 vs 20.3; identical
  prediction on 200/300). This is consistent with R-006 (Qwen3 is insensitive
  to zero keys).

Always state which view a number uses: **as scored**, or **limit hits
counted as wrong**. Mistral's real vs text is p=0.0008 in one view and
p=0.15 in the other.

## 4. The relay gate (C1) is not for this paper

The oracle that picks cache or text per question gains only +3.3 to +4.0
points over the best fixed policy (Qwen2.5 HotpotQA 56.7 to 60.7, 2Wiki
45.0 to 48.3, Mistral 49.3 to 53.0, Qwen2.5 fan-in 48.7 to 52.7). These are
in-sample upper bounds. The pre-registered kill criterion needs at least 3
points, so a real gate is unlikely to pass. Do not spend January GPU time
on it.

## 5. Hyperparameter tuning: what to say (Dr. Shylaja's question)

- Optuna, GridSampler, 14 combinations (2 templates x 7 token budgets),
  few-shot fixed at 0. HotpotQA dev split (100 questions, never test or donor
  questions), real arm only, once for text and once for cache.
- The grids are flat for Mistral and Qwen3-8B. For Qwen2.5, 128 tokens is
  too short and 256-512 is a plateau. Conclusions do not depend on a lucky
  setting.
- Bayesian/TPE search was planned and not used: with 14 points the grid is
  exhaustive, so TPE cannot find anything better.
- Text and cache share one setting per model, to remove a template
  confound. This differs from text's own best for all three models
  (disclosed). The originals are kept in `configs/frozen/*.before_share.bak`.

## 6. Housekeeping before 4 Jan

- Back up `results\matrix`, `configs\frozen` and `search\studies` from the
  matrix-runner worktree. They are untracked in git, and several cells are not
  in `LAKV_backup`.
- Push the audit branches (`exp/matrix-runner`, `exp/next-cells`,
  `exp/audit-checks`, `exp/channel-checks`).
- Run `scripts/make_tables.py` for Holm-adjusted tables. The R-009 table
  is unadjusted.
- Update the Google Doc with the finished Qwen3-8B cell (R-010).
