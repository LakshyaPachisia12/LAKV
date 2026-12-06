# Results log (paper-ready)

One entry per verified result. Newest first. Each entry gives:
- run directory and exact command;
- table;
- paired statistics;
- the integrity checks done;
- interpretation;
- what the result does **not** show;
- paper status.

Discussion and decisions go in `RESEARCH_LOG.md`.

**Conventions:**
- Accuracy is exact match on HotpotQA (the `correct` field). F1 is mean
  token F1.
- McNemar tests are exact and two-sided; Holm is applied within the
  entry's comparison family.
- Bootstrap: 10,000 paired resamples over items, seed 0.
- "90% CI" is used for equivalence (TOST) statements.

---

## R-013 Fan-in merge screen: the "last child is read" loss is position, and right-aligning the children removes it (Qwen2.5, n=100)

**Run:** cell `p2_fanin_merge_qwen25` (6 Dec 2026, 15:44-17:26), worktree `LAKV_wt\paper2-fanin`, branch `paper2/fanin-merge`
(code `0e85ada`, built on `exp/rlm-v2`, protocol v2).
```
python scripts\run_matrix.py --cell p2_fanin_merge_qwen25
```
- Rows: `results\matrix\p2_fanin_merge_qwen25\<arm>.jsonl`.
- Logs: `logs\run_condition\Qwen2.5-7B-Instruct_0311af\hotpotqa_fanin_*_b1_explicit_tok448_seed0.jsonl`.
- Settings: HotpotQA test questions 0-99, two children (5 passages each), the aggregator sees no passages, frozen
  c/448.
- The merge arms reuse the real arm's logged children, with caches rebuilt by exact replay, so only the merge
  differs between arms.

| Arm | What reaches the aggregator | Accuracy [95% CI] | Refusals | Aggregator prefill tokens | Relayed cache |
|---|---|---|---|---|---|
| real | both caches, concatenated, child 1 shifted after child 0 | 38.0 [29, 48] | 19 | 119 | 1,984 |
| merge_concat (gate) | the same, rebuilt | 38.0 | 19 | 119 | 1,984 |
| real@text | the children's output texts only, no cache | 53.0 [43, 63] | 5 | 330 | 0 |
| **merge_right_aligned** | the same caches, each child's keys rotated so its last token sits just before the aggregator (positions overlap) | **53.0 [43, 63]** | 8 | **119** | 1,984 |
| merge_reencode | the concat cache, plus the outputs re-encoded after it | 53.0 [43, 63] | 5 | 330 | 1,984 |
| merge_reencode_evidence | prompt caches only, plus the outputs re-encoded | 51.0 [41, 61] | 3 | 330 | 1,785 |
| merge_bias_b1 | concat, +1 logit on child 0's block | 48.0 | 7 | 119 | 1,984 |
| merge_bias_b2 | concat, +2 | 51.0 | 2 | 119 | 1,984 |
| merge_bias_b4 | concat, +4 | 33.0 | 5 | 119 | 1,984 |

**Paired statistics:** exact McNemar, paired bootstrap (10,000 resamples, seed 0), Holm over the six strategies
against real, as pre-registered in `docs/paper2/FRAMEWORK.md` §5.

| Strategy vs real | Strategy-only / real-only | p | Holm p | Δ [95% CI] |
|---|---|---|---|---|
| right_aligned | 19 / 4 | 0.0026 | **0.013** | +15.0 [+6, +24] |
| reencode | 18 / 3 | 0.0015 | **0.0089** | +15.0 [+7, +24] |
| reencode_evidence | 18 / 5 | 0.011 | **0.043** | +13.0 [+4, +22] |
| bias_b1 | 13 / 3 | 0.021 | 0.058 | +10.0 [+3, +18] |
| bias_b2 | 20 / 7 | 0.019 | 0.058 | +13.0 [+3, +23] |
| bias_b4 | 18 / 23 | 0.53 | 0.53 | −5.0 [−18, +8] |

Against real@text (unadjusted): right_aligned 7/7, p=1.0; reencode 4/4, p=1.0; reencode_evidence 3/5, p=0.73;
real 4/19, p=0.0026.

**Accuracy by which child wrote the gold answer.** Groups come from the real arm's child outputs, normalised
substring match: child 0 only 31, child 1 only 27, both 16, neither 14, yes/no 12.

| Arm | Child 0 only | Child 1 only | Both | Neither | Yes/no |
|---|---|---|---|---|---|
| real | **12.9** | 48.1 | 75.0 | 0.0 | 75.0 |
| real@text | 67.7 | 44.4 | 75.0 | 0.0 | 66.7 |
| **right_aligned** | **64.5** | 48.1 | 75.0 | 0.0 | 66.7 |
| reencode | 61.3 | 51.9 | 75.0 | 0.0 | 66.7 |
| reencode_evidence | 61.3 | 51.9 | 68.8 | 0.0 | 58.3 |
| bias_b2 | 61.3 | 44.4 | 75.0 | 7.1 | 58.3 |
| bias_b4 | 48.4 | **11.1** | 50.0 | 7.1 | 50.0 |

**Integrity checks:**
- **Gate passed.** merge_concat's aggregator generated ids are identical to real's on 100/100 questions, and so are
  the children's records. The replay is exact.
- **Reproducible.** The real arm here gives the same predictions as the real arm of the earlier
  `fanin_qwen25_hotpot` cell (`matrix-runner`) on the same 100 questions, 100/100.
- Garbage scan of final answers (CJK, repeats, character runs): 0 in every arm.
- Limit hits: 1 per arm, 2 in bias_b4.
- Arm order in the cell: real, merge_concat, real@text, then the strategies. About 7 s per question each.

**Interpretation:**
1. **The fan-in loss is about position.** Right-aligning only changes RoPE positions: no extra tokens, no extra
   compute. It recovers the whole 15-point gap to text, and on child-0-only questions it lifts accuracy from 12.9 to
   64.5 without losing child-1-only questions (48.1 = 48.1).
   - This **revises** the `docs/FANIN_GAP.md` verdict ("mostly a limitation of merging independent caches"). That
     verdict was built on the order reversal, which moved the problem rather than removing it.
   - What the aggregator under-reads is the block **far from it in position**. Independence is not needed to explain
     the loss.
2. **Cost.**
   - Right-aligned matches text (53 = 53) while the aggregator prefills 119 tokens instead of 330, and the children's
     2k-token caches are reused, not recomputed.
   - Re-encoding the conclusions reaches the same 53 at the text arm's prefill cost. It does not beat text, so at
     n=100 the relayed evidence adds nothing beyond the conclusions.
3. **Bias works at moderate strength and over-corrects at +4.** At +4 the child-1-only questions fall from 48.1 to
   11.1, the mirror image of the original loss. Neither b1 nor b2 survives Holm.

**Does not show:**
- n=300 (n=100 gives about ±10-point CIs).
- Any second model. Mistral fan-in showed no cache/text gap at n=300, so it is the test that the fix does no harm.
- More than two children.
- Why the model under-reads distant blocks (RoPE long-range decay is the obvious candidate; not measured).
- Latency.

**Paper status:** the go/no-go rule passed (PLAN_JAN4 row 3). Contribution 3 becomes diagnosis plus fix, pending the
n=300 confirmation cells `p2_fanin_merge_qwen25_n300` and `p2_fanin_merge_mistral_n300` (`paper2/fanin-merge`
`bce5ce3`).

**Pre-registered for the confirmation:**
- Primary: right_aligned vs real on Qwen2.5, Holm over {right_aligned, reencode}.
- Mistral: right_aligned no worse than real by more than 3 points.

---

## R-012 Mistral chain: wrong vs none differs between protocols on the same questions (CPU, from saved rows)

No new GPU run. Questions 0-99 of HotpotQA, hidden chain (receivers see no passages), Mistral-7B-v0.3.

| Source | Protocol, budget | Paired n | Wrong | None | Wrong-only / none-only | Exact p |
|---|---|---|---|---|---|---|
| `logs/AUDIT_generated.md` (`exp/rlm-v2`), claims row 20 cells | older protocol, 512 tokens | 89 | 14.6 | 23.6 | 4 / 12 | ≈0.08 |
| `results/matrix/chain_mistral_hotpot` (v2) | protocol v2, frozen b/128 | 95 | 22.1 | 22.1 | 3 / 3 | 1.0 |

- On Mistral 2Wiki the older protocol also gave wrong below none: 15.4 vs 26.4, 3/13, p≈0.021 (claims row 55).
- For comparison:
  - v2 Qwen2.5 on questions 0-99: 22.6 vs 20.4, p=0.63;
  - v2 Qwen3-8B on questions 0-99: 16.0 vs 21.3, 0/5, p=0.06. Over 300 questions: p=0.021 as scored.
- Under v2, 45 of the 100 Mistral wrong-arm questions hit the 128-token limit in some agent.

**Interpretation, not yet tested.** The protocol changes and the 4x smaller token budget are confounded. A truncated
donor chain may carry less misleading reasoning, which would weaken the wrong cache's harm.

`ctrl512_mistral_hotpot_audit` (none and wrong at 512 tokens, v2, the same questions) separates the two. Until it
runs, "wrong ≈ none in the chain" must be stated as a 128-token, protocol-v2 result.

**Paper status:** a caveat on the chain wrong-vs-none claim, pending row 1b.

---

## R-011 Content-matched relay: the same answers at 17-22x less receiver prefill (CPU, from the B1 logs)

No new GPU run. Recomputed on 6 Dec from the per-question logs of the B1 cells:
- `LAKV_wt\matrix-runner\logs\run_condition\Qwen2.5-7B-Instruct_0311af\hotpotqa_A_nopass{,_text}_b1_explicit_tok448_b1_seed0.jsonl`;
- `LAKV_wt\matrix-runner\logs\run_condition\Mistral-7B-Instruct-v0.3_32191a\hotpotqa_A_nopass{,_text}_b1_tok128_b1_seed0.jsonl`.

These cover test questions 0-299, with no skipped rows. In the B1 text arm the receiver re-reads, as ordinary input
ids, exactly the token stream the cache holds (`docs/B1_TEXT_ARM.md` on `exp/rlm-v2`). `b1_relay` confirms
`cache_len == text_len` at every hop.

| HotpotQA, n=300 | Accuracy, cache vs text | Identical final answer | Receiver prefill tokens, hops 1+2 (mean) | Final-hop latency (mean) | Wall time per question, mean (median) |
|---|---|---|---|---|---|
| Qwen2.5 (c/448) | 56.7 vs 56.3 | 287/300 (95.7%) | **228 vs 3,827 (16.8x)** | 0.35 s vs 1.89 s | 10.91 (10.34) vs 13.46 (10.88) s |
| Mistral (b/128) | 49.3 vs 49.3 | 286/300 (95.3%) | **177 vs 3,963 (22.4x)** | 0.40 s vs 5.49 s | 9.14 (8.25) vs 17.16 (8.97) s |

**What is solid:**
- The token counts are exact, read from the logged `prompt_ids`.
- With the cache, the receivers prefill only their own prompts, about 114 tokens per hop for Qwen2.5. The rest
  arrives as cache (relayed lengths 1,693 and 1,904).
- With text, they re-encode the whole transcript.
- The answers are the same in about 96% of questions, and the accuracy is equal.

**What is not solid yet:** the latency columns.
- The arms ran one after the other in the cell (text first), not interleaved, on a GPU that was not checked for
  idleness.
- Means and medians disagree strongly (Qwen2.5 wall medians 10.34 vs 10.88 s), so outliers drive the means.
- A controlled timing run is needed before any latency number is cited: the same questions, arms interleaved, CUDA
  synchronised, idle GPU.

**Noise floor, a side result:** the 13-14 differing answers out of 300 come from numerics. It is the same token
stream, built once incrementally (cache) and once in a single prefill (text). That gives answer agreement of 95.7% and
95.3% at n=300. The A1 gate itself failed at n=50 (0.92) under its frozen rule. Report this as supplementary
evidence next to it, and **never** as "A1 passed".

**Interpretation:** this turns contribution 1 from "cache = text" (close to an identity) into an efficiency result:
**the same answers as re-reading the full transcript, at about 1/17 to 1/22 of the receivers' prefill.** The older
message-style text arm is cheaper, but it carries only the sender's reasoning, not the passages. Its accuracy gap
(Qwen2.5 −4.0, Mistral −7.6, Qwen3-8B −6.7) is mostly missing evidence, not "format".

**Does not show:** latency (see above); the Qwen3-8B B1 cell (not yet run); bytes moved between machines
(single process).

**Paper status:** ARR contribution 1, token counts only. Latency waits for the controlled timing run.

---

## R-010 Qwen3-8B chain, HotpotQA, protocol v2 matrix cell (n=300)

**Run:** cell `chain_qwen3_8b_hotpot`, 6 Dec 2026 07:59–15:06, machine A,
worktree `LAKV_wt\matrix-runner` at commit `6d54d12`.

```
python scripts\run_matrix.py --cell chain_qwen3_8b_hotpot
```

- Rows: `results\matrix\chain_qwen3_8b_hotpot\<arm>.jsonl`.
- Per-question logs: `logs\run_condition\Qwen3-8B_a82fd5\hotpotqa_*_b1_tok128_seed0.jsonl`.

**Settings** (frozen, `configs\frozen\Qwen3-8B.json`):
- template `v2_neutral_b`, `max_new_tokens` 128 for every agent, few-shot 0;
- non-thinking mode, greedy decoding, seed 0;
- receivers see no passages (`A_nopass`), so the passages reach them only
  through the relay;
- test split = questions 0–299;
- wrong-arm donors from questions 300–399, length-matched within 5%.

| Arm | Scored | Accuracy as scored [95% CI] | Limit hits counted as wrong | Any-agent limit hits | Hits per agent (Reasoner / Verifier / Finalizer) |
|---|---|---|---|---|---|
| real (cache) | 300 | 60.7 [55.0, 66.3] | 33.7 | 139 | 129 / 55 / 0 |
| real@text | 300 | 54.0 [48.3, 59.7] | 29.0 | 151 | 129 / 56 / 0 |
| none | 300 | 20.3 [16.0, 25.0] | 9.0 | 200 | 129 / 142 / 0 |
| wrong | 287 | 15.3 [11.5, 19.5] | 10.1 | 134 | 129 / 10 / 1 |
| zeroed | 300 | 20.3 [15.7, 25.0] | 9.3 | 177 | 129 / 102 / 0 |
| random | 300 | 0.0 [0.0, 0.0] | 0.0 | 293 | 129 / 233 / 245 |

**Paired statistics** (`harness/stats.py`):
- exact McNemar test and paired bootstrap, 10,000 resamples, seed 0;
- Holm over the 5 arm-vs-real comparisons of each view (the
  `make_tables.py` convention);
- wrong vs none is secondary, so it gets no Holm.

| Comparison | View | n | Accuracy | First-only / second-only | Exact p | Holm p | Δ [95% CI] |
|---|---|---|---|---|---|---|---|
| real vs real@text | as scored | 300 | 60.7 vs 54.0 | 32 / 12 | 0.0037 | 0.0037 | +6.7 [+2.7, +11.0] |
| real vs real@text | hits as wrong | 300 | 33.7 vs 29.0 | 23 / 9 | 0.020 | 0.020 | +4.7 [+1.0, +8.3] |
| real vs real@text | hits excluded | 142 | 64.1 vs 58.5 | 13 / 5 | 0.096 | 0.096 | +5.6 [0.0, +11.3] |
| real vs none | as scored | 300 | 60.7 vs 20.3 | 129 / 8 | 3e-29 | 9e-29 | +40.3 [+34.0, +46.3] |
| real vs wrong | as scored | 287 | 60.6 vs 15.3 | 134 / 4 | 9e-35 | 3e-34 | +45.3 [+39.4, +51.6] |
| real vs zeroed | as scored | 300 | 60.7 vs 20.3 | 130 / 9 | 1e-28 | 3e-28 | +40.3 [+34.0, +46.3] |
| real vs random | as scored | 300 | 60.7 vs 0.0 | 182 / 0 | 3e-55 | 2e-54 | +60.7 [+55.0, +66.0] |
| wrong vs none | as scored | 287 | 15.3 vs 18.8 | 3 / 13 | 0.021 | — | −3.5 [−6.3, −1.0] |
| wrong vs none | hits as wrong | 287 | 10.1 vs 8.7 | 12 / 8 | 0.50 | — | +1.4 [−1.7, +4.5] |
| wrong vs none | hits excluded | 94 | 20.2 vs 25.5 | 2 / 7 | 0.18 | — | −5.3 [−11.7, 0.0] |

**Integrity checks:**
- All six arms have 300 rows, from git commit `6d54d12`, with identical
  params apart from `arm`.
- Accuracies recomputed from the per-question logs match the matrix files.
  The logs count the 13 unscored wrong rows as 0, which gives 14.7 instead
  of 15.3.
- 13 wrong rows are unscored because no donor was within 5% length: qids
  7, 13, 27, 44, 92, 99, 178, 199, 222, 239, 251, 276, 285.
- Garbage scan of final answers (CJK, 5-fold word repeats, runs of 10
  identical characters):
  - real, text, none, wrong and zeroed: 0;
  - random: 44, plus 3 empty. Random outputs are code and punctuation
    fragments (e.g. "```", "_opcodeopyright ticking…"), so its 0% is real
    output, not a scoring bug.
- The Reasoner hits the 128-token limit on the **same 129 questions in
  every arm**. That is expected, because hop 0 runs before any relay is
  substituted. But it means **43% of Reasoner outputs are cut off** at the
  frozen budget. The Finalizer never hits the limit, except in random and
  once in wrong.
- **Zeroed vs none:** identical final prediction on 200 of 300 questions;
  57 right in both, 4 right only in zeroed, 4 right only in none.
- Zeroed and random replace only the relayed cache, not the receiver's own
  prompt (code reading, `docs/AUDIT_ARM_REPLACEMENT.md`, branch
  `exp/rlm-v2`). Audit logs show `mode: zeroed` at agents 1 and 2.

**Interpretation:**
1. The real relay carries the question's information on Qwen3-8B too:
   +40 points over none. This replicates Qwen2.5 (56.7 vs 18.3) and
   Mistral (49.3 vs 21.7) under protocol v2.
2. **A zeroed cache behaves like no cache on Qwen3-8B** (20.3 vs 20.3,
   mostly identical predictions). On Qwen2.5 and Mistral zeroed gives 0.0.
   This is a third, independent confirmation that Qwen3 is insensitive to
   zero keys (R-006, R-007, Finding 15). It is the cleanest version so
   far: the zeroed arm leaves the receiver exactly at the no-relay level.
3. Cache beats the message-style text baseline: +6.7 as scored, Holm
   0.0037. The gap shrinks to +4.7 with hits counted as wrong and is not
   significant with hits excluded. On Qwen2.5 and Mistral the same kind of
   gap vanished in the content-matched (B1) check, so treat this as format
   until `b1_qwen3_8b` runs.
4. Wrong vs none depends on the view (p=0.021 as scored, 0.50 with hits as
   wrong). No stable claim.

**Does not show:**
- How results change at a larger token budget. With 43% of Reasoner outputs
  truncated, the 512-token control (PLAN_JAN4 §2) must run before these
  numbers are final.
- Thinking mode.
- Any latency claim.

**Paper status:** ARR resubmission main table (Qwen3-8B row), reported in
both limit-hit views, pending the 512-token control and `b1_qwen3_8b`.

---

## R-009 Protocol v2 matrix cells, 1–5 Dec 2026 (recomputed 6 Dec from the raw rows)

All cells come from `LAKV_wt\matrix-runner\results\matrix\` (fan-in
diagnostic: `LAKV_wt\audit_checks\results\matrix\`).

Common settings:
- n=300 unless noted;
- receivers see no passages;
- frozen settings per model: Qwen2.5 c/448; Mistral and Qwen3-8B b/128.

Numbers are **as scored**, with exact McNemar p, **not Holm-adjusted**.
For per-cell narrative, audits and the hits-as-wrong view, see the Google
Doc "Causal Audit Results 2".

| Cell | real | real@text (p vs real) | none | wrong (n) | zeroed | random | wrong vs none p |
|---|---|---|---|---|---|---|---|
| chain_qwen25_hotpot | 56.7 | 52.7 (0.065) | 18.3 | 16.9 (284) | 0.0 | 0.0 | 0.80 |
| chain_qwen25_2wiki | 45.0 | 42.7 (0.25) | 21.0 | 24.7 (296) | 1.0* | 0.0 | 0.13 |
| chain_mistral_hotpot | 49.3 | 41.7 (0.0008) | 21.7 | 20.2 (287) | 0.0 | 0.0 | 0.81 |
| fanin_qwen25_hotpot | 35.3 | 48.7 (<0.0001) | 19.3 | 13.0 (284) | 0.3 | 0.0 | 0.0125 |
| fanin_mistral_hotpot | 28.7 | 30.7 (0.46) | 24.0 | 17.0 (283) | 0.0 | 0.0 | 0.0009 |

\* 0.3 with limit hits counted as wrong (the Google Doc's view).

Content-matched (B1) cells. The text arm carries the same stream the cache
holds:

| Cell | real | real@text | real vs text (only-real / only-text, p) | wrong | wrong@text | wrong vs wrong@text |
|---|---|---|---|---|---|---|
| b1_qwen25 | 56.7 | 56.3 | 3 / 2, p=1.0 | 16.8 | 16.8 | 0 discordant |
| b1_qwen25_2wiki | 45.0 | 45.3 | 0 / 1, p=1.0 | 23.6 | 24.2 | 0 / 2, p=0.5 |
| b1_mistral | 49.3 | 49.3 | 2 / 2, p=1.0 | 20.4 | 20.4 | 0 discordant |

Other cells:
- **b5_fanin_iso_qwen25** (n=100): no arm differs from real (all p ≥ 0.22).
- **fanin_diag_qwen25** (n=100): real 38.0 vs `fanin_text_ids` 49.0,
  p=0.027.
- **deleg_qwen25_hotpot:** all arms are at the no-relay level.
  - As scored: real 16.7, text 21.0 (p=0.041), none 19.3, wrong 16.5,
    zeroed 14.3.
  - Hits as wrong: 15.3, 18.3 (p=0.15), 17.7, 15.4, 13.0.
  - The random arm stopped at 25 rows.
- **longctx_pilot_qwen25** (n=50): real 74.0 vs none 50.0, p=0.0118. The
  article-cluster CI for the difference is [0, +50]. The wrong arm has only
  25 rows.

**Integrity:** every number above was recomputed from the jsonl rows on
6 Dec and matches the Google Doc, apart from the view noted for 2Wiki
zeroed. In chain_mistral_hotpot the first two agents hit the 128-token limit
on 122 of 300 real questions.

**Interpretation:**
1. When text carries the same material, cache and text are tied on both
   models and both datasets (B1). The message-style gaps are format, not
   channel.
2. In the chain, wrong ≈ none on Qwen2.5 and Mistral.
3. In fan-in, wrong < none on both models.
4. The Qwen2.5 fan-in loss comes from merging separate caches
   (`docs/FANIN_GAP.md`). Mistral shows no significant fan-in gap.
5. The delegation cell had no power (design problem). Do not report it as a
   null.

**Does not show:** latency; thinking mode; Holm-adjusted families (run
`scripts/make_tables.py`); any result at a token budget other than the
frozen one.

**Paper status:** ARR resubmission main and secondary tables. See
`docs/plans/PLAN_JAN4_ARR_RESUBMISSION.md`.

---

## R-008 Findings 7 and 8 re-checked under masking (CPU, from the R-004–R-006 runs)

No new GPU run. Recomputed from the three `results/mask_vs_zero/` runs (same
100 items per model).

**Finding 7 ("calibration confidence points the wrong way").** Tier
separation is from the profiles (as in CLAUDE.md). Degradation = A − config,
mean F1 points, from these runs.

| Model | Tier separation | A − D (zero-fill) | A − D_mask | A − C_mask |
|---|---|---|---|---|
| Qwen2.5 | 0.491 | +7.2 | −5.1 | −5.6 |
| Qwen3 | 0.591 | +0.6 | +2.1 | +1.1 |
| Mistral | 0.673 | +25.2 | +8.7 | +2.0 |

- The original claim: Mistral's calibration looks most decisive, yet Mistral
  degrades most, so confidence "points the wrong way".
- Under masking, the degradation ranking matches the separation ranking
  exactly (Spearman 1.0 for both masked columns), the opposite of the
  claim. Neither direction means anything: with 3 models, a perfect rank
  match happens by chance 1 time in 6.
- **Status: Finding 7 is withdrawn.** It was a statement about zero-fill
  damage. With 3 models it was never testable as a correlation.

**Finding 8 ("failures differ in kind across architectures").** Length of
*wrong* answers (characters):

| Model | Config | n wrong | Mean | Median | > 150 chars | Max |
|---|---|---|---|---|---|---|
| Mistral | A | 47 | 23.2 | 16 | 0.0% | 99 |
| Mistral | C (zero) | 77 | 83.1 | 16 | 5.2% | 2052 |
| Mistral | C_mask | 50 | 16.7 | 12.5 | 2.0% | 154 |
| Mistral | D (zero) | 73 | 73.4 | 17 | 9.6% | 1454 |
| Mistral | D_mask | 56 | 16.5 | 13 | 0.0% | 85 |
| Qwen2.5 | A | 44 | 15.5 | 13 | 0.0% | 44 |
| Qwen2.5 | C (zero) | 57 | 49.1 | 13 | 1.8% | 1558 |
| Qwen2.5 | C_mask | 38 | 21.2 | 15 | 0.0% | 147 |
| Qwen2.5 | D (zero) | 50 | 17.7 | 10 | 2.0% | 205 |
| Qwen2.5 | D_mask | 39 | 16.3 | 13 | 0.0% | 44 |
| Qwen3 | A | 37 | 17.4 | 13 | 0.0% | 55 |
| Qwen3 | C (zero) | 37 | 22.0 | 14 | 0.0% | 103 |
| Qwen3 | C_mask | 39 | 31.1 | 18 | 2.6% | 199 |
| Qwen3 | D (zero) | 40 | 22.1 | 15 | 0.0% | 105 |
| Qwen3 | D_mask | 40 | 28.6 | 17 | 2.5% | 199 |

- Mistral's long fabricated tails (Finding 8's evidence: mean ~109 chars,
  max 1454) appear only under zero-fill. Masked Mistral failures are as
  short as Qwen's.
- Qwen2.5's zero-filled C shows the same long tail (max 1558). So this is
  not a Mistral property at all.
- **Status: Finding 8 is withdrawn as an architecture claim.** Restated:
  zero-filled layers induce long, fabricated answers on the models that
  are sensitive to zero-fill (R-007). Medians barely move; the effect is
  in the tail.

**Findings 14 and 19** (Mistral C/D causal audits "attenuated" because of
a degraded baseline): the degraded baseline was zero-fill. They need the
audit rerun on `C_mask`/`D_mask` with valid controls (`masked`,
`mismatched_natural`). The command is in RESEARCH_LOG 2026-11-26. **Status:
do not cite until rerun.**

---

## R-007 Mask vs zero-fill across three models (synthesis of R-004, R-005, R-006)

Same 100 HotpotQA items, same configs, each model with its own calibration
profile. Accuracy in points. "Zero-fill cost" = C_mask − C (or D_mask − D).
"Masked cost" = A − C_mask (or A − D_mask); a negative value means the
masked config scored higher than full relay.

| Model | Layers dropped | A | C → C_mask | Zero-fill cost (C) | Masked cost (C) | D → D_mask | Zero-fill cost (D) | Masked cost (D) |
|---|---|---|---|---|---|---|---|---|
| Mistral-7B-v0.3 | 9/32 | 53 | 23 → 50 | **+27** (Holm 5.7e-5) | +3 (n.s.) | 27 → 44 | **+17** (Holm 0.018) | +9 (Holm 0.098) |
| Qwen2.5-7B | 8/28 | 56 | 43 → 62 | **+19** (Holm 0.005) | −6 (n.s.) | 50 → 61 | +11 (raw 0.019, Holm 0.058) | −5 (n.s.) |
| Qwen3-8B | 10/36 | 63 | 63 → 61 | −2 (n.s.) | +2 (n.s.) | 60 → 60 | 0 (n.s.) | +3 (n.s.) |

**What holds across all three models (facts from these runs):**
1. With masking, dropping 28–29% of layers costs **at most 3 accuracy
   points against full relay on every model**, and no C_mask-vs-A
   difference is significant. Equivalence at ±10 points holds for C_mask on Mistral
   and Qwen3 (90% CIs [−3, +9] and [−3, +7]). It does not hold at ±5 on any
   model.
2. **Zero-fill sensitivity, not layer-selection cost, is what differs
   between architectures.** It is large on Mistral (+27), substantial on
   Qwen2.5 (+19), and absent on Qwen3 (−2, CI spans 0).
3. Wherever zero-fill hurts, it lengthens answers (Mistral 87–105 vs ~30
   characters; Qwen2.5 C 32 vs 15). Where it does not hurt (Qwen3), answer
   lengths barely move.

**Hypotheses (untested; do not state as findings):**
- Qwen3's insensitivity matches Finding 15 (Qwen3 tolerated a fully zeroed
  cache: 46% vs 54% real). One candidate is QK-norm (Qwen3 has it; Qwen2.5
  and Mistral do not), which could keep real-key logits far above the
  logit 0 of a zero key and so shrink the diluted mass. A direct test is to
  measure the attention mass falling on zero slots per model (N4 in
  `NEW_DIRECTIONS.md`).
- Qwen2.5's C_mask > A (+6, p=0.11) could be a regularisation effect of
  hiding some relay layers, or noise. Not significant; no claim.

**Paper status:** this replaces Finding 3. Proposed wording: "Layer-selected
relay is nearly free on all three models once dropped layers are masked;
the large, architecture-dependent losses we and others attribute to layer
dropping come from zero-filling them, and that sensitivity is
model-specific (Mistral ≫ Qwen2.5 ≫ Qwen3 ≈ 0)." Cite KVComm's unsent-layer
handling. Findings 7, 8, 14 and 19 must be re-checked (see RESEARCH_LOG).

---

## R-006 Mask vs zero-fill (Qwen3-8B, HotpotQA, n=100)

**Run:** `results/mask_vs_zero/qwen3/run_20261125_195553/` (2026-11-25).
`results/mask_vs_zero/qwen3/run_20261125_195242/` is an aborted earlier
start (partial file, `A` only); ignore it, do not cite it.

```
python run.py --mode experiment --model Qwen/Qwen3-8B --dataset hotpotqa --profile_path profiles/run_20260909_141104/qwen3-8b_hotpotqa.json --n_samples 100 --output_dir results/mask_vs_zero/qwen3 --configs A C C_mask D D_mask
```

**Settings:** profile drops **10 of 36 layers: 0–6, 17, 18, 33**.

| Config | Acc | F1 | KV/hop | Ratio | Layers | Latency | Mean answer chars |
|---|---|---|---|---|---|---|---|
| A | 63.0 | 75.3 | 371.32 MB | 1.00× | 36/36 | 13.3 s | 14.2 |
| C (zero-fill) | 63.0 | 76.7 | 266.61 MB | 1.00× | 26/36 | 12.5 s | 16.0 |
| C_mask | 61.0 | 74.3 | 266.72 MB | 1.00× | 26/36 | 12.4 s | 20.1 |
| D (zero-fill) | 60.0 | 74.7 | 94.58 MB | 2.81× | 26/36 | 11.6 s | 15.8 |
| D_mask | 60.0 | 73.3 | 94.59 MB | 2.81× | 26/36 | 11.8 s | 19.6 |

**Paired statistics** (Holm over the first 4; F1 Δ and accuracy Δ are
first − second):

| Comparison | Discordant (first-only / second-only) | Exact p | Holm p | F1 Δ, 95% CI | Accuracy Δ, 90% CI |
|---|---|---|---|---|---|
| C vs C_mask | 4 / 2 | 0.69 | 1.0 | +2.4 [−1.4, +6.7] | +2 [−2, +6] |
| D vs D_mask | 6 / 6 | 1.0 | 1.0 | +1.5 [−4.1, +7.3] | 0 [−6, +6] |
| A vs C_mask | 6 / 4 | 0.75 | 1.0 | +1.1 [−4.2, +6.4] | +2 [−3, +7] |
| A vs D_mask | 8 / 5 | 0.58 | 1.0 | +2.1 [−3.7, +8.3] | +3 [−3, +9] |
| A vs C (secondary) | 6 / 6 | 1.0 | — | −1.3 [−7.3, +4.7] | 0 [−6, +6] |

**Integrity checks:**
- Mask present on every hop of all 100 items for C_mask/D_mask (0
  missing), always the same 10 layers, span [0, injected_len).
- No mask on A/C/D.
- Garbage scan on `raw_answer` (≥5-fold word repeats, CJK): 0 in every
  config. `is_malformed` = 0.

**Interpretation:** on Qwen3, neither zero-fill nor masking changes
accuracy detectably, and layer selection is cheap either way. Masking is
**not** better here. The ±5 equivalence margin is not met for any pair
(all 90% CIs reach beyond ±5), so this is "no detected difference", not
"equivalent at ±5".

**Does not show:** why Qwen3 is insensitive to zero keys (see R-007
hypotheses).

---

## R-005 Mask vs zero-fill (Qwen2.5-7B-Instruct, HotpotQA, n=100)

**Run:** `results/mask_vs_zero/qwen25/run_20261125_183505/` (2026-11-25)

```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path profiles/run_20260904_115736/qwen_hotpotqa.json --n_samples 100 --output_dir results/mask_vs_zero/qwen25 --configs A C C_mask D D_mask
```

**Settings:** profile drops **8 of 28 layers: 0–3, 13, 16, 26, 27**.

| Config | Acc | F1 | KV/hop | Ratio | Layers | Latency | Mean answer chars |
|---|---|---|---|---|---|---|---|
| A | 56.0 | 69.1 | 144.35 MB | 1.00× | 28/28 | 8.8 s | 13.5 |
| C (zero-fill) | 43.0 | 57.8 | 104.16 MB | 1.00× | 20/28 | 10.3 s | 32.2 |
| **C_mask** | **62.0** | **74.7** | 102.78 MB | 1.00× | 20/28 | 8.2 s | 15.1 |
| D (zero-fill) | 50.0 | 61.9 | 37.82 MB | 2.76× | 20/28 | 10.7 s | 13.8 |
| **D_mask** | **61.0** | **74.2** | 37.30 MB | 2.76× | 20/28 | 8.4 s | 12.3 |

**Paired statistics** (Holm over the first 4; Δ = first − second):

| Comparison | Discordant (first-only / second-only) | Exact p | Holm p | F1 Δ, 95% CI | Accuracy Δ, 90% CI |
|---|---|---|---|---|---|
| C vs C_mask | 7 / 26 | 0.0013 | **0.005** | −16.8 [−25.5, −8.4] | −19 [−28, −10] |
| D vs D_mask | 4 / 15 | 0.019 | 0.058 | −12.2 [−19.4, −5.5] | −11 [−18, −4] |
| A vs C_mask | 2 / 8 | 0.11 | 0.22 | −5.6 [−11.0, −0.5] | −6 [−11, −1] |
| A vs D_mask | 4 / 9 | 0.27 | 0.27 | −5.1 [−11.0, +0.8] | −5 [−11, +1] |
| A vs C (secondary) | 20 / 7 | 0.019 | — | +11.3 [+3.4, +19.3] | +13 [+5, +21] |

**Exploratory, cross-file** (vs `B_int4_kivi`, `results/run_20260910_160111`,
same 100 items with questions matched one to one, older code version):

| Comparison | kivi-only / other-only | Exact p | F1 Δ (other − kivi), 95% CI |
|---|---|---|---|
| D_mask (37.30 MB) vs B_int4_kivi (36.43 MB) | 6 / 15 | 0.078 | +10.0 [+2.3, +17.9] |
| A vs B_int4_kivi | 8 / 12 | 0.50 | +5.0 [−2.9, +12.8] |

**Integrity checks:**
- Mask present on every hop of all 100 items for C_mask/D_mask, always
  the same 8 layers, span [0, injected_len) (first item: [0, 1534)).
- **Reproducibility:** A, C and D reproduce the refreshed CLAUDE.md
  numbers exactly (56.0/69.1, 43.0/57.8, 50.0/61.9). The masking code does
  not perturb the unmasked paths.
- Garbage scan on `raw_answer`: 2 flagged in C (zero-fill), 0 elsewhere.
  `is_malformed` = 0.

**Interpretation:**
1. On Qwen2.5 too, **most of C's layer-selection loss was the zero-fill**:
   C_mask recovers +19 points (Holm 0.005).
2. D_mask's +11 over D is significant before correction (p=0.019) and
   borderline after Holm (0.058). Report it as such.
3. C_mask and D_mask score **above** A (62 and 61 vs 56). This is not
   significant (p=0.11 and 0.27), so it is **not** evidence that masking
   beats full relay.
4. Exploratory: at almost the same size, D_mask's F1 lead over
   `B_int4_kivi` has a CI that excludes 0, while exact-match accuracy does
   not separate (p=0.078). This is a cross-run comparison, so it needs a
   same-run confirmation before any claim.

**Does not show:** latency effects. Masked runs are faster only because
zero-filled runs write longer text.

---

## R-004 Mask vs zero-fill for layer-selected relay (Mistral-7B-v0.3, HotpotQA, n=100)

**Run:** `results/mask_vs_zero/mistral/run_20261125_155040/` (2026-11-25)

```
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset hotpotqa --profile_path profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json --n_samples 100 --output_dir results/mask_vs_zero/mistral --configs A C C_mask D D_mask
```

**Settings:**
- greedy decoding (default);
- the Mistral HotpotQA calibration profile drops **9 of 32 layers:
  0, 11–16, 30, 31**;
- `C`/`D` refill dropped layers with zero K/V, while `C_mask`/`D_mask`
  mask the relayed span in those layers (`lakv/span_mask.py`);
- bytes are identical within each pair.

| Config | Acc | F1 | KV/hop | Ratio | Layers | Latency | Mean answer chars |
|---|---|---|---|---|---|---|---|
| A (full relay) | 53.0 | 65.1 | 354.93 MB | 1.00× | 32/32 | 7.8 s | 32 |
| C (drop 9, zero-fill) | 23.0 | 35.0 | 252.69 MB | 1.00× | 23/32 | 6.9 s | 87 |
| **C_mask** (drop 9, mask) | **50.0** | **63.1** | 252.81 MB | 1.00× | 23/32 | 6.0 s | 29 |
| D (drop 9 + int8/int4 mix, zero-fill) | 27.0 | 39.9 | 90.63 MB | 2.79× | 23/32 | 7.1 s | 105 |
| **D_mask** (drop 9 + int8/int4 mix, mask) | **44.0** | **56.4** | 90.63 MB | 2.79× | 23/32 | 5.9 s | 28 |

**Paired statistics** (Holm over these 4 tests):

| Comparison | Discordant pairs (first-only / second-only) | Exact p | Holm p | F1 Δ, 95% CI | Accuracy Δ, 90% CI |
|---|---|---|---|---|---|
| C vs C_mask | 6 / 33 | 1.4e-5 | **5.7e-5** | −28.1 [−38.3, −18.2] | — |
| D vs D_mask | 9 / 26 | 0.0060 | **0.018** | −16.5 [−26.3, −6.8] | — |
| A vs C_mask | 8 / 5 | 0.58 | 0.58 | +2.0 [−5.4, +9.4] | +3 [−3, +9] |
| A vs D_mask | 13 / 4 | 0.049 | 0.098 | +8.7 [+1.2, +16.6] | +9 [+3, +16] |

**Integrity checks:**
- `hop_logs` show the mask applied at **both** hops to exactly the 9
  dropped layers, over the whole relayed span (hop 1: [0, 1619); hop 2:
  [0, 3082) for the first item).
- `A`/`C`/`D` logs show no mask.
- Garbage-pattern scan (repetition loops, CJK, character runs) finds no
  difference between configs: 1 hop flagged in every config, 0 answers.
- `is_malformed` = 0 everywhere.
- Spot checks: the zero-filled versions give long, wrong answers (e.g.
  idx 7, C: "…can seat up to 1,400 people and is the Robins Center."),
  while C_mask gives short ones (idx 3/12 correct).

**Interpretation:**

1. On Mistral, **most of layer selection's cost was caused by zero-filling
   the dropped layers, not by losing their content.** With masking,
   dropping 9 of 32 layers costs 3 points (not significant).
   - It sits inside a ±10-point equivalence margin (90% CI [−3, +9]).
   - It does **not** sit inside a ±5 margin.
2. With compression added (`D_mask`), a real cost remains: 9 points
   (p=0.049 unadjusted, 0.098 after Holm; F1 CI excludes 0). That is
   consistent with the int4 tiers adding real damage on top of selection.
3. Zero-filled relays produce 3–4× longer answers, the verbose and
   fabricated failure character already described for Mistral (CLAUDE.md
   Finding 8). Masking removes it.

**What this does not show:**
- Replication on Qwen2.5 or Qwen3. *(Since done: R-005 replicates on
  Qwen2.5, +19 for C; R-006 shows no effect on Qwen3. See R-007.)*
- That masking is a *new method*. KVComm's official code
  (Zephyroam/KVComm, `models.py`) already leaves unsent layers effectively
  unattended: it keeps only the sender's first ("attention sink") token in
  those layers. **Masking matches established practice; the novel part is
  quantifying how badly zero-fill reconstruction fails**, and correcting
  our own earlier conclusions.
- Anything about latency. The faster masked runs reflect shorter
  generations (shorter hop texts and answers), not cheaper relay. This
  pipeline is single-process and nothing is transferred.

**Consequences for earlier claims** (to revise before any citation):
- **Finding 3** (Mistral layer-selection collapse, −30.5 F1, "architecture
  dependent") was **largely a zero-fill artifact**. With masking, Mistral
  loses 2.0 F1 (CI [−5.4, +9.4]).
- **Finding 7** (calibration confidence vs safety) and **Finding 8**
  (failure character), plus the Mistral `C`/`D` causal-audit attenuation
  (Findings 14 and 19): all used zero-filled `C`/`D`. Re-examine them.

**Paper status:** usable as a correction and motivating result once
Qwen2.5 and Qwen3 replicate. Cite KVComm's handling of unsent layers.

---

## R-003 Oracle headroom for a per-item relay gate (CPU, saved runs)

| Run | Model (from `n_layers_total`) | Setting | Real | Dropped | Oracle(real or dropped) | Relay helps / hurts (items) |
|---|---|---|---|---|---|---|
| `run_20261009_113254` | Qwen2.5 (28) | passages | 56 | 59 | 69 | 10 / 13 |
| `run_20261011_122408` | Qwen2.5 (28) | passages hidden | 52 | 20 | 57 | 37 / 5 |
| `run_20261011_141020` | Mistral (32) | passages | 53 | 49 | 59 | 10 / 6 |
| `run_20261011_221317` | Qwen3 (36) | passages | 63 | 62 | 74 | 12 / 11 |

**Interpretation:**
- The upper bound for a gate is +5 to +11 points over the best fixed
  policy.
- **Caveats:**
  - Part of the headroom is decoding noise between near-equivalent
    conditions.
  - The dropped arms carry the prompt-claim confound.
  - These are legacy runs: no model field was recorded; the model was
    inferred from hop statistics.

**Paper status:** motivation only; not a result.

---

## R-002 Timeout-rate pairs, recomputed (RLM+KV, n=50, `results/rlm_kv_check/run_20260918_113108`)

| Pair | Both time out | Only first | Only second | Neither | Exact p | Holm (6) |
|---|---|---|---|---|---|---|
| real vs mismatched | 7 | 4 | 14 | 25 | 0.031 | 0.062 |
| real vs zeroed | 10 | 1 | 26 | 13 | 4.2e-7 | 2.1e-6 |
| real vs random | 11 | 0 | 27 | 12 | 1.5e-8 | 8.9e-8 |
| mismatched vs zeroed | 21 | 0 | 15 | 14 | 6.1e-5 | 1.8e-4 |
| mismatched vs random | 21 | 0 | 17 | 12 | 1.5e-5 | 6.1e-5 |
| zeroed vs random | 36 | 0 | 2 | 12 | 0.50 | 0.50 |

**Rates:** real 22%, mismatched 42%, zeroed 72%, random 76%, text 14%.

**Corrects the paper:**
- "every pair significant" is false;
- zeroed vs random is not significant;
- real vs mismatched does not survive Holm.

**Caveat:** this mismatched arm used the splice-at-real-`prompt_len` donor,
which is being rerun.

---

## R-001 int4 per-head quantisation collapses on GSM8K too (saved runs)

`B_int4` (uniform int4, per-head min-max, `outlier_clipping=True` at the
99.5th percentile):
- 0.0% on GSM8K: `run_20260331_001019` (n=100) and `run_20260331_065729`
  (n=200);
- 0.0% on HotpotQA (n=100, CLAUDE.md).

Same root cause: post-RoPE keys quantised over the whole head range.

The **early GSM8K numbers for A/C/D in those runs (24–49%) predate later
bug fixes; do not reuse them.**

**Paper status:** supports the KIVI-style fix narrative. Clipping does not
prevent the collapse.

---

## Earlier results

Phase 0 (wrong-cache harm by resize group, zero-key attention probe) is in
`phase0/PHASE0_FINDINGS.md`. Historical findings 1–20 are in the repo's
CLAUDE.md, and several are now qualified: see `DELIVERABLE_1` §A2 and R-004
above.
