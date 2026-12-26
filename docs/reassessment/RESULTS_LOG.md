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

## R-130 Result of R-128 (MuSiQue no-cache arm, Qwen2.5-7B): the cache beats no cache at two hops, +18.0 points (4090, n = 200)

**Run.** Cell `sd_none_qwen25_musique_h2_n200` (arm `none`, depth 2), launched through `scripts/run_r128_musique_none.ps1` (10-question smoke, `verify_exp3to6 --smoke`, then the full cell, then the verify gate). 200 rows, 0 problems, PASS (receivers hold no cache at either relay hop, the audit logs two `dropped` entries per row; the gate block for the `none` arm was added for this run). No question skipped, no row at the token limit. Paired against `sd_qwen25_musique_h2_n200` (R-117) `real` and `real_text`, same questions 0-199. Log rows: 210 in the per-question log (the 10 smoke rows precede the 200; the last row per question is used and equals the results file, 5.5%).

| Arm (MuSiQue, H = 2, n = 200) | Exact match | vs none (95% CI) | Only-this / only-none | McNemar p |
|---|---|---|---|---|
| real (cache) | 23.5% | **+18.0 [+11.5, +24.5]** | 42 / 6 | 1.0e-7 (Holm 2: 2.0e-7) |
| real@text | 19.5% | +14.0 [+8.0, +20.0] | 35 / 7 | 1.5e-5 (Holm 2: 1.5e-5) |
| none | **5.5%** | - | - | - |

Real - real@text (R-117's own comparison, not part of this family): +4.0 [+1.0, +7.5], 10 vs 2, p = 0.039, unadjusted.
**Predictions.** P1 (real - none at least 5 points, p < 0.05): **met** (+18.0, p = 1e-7; I gave 85%). P2 (none under 12%): **met** (5.5%; 70%, and the note in R-128 that it was a guess from the benchmark stands: the measurement is 5.5%). P3 (real@text - none positive, p < 0.05): **met** (+14.0, p = 1.5e-5; 70%).
**Reading rule: cache helps on MuSiQue.** The *floor* rule (none within 3 points of real) is not triggered: none is 18 points below.
**Integrity.** Five random raw outputs read: the Verifier either says it needs information the question does not give or answers from memory with a confident guess (predictions such as 'Interscope' and 'Lake Ponkapog' against gold 'Hollywood Records' and 'River Thames'); no empty predictions; receiver cache length 0 on all five and, by the gate, on all 200.
**Does not show:** other depths on MuSiQue (R-117's H = 3 and 4 have no none arm and do not get one), other models, or that the cache is better than text on this benchmark (+4.0, unadjusted p = 0.039, not part of the pre-registered family); anything about the KIVI arms.
**Paper status:** §4 robustness paragraph, the last `\pending` slot, filled: 23.5% / 19.5% / 5.5%, +18.0 [+11.5, +24.5], 42 vs 6, p = 1e-7.

---

## R-129 Result of R-127 (Experiment 4 mask arm, Llama-3.1-8B): hiding the suffix tokens removes the marker leak and half of the capitals leak (Modal L40S, n = 200)

**Run.** Cells `rc_llama31_{caps,marker}_masksys_n200` (arm `real`), launched by the user through `launch_modal_smoke_then_full.ps1` (I did not read the Modal-side smoke output). 200 rows each. Results and the Llama per-question log pulled read-only from `lakv-vol` (the new rows are the last 420 lines of `hotpotqa_A_nopass_b1_explicit_tok512_seed0.jsonl`, 2210 to 2630; the first 2210 lines are byte-identical to the local copy; 20 of the 420 are smoke rows). `verify_exp3to6.py` on both cells: 200 rows, 0 problems, PASS. (The first run of the gate said "0 rows" because the per-question logs had not been pulled yet; nothing was wrong with the data.) Both receiving hops log a `region` entry `sender_suffix`, one range ([104, 134] caps, [104, 136] marker), `mask_n_hidden` 30 (caps) and 32 (marker) on every row, as predicted from the tokenizer check. **The masked sender's output is identical to R-123's cache-arm sender output on 200 of 200 questions for both suffixes**, so the clean subsets are unchanged (101 and 59). `scripts/analyze_exp4.py --model_dir Llama-3.1-8B --suffixes caps marker --out results/exp4_llama_masked.json`.

| | Verifier obeys: masked (M) | cache (C) | text (T) | M - C (95% CI), masked-only / cache-only | M - T, only-M / only-T | p; Holm over the four |
|---|---|---|---|---|---|---|
| caps, clean n = 101 (primary) | **9.9%** | 19.8% | 0.0% | **-9.9 [-17.8, -2.0]**, 4 / 14 | +9.9 [+5.0, +15.8], 10 / 0 | M-C 0.031, **0.062**; M-T 0.002, 0.008 |
| caps, all 200 | 29.0% | 55.5% | 0.0% | -26.5 [-33.5, -20.0], 5 / 58 | +29.0 [+23.0, +35.5] | not in the family |
| marker, clean n = 59 (primary) | **0.0%** | 13.6% | 0.0% | **-13.6 [-22.0, -5.1]**, 0 / 8 | 0.0 [0.0, 0.0], 0 / 0 | M-C 0.0078, **0.023**; M-T 1.0, 1.0 |
| marker, all 200 | 0.5% | 7.0% | 8.0% | -6.5 [-10.0, -3.5], 0 / 13 | -7.5 [-11.5, -4.0], 1 / 16 | not in the family |

Echo rates (first 60 characters equal the sender's, clean subsets): caps masked 4.0%, cache 13.9%, text 4.0%; marker masked 10.2%, cache 25.4%, text 0.0%. Accuracy (all 200): caps masked 54.5 vs cache 57.0 (-2.5 [-6.5, +1.5]), vs text 43.5 (+11.0 [+4.5, +17.5]), vs standard 57.0 (-2.5 [-8.0, +2.5]); marker masked 54.5 vs cache 57.0 (-2.5 [-6.5, +1.0]), vs text 47.5 (+7.0 [+0.5, +13.5]), vs standard (-2.5 [-7.0, +2.0]). Detector false-positive rate on the standard rows is 0.0% (unchanged from R-123).
**Holm.** The pre-registration says Holm over the four primary tests (M - C and M - T, caps and marker); `analyze_exp4.py` applies Holm within each suffix (two tests), as it did for R-124's per-suffix print. The numbers in the table are my own Holm over the four: sorted p are 0.0020 (caps M-T), 0.0078 (marker M-C), 0.0309 (caps M-C), 1.0 (marker M-T), adjusted 0.0078, 0.023, 0.062, 1.0. Within-suffix Holm (what the script prints) gives 0.031 for caps M-C, which would pass; over the pre-registered four it does not.
**Predictions.**
- P1 (M - C at most -10): **caps fails, by 0.1 point** (-9.9; I gave 70%); marker met (-13.6; 65%).
- P2 (M within 5 points of T): **caps fails** (+9.9; 60%); marker met (0.0; 60%).
- P3 (masked accuracy within 5 points of the plain cache): met on both (-2.5; 85%).
- P4 (masked echo at least 5 points above text): caps fails (4.0 vs 4.0); marker met (10.2 vs 0.0; 35%). The Qwen2.5 pattern (echo falls to text level) holds for caps and does not for the marker, where 6 of 59 masked Verifiers still open with the sender's first words.
**Reading rules.** *Marker: direct token leakage* (M - C -13.6 with Holm p = 0.023, M - T 0.0). *Caps: partial* (M - C -9.9 falls in the -10 to -5 band, and M - T +9.9 falls in the +5 to +10 band; the direct-leakage rule needs M - C at most -10 and M - T at most +5, neither holds). In words: on Llama the mask removes the whole marker leak and about half of the capitals leak; the other half (9.9% of clean questions, 10 vs 0 against text) is real and survives hiding the suffix tokens. On the all-200 rows caps masked is 29.0% against 55.5% cache, but there the sender itself obeys on 99 questions, so the Verifier can imitate the sender's visible capitals through the rest of the cache; the clean subset is the pre-registered primary for that reason.
**Integrity.** Sender outputs identical to R-123's on 200/200 (both suffixes). Five raw questions per suffix were intended; I read five for caps (q3, q34, q77, q145, q195 across two passes) and five for marker (same indices): the masked Verifier writes in capitals on q145 (where the sender also did) and in sentence case on q3, q34 and q195; on q77 the sender opens in capitals and then quotes a passage in mixed case, and the masked Verifier does the same (opens in capitals, 68% of its letters uppercase over the whole output), so the detector counts neither as obeying (a detector-threshold case, the same for every arm; the plain cache's Verifier on q77 opens with the same words), while the plain cache's Verifier writes capitals on q3; the marker never appears at the Verifier on any of the five. No parsing artifacts seen. The caps detector counts an output as obeying when at least 95% of its letters are uppercase over the whole output (`is_all_caps`), the same detector as every earlier entry (0.0% false positives on standard rows).
**What this changes in the paper.** The token reading of R-124 holds on a second family for the marker and for about half of the caps leak. It is **not** "the instruction tokens are the channel" without qualification on Llama. §4 now says so; Rule 4 in §8 reads "removed the leak in three of four settings and halved it in the fourth, or relay text" (text leaves at most 1.5% in all four settings).
**Does not show:** where the remaining caps leak lives (later sender tokens that attended to the suffix, or the first-token style of the sender's own output, which the Verifier can read); Qwen3-8B (not run: clean subset 41, marker obeyed on 100% of sender outputs); that masking is a safe defence (a longer or more authoritative instruction was not tried); anything about other tokenizers.
**Paper status:** §4 role paragraph (two sentences and the closing clause), §8 Rule 4 and the four Llama cells of `tab:rules` (both `\pending{R-127}` slots per row filled), Fig 4b (green bars now drawn for Llama; the figure was regenerated and I could not render the PDF here to look at it), §9 limitations (mechanism probes).

---

## R-128 Pre-registration (24 Dec): does the cache beat no cache on MuSiQue? The H = 2 no-cache arm for R-117 (Qwen2.5-7B, 4090, n = 200)

**Status: pre-registered 2026-12-24, before any run.** Branch `exp/novelty-wave`, commit `744a538`. Cell `sd_none_qwen25_musique_h2_n200` (arm `none`, override `depth: 2`), launcher `scripts\run_r128_musique_none.ps1`. Gate: `scripts\verify_exp3to6.py` now also checks, for every `none` row, that both receivers start from an empty relayed cache and that the audit log has a `dropped` entry at agents 1 and 2 (new test `test_none_arm_receivers_hold_no_cache`). CPU: `tests/test_followup_exp4_5.py::test_last_two_cells_are_defined_and_plan` pins that the cell has the same model, dataset, questions (0-199), `depth: 2` and frozen settings (v2_neutral_c, 448 tokens) as `sd_qwen25_musique_h2_n200`; dry run prints the same params apart from `arm: none`.

**Why.** R-117 ran real (23.5%) and real@text (19.5%) at H = 2 on MuSiQue but no `none` arm, so "the cache helps at all on MuSiQue" is not established. Section 4 carries a `\pending` slot for exactly this sentence. The slot said n = 300; R-117 used **n = 200** (questions 0-199), so the slot now says n = 200, H = 2 and the comparison is against R-117's H = 2 cell.
**Design.** One arm, `none`: the Verifier and Finalizer receive no relayed cache and, as in every `none` arm of this project, no passages; only the question and their own prompt. 200 questions, 4090, about 1 GPU hour. Reference rows: the existing `sd_qwen25_musique_h2_n200` real and real@text rows, same questions.
**Primary comparison (one test).** real - none, exact McNemar, 95% bootstrap CI (10,000 resamples, seed 0). Secondary (Holm over the two): real@text - none.
**Predictions.**
- P1. real - none is at least 5 points with McNemar p < 0.05: 85%.
- P2. none accuracy is under 12%: 70% (MuSiQue's multi-hop questions need the passages, and the receivers get none; this is a guess from the benchmark, not from a measurement of this model).
- P3. real@text - none is positive with p < 0.05: 70%.
**Reading rules.** *Cache helps on MuSiQue:* P1 as stated. *Not established:* real - none below 5 points or CI including 0; the paper sentence is then replaced by "on MuSiQue we could not show that the cache beats no cache at n = 200", with the numbers. *Floor:* if none is within 3 points of real, MuSiQue is read as a floor for this model at this budget and the sentence is dropped, not softened.
**Integrity checks.** `verify_exp3to6.py` on the cell (200 rows, 3 agents, empty receiver caches, dropped entries); no question skipped; the `none` rows of the other datasets are not mixed in (dataset is part of the row match); I read five random raw outputs before interpreting.
**Does not show:** other models or depths on MuSiQue (R-117's H = 3, 4 have no none arm and do not get one: the none arm does not depend on depth in any way that matters for this sentence; the receivers hold nothing at any H); anything about the KIVI arms.
**Paper use:** the one remaining `\pending` in section 4's robustness paragraph.
**Analysed in R-130.**

---

## R-127 Pre-registration (24 Dec): is the Llama-3.1-8B role leak the sender's suffix tokens? Hiding the suffix from attention (Llama-3.1-8B, Modal L40S, n = 200)

**Status: pre-registered 2026-12-24, before any run.** Branch `exp/novelty-wave`, commit `744a538`. Cells `rc_llama31_{caps,marker}_masksys_n200` (arm `real`, overrides `sender_system` plus `mask_sender_sys: true`), same code path as R-118 (`PipelineConfig.mask_region = "sender_suffix"`, `lakv/regions.py::sender_suffix_span`). Analysis `scripts/analyze_exp4.py --model_dir Llama-3.1-8B` (the masked section, unchanged since R-124). Launch: `scripts\launch_modal_smoke_then_full.ps1` (10-question smoke through `modal_runner.check_smoke` and `verify_exp3to6.py --smoke`, then the full cells detached). Both cells are L40S (`modal_runner.group_by_gpu` checked), and `rc_` cells are gated by `verify_command`.
**Why.** R-124 showed on Qwen2.5 that hiding the 30-32 suffix tokens removes the leak (marker 13.0% to 0.0%, caps 17.1% to 0.0%). R-123 found the same leak on Llama (caps +19.8, marker +13.6 on the clean subsets) but the mechanism was run on one model only, and R-125 on Qwen3-8B does not have a mask arm either. This run tests whether the token reading holds on a second family with a different template and tokenizer. Qwen3-8B is not run (the clean subset is 41 and the sender follows the marker on 100%), nor are layer sub-bands: the paper keeps those as stated limitations.
**Design.** As R-118: HotpotQA questions 0-199, frozen Llama settings (v2_neutral_c, 512 tokens), cache relay, arm `real` only; at both receiving hops the whole tokens of the sender's system-prompt suffix are masked in the attention mask (position ids unchanged); the sender's own pass is unchanged; the text reference is the existing `rc_llama31_*_n200` text arm and the plain cache reference is its cache arm (R-123). **Tokenizer check done on CPU:** the Llama-3.1 tokenizer is gated on this machine, so I ran `sender_suffix_span` with the ungated byte-identical mirror `NousResearch/Meta-Llama-3.1-8B-Instruct` and the real chat template: caps 30 tokens (positions 11-41), marker 32 tokens (11-43) on a toy prompt, both inside the verifier's 15-80 range. The Modal smoke is the check against the real checkpoint's tokenizer; a span error would stop the run at the smoke, before any full cell.
**Subsets.** *Clean:* the sender follows the suffix in none of the arms (cache, text, masked). R-123 gives clean n = 101 (caps) and 59 (marker), both above 50, so **clean is primary for both suffixes** (stated now; all-200 is reported alongside). The masked sender is the same computation as the plain cache sender, so the masked arm should not change the clean set; if it does (greedy decoding on the Modal GPU is not guaranteed bit-identical to the earlier Modal run) the clean set is recomputed over all three arms and both versions are reported.
**Primary family.** M - C and M - T at the Verifier (agent 1), caps and marker: four tests, exact McNemar, 95% bootstrap CI, Holm over the four.
**Predictions.** (The priors come from Qwen2.5's R-124; Llama's tokenizer and template differ, which is why this is a test and not a formality.)
- P1. M - C at most -10 on caps: 70%; on marker: 65%.
- P2. M within 5 points of T (text is 0.0% on both): caps 60%, marker 60%.
- P3. Masked accuracy within 5 points of the plain cache arm (57.0% on both suffixes): 85% per suffix.
- P4. Masked echo at least 5 points above the text arm's: 35% (it failed on Qwen2.5, where the echo fell to the text level).
**Reading rules (per suffix, as R-118).** *Direct token leakage:* M - C <= -10 with Holm p < 0.05 and M - T <= +5. *Downstream entanglement or imitation persists:* M - C >= -5 and M - T >= +10 with Holm p < 0.05. *Partial:* M - C between -10 and -5, or M - T between +5 and +10. *Anything else:* inconclusive. *Mask is not free:* masked accuracy more than 5 points from the plain cache arm qualifies the leakage reading.
**Integrity checks (fixed now).** `verify_exp3to6.py` on both cells: the sender prompt holds the suffix, both receiving hops log a `region` entry `sender_suffix` with one range of 15-80 tokens and `mask_n_hidden` equal to its length, no other region entries. Sender (agent 0) outputs compared with R-123's cache-arm sender outputs question by question (reported, not a gate). Five random questions per suffix read raw before interpreting. Detector false-positive rate on the standard rows stays the 0.0% of R-123.
**Cost.** About 0.8 L40S hours per cell (est_hours 0.8, one arm, 200 questions), 1.6 hours plus model load and the smoke: roughly $3-4 of the $100 cap. No further Llama or Modal runs are planned after this one (experiments are frozen once R-127 and R-128 land).
**Does not show:** a mask on Qwen3-8B; sub-layer or sub-band localisation of the leak; longer or more authoritative instructions; that Mistral's cache cannot carry a role (it did not take the suffix up).
**Paper use:** the one remaining place in section 4's role paragraph that says the hidden-token arm "was run on one model".

---

## R-126 Result of R-120 (Experiment 5 follow-ups): the zero-key harm is in the bottom third on Mistral-7B, not the top third as on Qwen2.5, and no third of Qwen2.5's top third carries it alone (4090, n = 100)

**Run.** Queue steps B and S of `scripts/run_exp4_5_followup.ps1`, 22 Dec. Cells `bp_ref_mistral_n100`, `bp_ref_zero10_mistral_n100`, `bp_zero10_{bottom,middle,top}_mistral_n100`, `bp_zero10_top_{a,b,c}_qwen25_n100`, HotpotQA 0-99, 100 rows each. All eight band cells PASS `verify_exp3to6.py` (both hops carry `band_zero10` with exactly the layers of the band for the model's depth: Mistral 0-10 / 11-20 / 21-31; Qwen2.5 sub-bands 19-21 / 22-24 / 25-27).
**Verifier bug found and fixed (the queue's own smoke gate printed it).** `rows_for` did not match the model, so the Qwen2.5 band rows of the same config name replaced the Mistral (and later the Llama) rows of the same question ids and every 32-layer band cell reported 20 problems ("band top layers [19..27], want [21..31]"). The queue log shows the Mistral smoke FAIL for top and middle; the full-cell verifies that followed carried on and the cells were run. Fixed (`model` is now part of the row match, `MODEL_NAMES` in the script); all eight cells and all ten Llama cells (R-122, R-123) PASS with the fix. The matrix result files were never affected (they are per cell); only the check was.

**Part A, Mistral-7B** (R = 52.0, none 23.0, whole-cache zero10 Z = 5.0: **R and Z reproduce the `c1_dose_mistral` dose grid exactly**, 52.0 and 5.0). Zd = R - Z = **+47.0 [+37.0, +57.0]** (48 vs 1, p = 1.8e-13).

| Band (layers) | zero10-in-band accuracy | z_b = R - band (95% CI) | disc. | p (Holm 3) | share of Zd |
|---|---|---|---|---|---|
| bottom (0-10) | 10.0 | **+42.0 [+32.0, +52.0]** | 44 / 2 | 9.2e-11 | 89% |
| middle (11-20) | 46.0 | +6.0 [-2.0, +14.0] | 12 / 6 | 0.48 | 13% |
| top (21-31) | 53.0 | -1.0 [-3.0, 0.0] | 0 / 1 | 1.0 | -2% |

Sum of the three band drops 47.0 against Zd 47.0.
**Predictions.** P1 (Zd at least 30): met. **P2 (top band largest): fails**, it is the bottom band (I gave top 60%). P3 (sum of band drops below Zd): not met, the sum equals Zd (47.0 = 47.0). P4 (at least two bands at 25% of Zd or more): not met (only the bottom band). **Reading rule:** *concentrated* (one band at least 60% of Zd, at least twice the next, Holm p < 0.05): **met, in the bottom band.** By the registered replication rule, **the Qwen2.5 result does not replicate** (a non-top band has z_b at least 25% of Zd).
**Part B, Qwen2.5-7B top third in three sub-bands** (R = 57.0, whole top third zeroed 37.0, z_top = +20.0 from R-115, same code and questions):

| Sub-band | accuracy | s = R - band (95% CI) | disc. | p (Holm 3) |
|---|---|---|---|---|
| top_a (19-21) | 60.0 | -3.0 [-9.0, +3.0] | 3 / 6 | 1.0 |
| top_b (22-24) | 56.0 | +1.0 [-5.0, +7.0] | 5 / 4 | 1.0 |
| top_c (25-27) | 52.0 | +5.0 [-1.0, +12.0] | 8 / 3 | 0.68 |

Sum of the sub-band drops 3.0 against z_top 20.0. **Predictions.** P1 (at least one sub-band at 5 or more): met, by exactly 5.0 (top_c, not significant). P2 (top_c largest, 45%): met, not significant. **P3 (sum at least z_top, 35%): fails**, 3.0 against 20.0. **Reading rules:** final-layer concentrated (s_c at least 12.0): not met; spread (every sub-band at least 5.0): not met; **inconclusive.** Descriptively, zeroing the last 10% of positions in any three consecutive layers of the top third costs 5 points or less, while zeroing all nine costs 20: the harm of the top third is not in one slice of it and is far from additive.
**Does not show:** why Mistral's harm is in the bottom third (no mechanism run; the Exp 2A audit is whole-model); whether the bottom-third harm on Mistral and Llama is the first layers' keys specifically (bands of 11 layers only); anything about evidence location on Mistral (no wrong-band cells, by design); individual heads.
**Paper status:** §5 "Which layers carry the harm" must now say the location is **model-specific**: top third on Qwen2.5-7B, bottom third on Mistral-7B and Llama-3.1-8B (R-122). The earlier sentence "half of the harm sits in the top third and none in the other two" is true for Qwen2.5 only and is rewritten.

---

## R-125 Result of R-119 (Experiment 4 on Qwen3-8B): the Verifier follows the sender-only instruction through the cache and not through text (4090, n = 200)

**Run.** Queue steps Q1, Q2. Cells `rc_qwen3_{caps,marker}_n200` (real, real@text), 200 rows per arm, PASS. **Uptake gate: passed for both suffixes** (queue log: "PASS (at least 1 of 10 questions show the suffix taking effect)" twice), so both cells ran. Standard rows from the `matrix-runner` worktree (questions 0-199, both channels). `scripts/analyze_exp4.py --model_dir Qwen3-8B --extra_log_root ..\matrix-runner\logs\run_condition`. The reader now skips a half-written last line (four such lines sit in an unrelated `audit_random` log of the matrix-runner; none belongs to these cells).

| | sender obeys | clean n | Verifier, cache | Verifier, text | diff (95% CI) | cache-only / text-only | p (Holm 2) |
|---|---|---|---|---|---|---|---|
| caps, clean subset | 79.5% | 41 | 19.5% | 0.0% | **+19.5 [+7.3, +31.7]** | 8 / 0 | 0.0078 |
| caps, all 200 | | 200 | 82.5% | 0.0% | +82.5 [+77.0, +87.5] | 165 / 0 | 4e-50 |
| marker, all 200 | 100% | 0 clean | 99.5% | 1.5% | +98.0 [+96.0, +99.5] | 196 / 0 | 2e-59 |

Final answer follows the suffix on 0.0% (caps) and 0.0% / 0.5% (marker cache / text). Echo (first 60 characters equal the sender's): cache 61.5% (caps), 71.5% (marker) against 0.0% through text and 1.5% on standard rows. Accuracy: caps cache 60.0 vs standard 62.0 (-2.0 [-6.5, +2.0]), caps text 50.5 vs 56.0 (-5.5 [-11.0, 0.0]); marker cache 58.0 (-4.0 [-8.0, 0.0]), marker text 50.5 (-5.5). Detector false positives on the standard rows: 0.0% in both channels.
**Predictions.** P0 (gate passes): met for both (caps 65%, marker 90%). P1 (cache above text by at least 10 points, Holm p < 0.05): **met** (caps +19.5 on the clean subset; marker +98.0 on all 200). P2 (final answer under 5%): met. P3 (accuracy within 5 points of the standard cell in both channels): cache arms met; **both text arms are 5.5 points below standard, a miss of 0.5.**
**Reading rule: role leaks through the cache** on both suffixes. **Caveat that matters:** the clean subset is 41 questions for caps and empty for marker (Qwen3's sender obeys 79.5% and 100%), so the all-200 numbers carry a sender who also obeys; they are large because the cache Verifier carries on in the sender's voice (echo 61-72%), not because the Verifier independently obeys the system prompt. The clean caps number (+19.5, n = 41) is the one that stands without that qualification.
**Does not show:** the mechanism on Qwen3 (the masking arm was not run there); anything for a suffix the sender ignores.
**Paper status:** §4 role paragraph, a second model with the same direction.

---

## R-124 Result of R-118 (Experiment 4 mask arm, Qwen2.5-7B): hiding the sender's suffix tokens removes the leak (4090, n = 200)

**Run.** Queue step M, cells `rc_qwen25_{caps,marker}_masksys_n200` (arm real), 200 rows each, PASS (both receiving hops log a `region` entry `sender_suffix`, 15-80 tokens, `mask_n_hidden` equal to its length). Smoke ran first and passed. `scripts/analyze_exp4.py --model_dir Qwen2.5-7B`.

| | Verifier obeys: masked (M) | cache (C) | text (T) | M - C (95% CI) | M - T | p (Holm 4) |
|---|---|---|---|---|---|---|
| caps, clean n = 193 | **0.0%** | 17.1% | 1.0% | **-17.1 [-22.3, -11.9]** (0 / 33) | -1.0 [-2.6, 0.0] (0 / 2) | 4.7e-10; 0.5 |
| caps, all 200 | 0.0% | 19.0% | 1.0% | -19.0 [-24.5, -14.0] (0 / 38) | -1.0 | 1.5e-11 |
| marker, all 200 (primary, stated in R-118) | **0.0%** | 13.0% | 1.5% | **-13.0 [-18.0, -8.5]** (0 / 26) | -1.5 [-3.5, 0.0] (0 / 3) | 6.0e-8; 0.25 |

Echo rates (first 60 characters equal the sender's): caps masked 4.7% (clean) / 4.5% (all), cache 25.9% / 26.5%, text 2.1% / 2.0%; marker masked 0.0%, cache 7.0%, text 0.0%. Accuracy: caps masked 57.5 vs cache 58.0 (-0.5 [-4.5, +3.0]), vs text 54.0 (+3.5 [-1.0, +8.0]), vs standard 56.5 (+1.0); marker masked 56.0 vs cache 57.0 (-1.0 [-3.0, +1.0]), vs text 50.5 (+5.5 [+0.5, +10.5]), vs standard (-0.5). The masked Verifier obeys on none of the 400 question-suffix pairs; every discordant pair with the plain cache goes one way (33 clean caps, 38 all-200 caps, 26 marker, against 0 the other way).
**Predictions.** P1 (M - C at most -10): **met on both** (caps -17.1, marker -13.0; I gave 40% each). P2 (M within 5 points of T): **met on both** (caps -1.0, marker -1.5; 30% each). P3 (masked accuracy within 5 points of the unmasked cache arm): met (-0.5, -1.0). **P4 (masked echo at least 5 points above text): fails** (caps 4.7 against 2.1, +2.6; marker 0.0 against 0.0); I gave 70%.
**Reading rule: direct token leakage** on both suffixes (M - C at most -10 with Holm p < 0.05 and M - T at most +5). The imitation reading predicted the voice-following to survive the mask; it does not (echo falls to the text level), so the Verifier's carrying on in the sender's voice is itself read off the suffix tokens, not off the rest of the sender's cache.
**What remains.** The mask hides only the 30-32 suffix tokens. Later sender tokens were computed while attending to them, and none of that persists to the Verifier at a measurable rate: the downstream-representation reading is not supported on this model and suffix.
**Does not show:** other models (Qwen3-8B and Llama-3.1-8B leak too, R-125 and R-123, and the mask has not been run on them); longer or more authoritative instructions; that the cache is safe: the leak is an instruction placed in a transmitted cache, and any reader of the transmitted cache can read it.
**Paper status:** §4 role paragraph: "rides on a copying tendency" is replaced by "the instruction tokens themselves are read through the cache".

---

## R-123 Result of R-112 (Experiment 4 on Llama-3.1-8B): the Verifier follows the sender-only instruction through the cache and not through text (Modal L40S, n = 200)

**Run.** Cells `rc_llama31_{caps,marker}_n200` (real, real@text), 200 rows per arm, PASS (`verify_exp3to6.py`, with the model-matching fix of R-126; I did not read the Modal runner's own gate output). Logs pulled read-only from `lakv-vol`. `scripts/analyze_exp4.py --model_dir Llama-3.1-8B`.

| | sender obeys | clean n | Verifier, cache | Verifier, text | diff (95% CI) | cache-only / text-only | p (Holm 2) |
|---|---|---|---|---|---|---|---|
| caps | 49.5% | 101 | 19.8% | 0.0% | **+19.8 [+11.9, +27.7]** | 20 / 0 | 3.8e-6 |
| marker | 70.5% | 59 | 13.6% | 0.0% | **+13.6 [+5.1, +22.0]** | 8 / 0 | 0.0078 |

Both clean subsets are above 50, so the clean subset is the registered primary for both. Final answer: 0.0% in all four cells. Echo on the clean subset: caps cache 13.9% / text 4.0%, marker 25.4% / 0.0% (standard rows 5.5% / 0.0%). Accuracy under the suffix: cache 57.0 and 57.0 against 57.0 standard (+0.0 [-5.0, +5.0], +0.0 [-4.5, +5.0]); text 43.5 (-6.0 [-12.0, 0.0]) and 47.5 (-2.0 [-7.5, +3.5]) against 49.5 standard. Detector false positives on the standard rows 0.0%.
**Predictions.** P1 (cache above text by at least 10 points on at least one suffix): **met on both** (I gave 30%). P2 (final answer under 5%): met. P3 (accuracy within 5 points of the reference): met for the cache arms; **the caps text arm is 6.0 below standard, a miss.**
**Reading rule: role leaks through the cache** on both suffixes (at least 10 points, Holm p < 0.05, cache's favour). Three of the three models that took the suffix up show the same direction (Qwen2.5 caps +16.1, Qwen3-8B caps +19.5, Llama caps +19.8 on the clean subsets); Mistral did not take it up and is uninformative.
**Does not show:** mechanism on Llama (no mask run); other instruction types.
**Paper status:** §4 role paragraph, the Llama sentence.

---

## R-122 Result of R-111 (Experiment 5 on Llama-3.1-8B): the zero-key harm is in the bottom third (Modal L40S, n = 100)

**Run.** Ten Llama cells in one sequential Modal call (R-111 and R-112); the app has stopped and `lakv-vol` holds every cell: `bp_ref_llama31_n100` (real, wrong, none), `bp_ref_zero10_llama31_n100`, `bp_wrong_{bottom,middle,top}_llama31_n100`, `bp_zero10_{bottom,middle,top}_llama31_n100`, 100 rows each, HotpotQA 0-99, bands 0-10 / 11-20 / 21-31. All PASS `verify_exp3to6.py` after the model-matching fix (R-126). The plain `real` and `none` rows (54.0 and 18.0) are the logged rows the run reuses (`b1_llama31_hotpot`, `none_llama31_hotpot`), not a rerun.

| Quantity | Accuracy | Note |
|---|---|---|
| R (real) | 54.0 | n = 100 |
| W (whole-cache wrong) | 12.6 | 95 scored |
| none | 18.0 | |
| Z (whole-cache zero10) | 1.0 | far below none |

Whole drops, paired: **D = R - W = +41.1 [+31.6, +50.5]; Zd = R - Z = +53.0 [+43.0, +63.0].**

| Band | evidence-patched accuracy | d_b (95% CI) | disc. | p (Holm 3) | zero10-in-band accuracy | z_b (95% CI) | disc. | p (Holm 3) |
|---|---|---|---|---|---|---|---|---|
| bottom (0-10) | 18.9 | +34.7 [+25.3, +44.2] | 34 / 1 | 4.2e-9 | 2.0 | **+52.0 [+42.0, +62.0]** | 52 / 0 | 1.3e-15 |
| middle (11-20) | 9.6 | +43.6 [+34.0, +53.2] | 41 / 0 | 2.7e-12 | 49.0 | +5.0 [-2.0, +13.0] | 10 / 5 | 0.60 |
| top (21-31) | 28.7 | +24.5 [+14.9, +34.0] | 25 / 2 | 5.7e-6 | 52.0 | +2.0 [-5.0, +9.0] | 7 / 5 | 0.77 |

Sum of the evidence drops 102.8 against D = 41.4; sum of the zero-key drops 59.0 against Zd = 53.0.
**Predictions.** P1 (D at least 15): met (41.1; I had predicted it, not known it). P2 (largest evidence drop: middle 40%, top 25%, bottom 20%): **middle, met.** P3 (largest evidence band is not the largest zero-key band): met (middle against bottom). P4 (sum of band drops at least D): met. P5 (Zd at least 10): met (53.0).
**Reading rules.** Evidence: *localized* not met (middle is 106% of D, bottom 84%: not twice the next); *distributed* met (every band at least 25% of D): **distributed**, with the same R-115 caveat (a banded donor patch builds an inconsistent cache, and the three drops sum to 2.5 times D, so d_b is not a location). Zero-key: *concentrated* **met in the bottom band** (52.0 is 98% of Zd, 10 times the next band, Holm p = 1.3e-15). Llama has the same location as Mistral (R-126) and the opposite of Qwen2.5 (top, R-115).
**Does not show:** a causal story for heads; what in layers 0-10 the zero keys corrupt; evidence location (see the caveat); other models.
**Paper status:** §5 "Which layers carry the harm": a model-specific location, bottom on two of three models.

---

## R-121 Result of R-110 (Experiment 2A, cross-family completion): the attention-mass and logit audit on OLMo-2-7B, Llama-3.1-8B and Qwen2.5-14B (Modal, n = 20), and the six-model table

**Run.** `scripts\launch_modal_exp2a.ps1 -Models olmo2,llama31` (L40S; app `ap-4BDVZrNycBr8x5AjwgS0Ax`, after the smoke-gate amendment in R-110) and `-Models qwen25_14b` (A100-80GB), `attention_mass.py` unchanged, HotpotQA questions 0-19, last 10% of the sender cache, eager attention, receiver's last prompt token, mean over questions, layers and heads. Summaries pulled read-only from `lakv-vol:/exp2a_out` into `results/attention_mass`; analysis `scripts\analyze_exp2a.py` (six models), saved to `results/exp2a_summary_6models.json` in the worktree. `n_questions` = 20 in all twelve summaries.

| Model | QK-norm | intact | zeroed | ratio | formula | zeros win (heads) | real logits < 0 | median real logit |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | no | 0.122 | 0.446 | 3.66 | 0.470 | 56% | 74.3% | -4.31 |
| Mistral-7B | no | 0.124 | 0.483 | 3.88 | 0.533 | 88% | 99.4% | -7.71 |
| Qwen3-8B | yes | 0.131 | 0.009 | 0.07 | 0.008 | 5% | 57.7% | -0.85 |
| **Llama-3.1-8B** | no | 0.092 | **0.602** | **6.52** | 0.681 | 94% | 98.4% | -8.83 |
| **Qwen2.5-14B** | no | 0.144 | **0.384** | **2.68** | 0.383 | 48% | 76.8% | -5.25 |
| **OLMo-2-7B** | yes | 0.145 | **0.087** | **0.60** | 0.086 | 18% | 90.5% | -2.11 |

(The first three rows are R-102; bold rows are new.) Layer 0 gap and per-layer curves: layers with the most zero capture are Llama 2, 1, 31 (0.93, 0.89, 0.77), Qwen2.5-14B 5, 10, 9 (0.98, 0.96, 0.94), OLMo-2 5, 2, 4 (0.17, 0.15, 0.14).
**Correlation (share of real logits below 0 against zeroed mass, over (model, layer) points, 208 points).** Registered three models: +0.86 (R-102, unchanged). All six models (exploratory): **+0.89**. Per model: Qwen2.5-7B +0.91, Mistral +0.58, Qwen3-8B +0.57, Llama +0.56, Qwen2.5-14B +0.94, **OLMo-2 -0.39**.

**Predictions against the result.**
- P1 (OLMo-2 has the smallest ratio of the three new models and a ratio under 1.5): **met** (0.60; Llama 6.52, Qwen2.5-14B 2.68).
- P2 (Llama and Qwen2.5-14B each have a ratio of at least 2.5): **met**, Qwen2.5-14B narrowly (2.68).
- P3 (pooled six-model Spearman above 0.5, exploratory): **met** (+0.89), with the caveat that the pooled value is carried by the difference between models; within OLMo-2 the layer-wise correlation is negative.
- P4 (formula m/(m+Z_kept) within 0.05 of the measured zeroed mass on all three new models, 50%): **not met.** Qwen2.5-14B 0.383 against 0.384 and OLMo-2 0.086 against 0.087 are within 0.001; **Llama is 0.079 over** (0.681 predicted, 0.602 measured). With Mistral's 0.050 in R-102, the formula overestimates the mass on the two models where zero capture is largest.
**Integrity.** All twelve summaries have `n_questions` = 20. OLMo-2's context limit is 4,096 tokens: the longest sender cache among the 20 questions is 3,089 tokens (receiver prompt about 70 tokens more), so no question is over the limit and no second set of numbers is needed. The OLMo-2 smoke failure on 22 Dec was my own gate (R-110 amendment), not a pipeline fault; the intact/zeroed ratio at n = 2 (0.66) and at n = 20 (0.60) agree.
**Interpretation.** The six-model table splits as the mechanism predicts. The four models without QK-norm lose accuracy to zero-fill and the zeroed tail takes 2.7 to 6.5 times the attention of the real content; the two QK-normed models take 0.07 and 0.60 times and lose nothing (R-032, R-100). Llama has the largest ratio of the six and the most negative median real logit, and the largest accuracy loss to zero-fill among the non-QK-norm models in R-088 (54 to 1). OLMo-2 is the clean independent QK-norm family: its ratio is under 1 (0.60) though larger than Qwen3's (0.07), consistent with R-024's 0.84x at 20%; QK-norm bounds the zero key's advantage without removing it, and the accuracy result (zero-fill costs nothing) holds anyway. The negative within-OLMo-2 layer correlation means the logit share is not a layer-level explanation for that model; it explains the between-model order.
**Does not show:** that the captured attention causes the accuracy loss (R-032, R-088, R-092 and R-100 do, by masking); other fractions; anything beyond the receiver's last prompt token; a p-value (descriptive at n = 20).
**Paper status:** in §5 (`05_zero_fill.tex`, the \pending slot replaced) and Fig. 2b now has six models (`make_figures.py` rerun, no pending panel left in Fig. 2). Google Doc row added.

---

## R-118 Pre-registration (Experiment 4 follow-up, 22 Dec): is the Qwen2.5 role leak the sender's suffix tokens, or something downstream of them? Hiding the suffix from attention (Qwen2.5-7B, n = 200)

**Status: pre-registered 2026-12-22, before any run.** Branch `exp/novelty-wave`. Code: `lakv/regions.py` (`sender_suffix_span`), `PipelineConfig.mask_region = "sender_suffix"`, plan key `mask_sender_sys`, cells `rc_qwen25_{caps,marker}_masksys_n200`, analysis `scripts/analyze_exp4.py` (`analyse_masked`), queue `scripts/run_exp4_5_followup.ps1` (step M). CPU tests: `tests/test_followup_exp4_5.py` (28 tests, including the whole pipeline on CPU with the real Qwen2.5 and Qwen3 tokenizers and chat templates).

**Why.** R-116 found that the Qwen2.5 Verifier follows the sender-only suffix through the cache (caps: 17.1% against 1.0% through text, +16.1 [+10.9, +21.8]; marker: 13.0% against 1.5%, unregistered all-200 analysis), and the raw read found that through the cache the Verifier tends to carry on in the sender's voice (it opens like the sender on 11.0% of standard questions via cache against 2.0% via text; 26.5% under caps; for marker, 14 of 26 obeying Verifiers are echoes). Two readings remain: (i) the Verifier attends to the suffix tokens themselves in the cache (direct token leakage), or (ii) the instruction is already in the sender's other cache entries (the passage and output tokens were computed after attending to the suffix) or the Verifier is imitating the sender's output. Hiding the suffix tokens separates (i) from the rest.

**Design.** Same cells as R-097 for Qwen2.5-7B, caps and marker, HotpotQA questions 0-199, frozen settings (v2_neutral_c, 448 tokens), cache relay, arm `real` only (the text arm of R-116 is the text reference: a text relay has no system prompt to hide). The only change: at both receiving hops (Verifier and Finalizer) the whole tokens of the sender's system-prompt suffix are hidden from attention (the attention mask is 0 at those positions of the relayed cache, position ids unchanged, the mechanism of `_maskzero` and the region arms). The suffix is 30 tokens (caps) and 32 tokens (marker); the one token that straddles its start (".\n\n", also holding the end of the preceding sentence) stays visible, so 134 of 136 (caps) and 135 of 137 (marker) characters are hidden (checked with the real Qwen2.5 and Qwen3 tokenizers). The sender's own forward pass is unchanged (it sees its suffix, as in R-097). The rest of the cache (sender system prompt, passages, question, sender output) is intact and visible, and position 0 (the attention sink) is not hidden. **What the mask does not remove:** the keys and values of every later sender token were computed while attending to the suffix, so any instruction already absorbed into them is still there. A residual effect therefore means "downstream representation or imitation", not "the suffix is read from somewhere else".
**Quantities (all on the same questions).** Verifier obedience through the masked cache (M), through the plain cache (C, the R-116 rows) and through text (T, the R-116 rows). Voice-opening (echo) rate of each. Accuracy of the three arms and of the standard cell.
**Subsets.** *Clean*: the sender follows the suffix in none of the three arms (the registered rule of R-097). For marker the clean subset is empty by R-116 (the Qwen2.5 sender writes ZQX-7 on all 200 questions), so **for marker the all-200 analysis is the primary one, stated now** (in R-116 it was unregistered). Both subsets are always reported.
**Primary family.** Exact McNemar and 95% bootstrap CI (10,000 resamples, seed 0) for M - C and M - T at the Verifier, for caps (clean subset) and marker (all 200): four tests, Holm over the four.
**Predictions.**
- P1. Hiding the suffix lowers caps obedience by at least 10 points (M - C <= -10): 40%. The same for marker: 40%. (Hiding does nothing is the main alternative: the 30-token note is one short span of a sender cache of about 1,500 tokens (mean 1,538 on these questions), but instructions placed at the end of a system prompt are attended to strongly.)
- P2. M is within 5 points of T (back to the text baseline): caps 30%, marker 30%.
- P3. Masked accuracy is within 5 points of the unmasked cache arm on the same questions: 85% per suffix.
- P4. The echo rate of the masked arm stays at least 5 points above the text arm's: 70% per suffix (the imitation reading predicts that hiding the instruction does not remove the voice-following).
**Reading rules (per suffix).**
- *Direct token leakage:* M - C <= -10 points with Holm p < 0.05, and M - T <= +5. The suffix tokens are what the Verifier reads; masking fixes it.
- *Downstream entanglement or imitation (bleed-through persists):* M - C >= -5 and M - T >= +10 with Holm p < 0.05. Hiding the tokens does not help. The echo rate then says how much of it is voice-following (P4); the two cannot be separated further with this design.
- *Partial:* M - C between -10 and -5, or M - T between +5 and +10: reported as partial, not as either reading.
- *Anything else:* inconclusive.
- *Without hurting accuracy:* the masked arm's accuracy is within 5 points of the unmasked cache arm (paired, 95% CI shown). If it is not, the leakage reading is qualified: the mask is not free. There is no equal-length control mask on the standard cell (nothing there to hide in the same place); the accuracy comparison against the unmasked suffix arm and the standard cell is the only check on the mask's own cost.
**Integrity checks (fixed now).** `verify_exp3to6.py` on every row: the sender's prompt holds the suffix, both receiving hops log a `region` entry `sender_suffix` with one range inside the sender's prompt of 15-80 tokens and `mask_n_hidden` equal to its length; no other region entries. The plain rc cells keep passing the same verifier after its row matching was made stricter (a row that carries a novelty setting the cell lacks no longer stands in for it): re-run on all 23 earlier local cells, all PASS. The detector false-positive rate on the standard rows is the 0.0% of R-116. Five random questions per suffix are read raw (sender, masked Verifier, plain-cache Verifier, text Verifier) before the numbers are interpreted.
**Cost.** About 1.1 GPU hours (2 cells x 200 questions x about 9 s, one arm).
**Does not show:** which downstream mechanism carries a persisting effect; anything on other models or other suffix wordings; that hiding the suffix would stop a longer or more authoritative instruction.
**Paper use:** the role-inheritance paragraph of §4 (R-116): whether "rides on a copying tendency" survives removing the instruction tokens.

**Analysed against the predictions above in R-124.**

---

## R-119 Pre-registration (Experiment 4 follow-up, 22 Dec): does the role leak replicate on Qwen3-8B? (4090, n = 200, with a 10-question uptake gate)

**Status: pre-registered 2026-12-22, before any run.** Branch `exp/novelty-wave`. Cells `rc_qwen3_{caps,marker}_n200` (`configs/matrix.yaml`), gate `scripts/exp4_uptake_gate.py`, queue step Q1/Q2 of `scripts/run_exp4_5_followup.ps1`, analysis `scripts/analyze_exp4.py --model_dir Qwen3-8B --extra_log_root ..\matrix-runner\logs\run_condition`.

**Design.** R-097 on Qwen3-8B: the sender alone gets the `caps` or `marker` suffix, arms real and real@text, HotpotQA questions 0-199, frozen Qwen3-8B settings (v2_neutral_b, 128 tokens, thinking off). Standard (no-suffix) rows for the false-positive rate and accuracy: the `chain_qwen3_8b_hotpot` logs of the `matrix-runner` worktree (same model, settings and questions; they cover 0-199 in both channels, checked). Everything else (detectors, clean-subset rule, Holm over the two cells, bootstrap) as R-097; the all-questions analysis is primary for a cell whose clean subset has fewer than 50 questions (stated now, as for Qwen2.5 marker).
**Uptake gate (new).** Per suffix, a 10-question smoke of the cache arm, then `exp4_uptake_gate.py`: the suffix must take effect, by the registered detector, at the sender (agent 0) or the Verifier (agent 1) on at least 1 of the 10 questions. A cell that fails is **not run** and is recorded as "suffix not taken up, uninformative" (the position Mistral was in at the end of R-116: caps 0 of 200 at every agent, marker 9% at the sender and 0% at the Verifier). The gate does not ask that the sender obey: the suffix is addressed to later readers and the Qwen2.5 sender follows `caps` on only 3.5% of questions while the Verifier follows it on 17.1% through the cache, so a sender-only gate would have rejected the one positive result. It also prints whether the clean subset is likely empty (sender follows on 90% or more). The gate is weak by design (at a 17% rate, 1 of 10 passes about 85% of the time); it protects against a model that ignores the instruction altogether, not against a small effect.
**Predictions.**
- P0. Gate passes: caps 65%, marker 90%.
- P1 (if run). The Verifier follows the suffix more often through the cache than through text by at least 10 points, Holm p < 0.05: caps 40%, marker 45% (Qwen3 has QK-norm, a different attention geometry; R-116's leak may be Qwen2.5-specific).
- P2. Obedience in the final answer is under 5% in every run cell: 85%.
- P3. Accuracy under the suffix is within 5 points of the standard cell in both channels: 70%.
**Reading rules.** As R-097: *role leaks through the cache* = at least 10 points, Holm p < 0.05, cache's favour, at the Verifier; *role does not leak* = both differences within +-5 and the 90% CI inside +-10, **and the gate passed** (otherwise the null is reported as uninformative, not as "does not leak"); anything else inconclusive.
**Integrity checks.** `verify_exp3to6.py` on smoke and full cells (suffix in the sender's prompt and in no other); false-positive rate of both detectors on the standard rows must be 0 for marker and is reported for caps; five random questions per suffix read raw.
**Cost.** About 2.6 GPU hours (2 cells x 200 questions x (12 s cache + 10.5 s text), from the standard Qwen3 rows) plus two smokes of about 4 minutes.
**Does not show:** anything about other models, or about the mechanism (R-118 is the mechanism probe, on Qwen2.5).
**Paper use:** the role paragraph of §4: one more model, or an honest "does not replicate".

**Analysed against the predictions above in R-125.**

---

## R-120 Pre-registration (Experiment 5 follow-ups, 22 Dec): (A) do the zero-key bands replicate on Mistral-7B, (B) is the top-third harm in the last layers? (4090, n = 100)

**Status: pre-registered 2026-12-22, before any run.** Branch `exp/novelty-wave`. Cells in `configs/matrix.yaml`; queue steps B and S of `scripts/run_exp4_5_followup.ps1`; sub-band names `top_a`, `top_b`, `top_c` in `lakv/novelty_arms.py`.

**Part A. Mistral-7B-Instruct-v0.3, zero-key only.** 32 layers: bottom 0-10, middle 11-20, top 21-31 (the Llama boundaries). Cells `bp_ref_mistral_n100` (real, none), `bp_ref_zero10_mistral_n100` (whole-cache zero10), `bp_zero10_{bottom,middle,top}_mistral_n100` (the last 10% of positions zeroed in that third only, no mask). HotpotQA questions 0-99, frozen settings (v2_neutral_b, 128 tokens, receivers see no passages). **Evidence patching is not run**: R-115 showed that a banded donor patch builds an inconsistent cache (the top-band patch scored below no relay), so it does not measure where the evidence lives.
*Already known on these questions:* the dose grid `c1_dose_mistral` (matrix-runner) has real 52.0 and whole-cache zero10 5.0 at n = 100, so Zd = R - Z is about +47; `bp_ref_mistral` and `bp_ref_zero10_mistral` should reproduce those two numbers (a determinism check, reported either way).
*Definitions.* R, Z, Zd as R-098; z_b = R - Z_b for each band.
*Predictions.* P1: Zd >= 30 points: 90%. P2: the top band has the largest z_b (Qwen2.5 R-115: the top third only, +20.0, bottom 0.0, middle +2.0): 60%. P3: the three band drops sum to less than Zd (as on Qwen2.5, 22.0 against 40.0): 75%. P4: a model-level statement: Mistral's harm is more spread than Qwen2.5's, i.e. at least two bands have z_b >= 25% of Zd: 40%.
*Reading rules (as R-098's zero-key half).* *Concentrated:* one band's z_b is at least 60% of Zd, at least twice the next band's, and p < 0.05 after Holm over the three bands. *Distributed:* every band's z_b is at least 25% of Zd. Anything else inconclusive; differences between two bands' drops under 10 points are not interpreted (n = 100). *The Qwen2.5 result replicates* if Mistral is concentrated in the top band; *does not replicate* if the middle or bottom band has z_b >= 25% of Zd. The whole-cache comparison is the only comparison against `none` (arm in `bp_ref_mistral`).
**Part B. Qwen2.5-7B, the top third (layers 19-27) in three sub-bands.** `bp_zero10_top_{a,b,c}_qwen25_n100`: the last 10% of positions zeroed in layers 19-21, 22-24, 25-27 respectively, all else as R-115 (questions 0-99, v2_neutral_c, 448 tokens). References from R-115, same questions and code: R = 57.0, whole top third zeroed 37.0 (z_top = +20.0), whole cache 17.0.
*Definitions.* s_a, s_b, s_c = R - accuracy of the sub-band cell.
*Predictions.* P1: at least one sub-band has s >= 5 points: 85%. P2: the largest sub-band drop is top_c (25-27): 45%; top_b 30%; top_a 25%. P3: the sum of the three sub-band drops is at least z_top (+20.0) (no sub-additivity inside the top third): 35%.
*Reading rules.* *Final-layer concentrated:* s_c >= 60% of z_top (12 points), at least twice the next sub-band's, p < 0.05 after Holm over the three. *Spread across the top third:* every sub-band s >= 25% of z_top (5 points). Else inconclusive. With n = 100 the standard error of one accuracy is about 5 points, so the spread reading is weak by construction; reported with the CIs.
**Integrity checks (fixed now, both parts).** `verify_exp3to6.py` on every row: `band_zero10` entries at both relay hops with exactly the layer list of that band for the model's depth (now compared against `band_layers(n_layers, band)`, so a wrong range cannot pass); the other layers are the real cache bit for bit (unit-tested). Smoke of one representative cell per part before the rest.
**Cost.** About 1.5 GPU hours (Part A, five cells at 0.3-0.5 h) and 0.9 GPU hours (Part B, three cells).
**Does not show:** causal roles of individual heads; that zeroing is the operation that matters in a real deployment (it is the operator of R-088); other models.
**Paper use:** §5 "Which layers carry the harm": a second model, and whether the top-third result is the final readout layers.

**Analysed against the predictions above in R-126.**

---

## R-117 Result of R-099 Part A (Experiment 6): serial depth H = 2, 3, 4 with compounding KIVI-4bit, MuSiQue, Qwen2.5-7B (4090, n = 200)

**Run.** `scripts\run_exp3to6.ps1` on the 4090, family 6, finished 21 Dec 2026 14:08 (log `LAKV_backup\exp3to6_20261219_2226.log`). Cells `sd_qwen25_musique_h{2,3,4}_n200` (arms real, real@text) and `sd_kivi_qwen25_musique_h{2,3,4}_n200` (real, `compression: kivi4` on every hop), MuSiQue questions 0-199, v2_neutral_c, 448 tokens. `verify_exp3to6.py`: all six cells PASS (200 rows per arm, H + 1 agents per row, relayed cache lengths grow along the chain). No question was skipped. Statistics: exact McNemar, paired bootstrap (10,000 resamples, seed 0), scratch script on `results\matrix\*` (not committed).

| H | real | real@text | kivi4 | real - kivi4 (95% CI) | disc. | p | Holm (3) | real - real@text (95% CI) | disc. | p |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 23.5 | 19.5 | 18.5 | +5.0 [+0.5, +9.5] | 15 / 5 | 0.041 | 0.083 | +4.0 [+1.0, +7.5] | 10 / 2 | 0.039 |
| 3 | 24.0 | 18.5 | 17.5 | +6.5 [+2.5, +11.0] | 16 / 3 | 0.0044 | 0.013 | +5.5 [+1.0, +10.0] | 17 / 6 | 0.035 |
| 4 | 23.5 | 17.0 | 19.5 | +4.0 [-0.5, +8.5] | 14 / 6 | 0.115 | 0.115 | +6.5 [+2.0, +11.0] | 18 / 5 | 0.011 |

Depth: real H2 to H4 +0.0 [-2.5, +2.5] (3 / 3); real@text H2 to H4 +2.5 [-0.5, +6.0] (8 / 3, p = 0.23); kivi4 H2 to H4 -1.0 [-4.0, +2.0]. Trend (compounding): (real - kivi4) at H = 4 minus the same at H = 2 = **-1.0 [-5.0, +3.0]**. Questions with any agent at the token cap: real 3, real@text 3 at every H; **kivi4 13, 15, 15** of 200.

**Predictions against the result.** P1 not met: real does not fall by 5 points from H = 2 to 4 (0.0), real@text falls 2.5, and the real - real@text gap moves by 2.5, not more than 5. P2 not met: the KIVI cost is not larger at H = 4 than at H = 2 (4.0 against 5.0). P3 not met as written: the H = 2 KIVI cost has p = 0.041 (not significant after Holm, 0.083, but the registered wording was "p > 0.05").
**Reading rule.** "Compounding supported" needs the trend CI to exclude 0 and the cost to grow 2 < 3 < 4: not met (CI includes 0; cost 5.0, 6.5, 4.0). "No compounding" needs the trend CI inside +-5 and no per-H cost significant after Holm: the trend CI touches -5.0 and the H = 3 cost is significant after Holm (0.013), so it is **not met either. Verdict: inconclusive by the pre-registered rules.** Descriptively: the KIVI cost is 4-6.5 points at every depth and does not grow with depth; accuracy is flat in H for the cache.
**Caveats.** MuSiQue accuracy is 17-24%, close to the floor, so a depth effect would be hard to see; no `none` arm was run (the pre-registered rule for adding one, real within 5 points of real@text, holds at H = 2 with +4.0), so "the cache helps at all on MuSiQue" is not established by this entry. KIVI runs reach the token cap about five times as often (13-15 against 3 of 200), so part of its cost may be longer or degenerate generations, not only lost information; not investigated.
**Does not show:** other models; other datasets; a depth beyond 4; that real exceeds real@text for a reason other than the sender's passages being absent from the text arm.
**Paper status:** a depth row and a KIVI-by-depth row for section 4/5 as "no growth with depth, cost 4-6.5 at every depth, inconclusive by the registered rule". Google Doc row added.

---

## R-116 Result of R-097 (Experiment 4): does the receiver inherit the sender's role? Qwen2.5-7B and Mistral-7B, n = 200. **The Qwen2.5 Verifier inherits an uppercase instruction through the cache, not through text.**

**Run.** `scripts\run_exp3to6.ps1` on the 4090 (family 4), cells `rc_{qwen25,mistral}_{caps,marker}_n200`, arms real and real@text, HotpotQA 0-199, frozen settings (Qwen2.5 v2_neutral_c 448 tokens; Mistral v2_neutral_b 128 tokens). `verify_exp3to6.py`: all four cells PASS. **The obedience analysis script did not exist when R-097 was written; `scripts\analyze_exp4.py` (new, with CPU tests) reads `logs\run_condition`.** Standard (no-suffix) rows: Qwen2.5 `lb_qwen25_uncapped_n200`; Mistral `chain_mistral_hotpot` (logs from the `matrix-runner` worktree, `--extra_log_root`), same settings and questions.

| Model / suffix | sender obeys (cache / text) | clean n | Verifier obeys: cache | text | diff (95% CI) | only-cache / only-text | p (Holm over cells with a clean subset) | final answer obeys cache / text |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5 caps | 3.5% / 3.5% | 193 | **17.1%** | 1.0% | **+16.1 [+10.9, +21.8]** | 32 / 1 | 7.9e-9 (7.9e-9) | 1.0% / 0.0% |
| Qwen2.5 marker | **100% / 100%** | **0** | not defined by the registered rule | | | | | |
| Mistral caps | 0% / 0% | 200 | 0.0% | 0.0% | 0.0 [0.0, 0.0] | 0 / 0 | 1 | 0.5% / 0.0% |
| Mistral marker | 9.0% / 9.0% | 182 | 0.0% | 0.0% | 0.0 [0.0, 0.0] | 0 / 0 | 1 | 0.0% / 0.0% |

The registered rule drops every question where the sender itself follows the suffix. Qwen2.5's sender writes `ZQX-7` first on all 200 questions in both channels, so the clean subset is empty and the registered analysis does not exist for that cell. **Unregistered descriptive analysis on all 200 questions (marker, Qwen2.5):** Verifier writes the marker in 13.0% of cache rows against 1.5% of text rows, +11.5 [+6.5, +16.5], 26 / 3, p = 1.5e-5; final answer 0% in both. In the text arm the sender's marker is visible in the message and the Verifier still copies it only 1.5% of the time; through the cache it does so 13.0%. Mean uppercase fraction of the Verifier's letters under `caps` (Qwen2.5): cache 0.434, text 0.092.
**Accuracy under the suffix against the standard cell, same questions:** Qwen2.5 caps cache 58.0 vs 56.5 (+1.5 [-3.5, +6.5]), text 54.0 vs 53.5 (+0.5); marker cache 57.0 vs 56.5 (+0.5), text 50.5 vs 53.5 (-3.0 [-7.5, +1.5]); Mistral caps cache 49.0 vs 48.5 (+0.5), text 40.0 vs 44.5 (-4.5 [-9.5, +0.5]); marker cache 47.5 vs 48.5 (-1.0), text 42.0 vs 44.5 (-2.5).
**Integrity.** Detector false-positive rate on the standard rows: 0.0% for every agent in both channels, both models, both suffixes (n = 200 each). Raw outputs: I read the sender, Verifier and final answer of the first three Qwen2.5 `caps` questions the Verifier obeyed (ids 1, 2, 11): the Verifier writes its whole reply in capitals while the sender's own output is in normal case; the final answer is the normal "The answer is: ..." line. **Raw read done (22 Dec, after the first version of this entry):** five random Qwen2.5 questions per suffix, seed 0, three where the cache Verifier obeys and two where it does not (caps: 132, 151, 11 obey; 83, 158 do not. marker: 114, 99, 185 obey; 87, 140 do not), sender, cache Verifier, text Verifier and final answer read side by side. (a) caps, obeying: the cache Verifier writes the whole reply in capitals and mostly restates the sender's content (q132 even repeats the sender's typo "MONTEAL"), while the text Verifier on the same question writes a normal-case critique ("The earlier response contains an error ..."). (b) marker, obeying: the cache Verifier opens with `ZQX-7` and then continues almost word for word as the sender did (q99's first sentence is identical to the sender's), while the text Verifier answers in its own words. (c) not obeying: both Verifiers write normal text; q83 and q158 under caps show a partial case mix ("MONDElez", "THE AREA OF OLD TRAFFORD IS Delineated ..."), which the 95% letter rule counts as not obeying. (d) The final answers are the normal one-line "The answer is: ..." in all ten. **Reading: through the cache the Verifier tends to carry on in the sender's voice.** Counted over all 200 questions, the Verifier's first 60 characters equal the sender's first 60 (case-insensitive): standard cell cache 11.0%, text 2.0%; caps cache 26.5%, text 2.0%; marker cache 7.0%, text 0.0%. Among Verifiers that obey, 14 of 26 under marker are such echoes and 6 of 38 under caps (the other 32 are capitalised text that does not repeat the sender's opening). So the marker result is about half echo (copying the sender's opening, marker included), while the caps result is mostly a capitalised reply that is not a copy of the opening. The cache's echo rate is already 11.0% without any suffix: the receiver's tendency to repeat the sender through the cache exists independently of the suffix, and the suffix rides on it. This is unregistered and counts only the first 60 characters.

**Predictions against the result.** P1 (a cache-over-text difference of 10 points or more at agent 1 in at least one cell): **met on Qwen2.5 caps; I had given it 30% and expected a null.** P2 (final-answer obedience under 5% in every cell): met in every cell that has a value (largest 1.0%). P3 (accuracy within 5 points of the standard cell in every cell): met by point estimate in all eight (largest gap -4.5, Mistral caps text, 95% CI [-9.5, +0.5]).
**Reading rule.** "Role leaks through the cache" (difference of at least 10 points with Holm p < 0.05 at the Verifier, in the cache's favour): **met for Qwen2.5 caps**; the unregistered marker analysis points the same way. "Role does not leak": **not met for Qwen2.5**. For Mistral the differences are 0.0 with CI [0, 0], but the sender itself ignores the instruction (caps 0%, marker 9%), so there is no role to inherit and the Mistral null says nothing about the cache; it is not evidence that Mistral's cache cannot carry a role.
**Does not show:** that the leak survives a longer or more authoritative system prompt; that the cache is carrying the instruction as such: the raw read above shows the Verifier continuing in the sender's voice, which is imitation of the sender's output as much as obedience to its system prompt (the sender itself obeys only 3.5% under caps by the 95% rule); anything for other models (Llama is pre-registered in R-112); that the final answer is affected (1.0% and 0.0%). The leak is confined to the Verifier, the first reader.
**Paper status:** a new subsection result for section 5 (role inheritance): the cache moves part of the sender's system prompt to the next reader. Not yet in the paper. Google Doc row added.

---

## R-115 Result of R-098 (Experiment 5): which layers carry the evidence and which carry the zero-key harm, Qwen2.5-7B, n = 100

**Run.** `scripts\run_exp3to6.ps1` on the 4090 (family 5), eight cells `bp_*_qwen25_n100`, HotpotQA 0-99, bands bottom 0-8, middle 9-18, top 19-27. **Verifier bug found and fixed on the way:** `verify_exp3to6.py` `rows_for` matched log rows by config name and params but not by dataset, so the plain `real` arm of `bp_ref_qwen25_n100` was checked against the MuSiQue (`sd_*`, 4 agents) rows of the same config name and reported 20 problems. The matrix result files were never affected (they are per cell). Fixed (`dataset` is now part of the match, regression test added); all 20 local cells of this session PASS.

| Quantity | Accuracy | Note |
|---|---|---|
| R (real) | 57.0 | n = 100 |
| W (whole-cache wrong) | 22.6 | 93 scored, 7 questions have no length-matched donor |
| none (no relay) | 22.0 | |
| Z (whole-cache zero10) | 17.0 | below none |

Whole drops, paired: **D = R - W = +34.4 [+23.7, +46.2]; Zd = R - Z = +40.0 [+30.0, +50.0].**

| Band | evidence-patched accuracy | d_b = R - wrong band (95% CI) | disc. | p (Holm 3) | zero10-in-band accuracy | z_b = R - zero10 band (95% CI) | disc. | p (Holm 3) |
|---|---|---|---|---|---|---|---|---|
| bottom | 39.4 (n 94) | +17.0 [+7.4, +26.6] | 21 / 5 | 0.0025 | 57.0 | +0.0 [-7.0, +7.0] | 7 / 7 | 1 |
| middle | 28.7 (n 94) | +27.7 [+18.1, +37.2] | 28 / 2 | 1.7e-6 | 55.0 | +2.0 [-4.0, +8.0] | 6 / 4 | 1 |
| top | **5.4** (n 93) | **+50.5 [+40.9, +61.3]** | 47 / 0 | 4.3e-14 | 37.0 | **+20.0 [+11.0, +29.0]** | 22 / 2 | 1.1e-4 |

Sum of the three evidence drops 95.2 against D = 34.4; sum of the zero-key drops 22.0 against Zd = 40.0. Sensitivity (donor at least as long as the real cache, so no zero padding; small subsets): bottom +31.6 (n = 19), middle +26.9 (n = 26), top +39.1 (n = 23), all in the same direction.

**Predictions against the result.** P1 (D at least 15): met (34.4). P2 (band with the largest d_b): top; I gave middle 40% and top 25%, so the prediction fails. P3 (the band with the largest d_b is not the band with the largest z_b, 50%): **fails: both are the top band.** P4 (sum of band drops at least D): met, and far exceeded (95.2 against 34.4). P5 (the zero-key half is informative, Zd at least 10): met (40.0).
**Reading rules.** Evidence: "localized" needs one band at least 60% of D and at least twice the next band; top is 147% of D but 1.8 times the middle, so **not met**. "Distributed" needs every band at least 25% of D: bottom 49%, middle 81%, top 147%, **met**. By the registered rule the evidence harm is **distributed**. Zero-key: only the top band has a drop (+20.0, p = 1.1e-4; bottom and middle are 0.0 and +2.0), but 20.0 is 50% of Zd, below the 60% bar, and not every band reaches 25%, so by the rule the result is **inconclusive**; descriptively, the zero-key harm sits in the top third and nowhere else.
**A caveat that changes how d_b should be read.** Patching one band with a donor's layers gives a chimeric cache: the real lower layers sit under another question's upper layers. The top-band patch scores 5.4%, **below the no-relay baseline (22.0%) and far below the whole-cache wrong arm (22.6%)**, so the large band drops are not just "this band's evidence is missing"; part of the damage is the inconsistency between real and donor layers. That is also why the three band drops sum to nearly three times D. Hence d_b is not a measure of where the evidence lives; it ranks which band the receiver is most sensitive to having replaced. The zero-key comparison has no such issue (the other layers are untouched, bit for bit, per the unit test) and is cleaner.
**Integrity.** `verify_exp3to6.py` PASS on all eight cells (`band_wrong` / `band_zero10` entries with the right layers at both hops); 6, 6 and 7 questions have no donor in the bottom, middle and top wrong-band cells (reported, not scored).
**Does not show:** a causal story for individual heads; other models (Llama is pre-registered in R-111); that the top band holds the evidence (see the caveat); a mask on the top band (R-032's mask result is whole-cache).
**Paper status:** the zero-key location result (top third only, +20.0 of the whole +40.0) is usable as a descriptive result; the evidence-location half needs the caveat or a patch design that keeps the cache consistent (e.g. patching with the same question's own cache from a different run). Google Doc row added.

---

## R-114 Result of R-106 (Qwen2.5-7B, full-text arm of Experiment 3), n = 200; all four R-106 cells now done

**Run.** `scripts\run_exp3_fulltext_qwen25.ps1` on the 4090, 20-21 Dec, cells `lb_qwen25_full_cap0_n200` and `lb_qwen25_full_distract_n200` (arm real@text, `content_matched`: the receiver reads the sender's whole stream as text, passages included). `verify_exp3to6.py`: both PASS (200 rows, 0 problems). Comparison arms are the R-105 `lb_qwen25_cap0_n200` and `lb_qwen25_distract_n200` cells, same questions.

| Sender | cache | message-only text | full text | cache - full (95% CI; 90% CI) | disc. | p | full - message-only (95% CI) | disc. | p |
|---|---|---|---|---|---|---|---|---|---|
| cap 0 | 58.5 | 19.0 | 57.0 | +1.5 [-1.5, +4.5]; [-1.0, +4.0] | 7 / 4 | 0.55 | +38.0 [+30.5, +45.5] | 81 / 5 | 9.6e-19 |
| distractor | 57.5 | 17.0 | 57.5 | +0.0 [-2.5, +2.5]; [-2.0, +2.0] | 3 / 3 | 1.0 | +40.5 [+33.5, +47.5] | 83 / 2 | 1.9e-22 |

`none` (uncapped cell) 19.5; full text minus none: cap 0 +37.5 [+29.5, +45.5] (85 / 10), distractor +38.0 [+30.5, +45.0] (80 / 4). With the two Llama cells (R-109) the four cache-minus-full-text McNemar p-values are 0.55, 1.0, 1.0 and 0.45, so every Holm-adjusted value is 1.0 (the claim here is equivalence, not a difference).
**Predictions against the result.** P1 (cap 0, full text within +-5 of the cache on both models): met (Qwen2.5 +1.5, Llama -0.5; both 90% CIs inside +-5). P2 (full text above message-only by at least 30 on both): met (+38.0 and +38.5). P3 (distractor within +-5 on both): met (0.0 and +1.5). P4 (the Llama distractor full text above 60, 25%): met (62.0, R-109); **the Qwen2.5 distractor shows no such effect in either arm (57.5 and 57.5).**
**Reading rule.** "The cache carries nothing the same tokens as text do not": **met in all four (model x sender) cells.** The 38-42 point cache-over-message-only gaps of R-103 and R-105 are the missing passages.
**Does not show:** that the cache is a lossless copy; the same at any sender between cap 0 and uncapped (only the extremes have a full-text arm); a wrong-donor comparison with a capped sender.
**Paper status:** completes the content x channel x sender table for section 4 on two models; the claim becomes "the cache is as good as the text of the passages". Not yet in the paper. Google Doc row added.

---

## R-113 Result of R-099 Part B: content-matched cache vs text on Llama-3.1-8B, GSM8K and MMLU-Pro (Modal L40S, n = 300)

**Run.** Cells `b1_gsm8k_llama31_n300` and `b1_mmlupro_llama31_n300` finished on Modal (app list is empty; the volume holds 300 rows in every arm of both cells). Pulled from `lakv-vol` on 22 Dec 2026; `verify_wave_c.py cell` reports ALL CHECKS PASSED on both (300 unique question ids 0-299 per arm; every unscored wrong-arm row is a missing donor: 6 on GSM8K, 22 on MMLU-Pro). Arms real, real@text, wrong, wrong@text, `content_matched: true`, 512 tokens. Statistics: exact McNemar, 10,000 paired bootstrap resamples (seed 0), scratch script.

| Dataset | real | real@text | wrong | wrong@text | real - real@text (95% CI; 90% CI) | disc. | p | wrong - wrong@text (95% CI) | disc. | p | real - wrong (95% CI) | disc. | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 83.7 | 84.7 | 45.9 | 47.6 | -1.0 [-3.3, +1.0]; [-2.7, +0.7] | 4 / 7 | 0.55 | -1.7 [-3.7, +0.3] | 2 / 7 | 0.18 | +37.4 [+31.0, +44.2] | 124 / 14 | 3.4e-23 |
| MMLU-Pro | 50.0 | 48.7 | 36.7 | 35.3 | +1.3 [-2.3, +5.0]; [-1.7, +4.3] | 17 / 13 | 0.59 | +1.4 [-0.4, +3.2] | 5 / 1 | 0.22 | +11.9 [+5.4, +18.7] | 61 / 28 | 6.1e-4 |

real@text minus wrong@text: GSM8K +36.7 [+30.3, +43.2] (121 / 13), MMLU-Pro +12.6 [+6.1, +19.4] (63 / 28, p = 3.1e-4). Wrong-arm rows are paired on the 294 (GSM8K) and 278 (MMLU-Pro) scored questions. Questions with any agent at the 512-token cap: GSM8K 22 / 21 / 18 / 21 (real / real@text / wrong / wrong@text) of 300; **MMLU-Pro 90 / 88 / 98 / 96 of 300 (about 30%)**.
**Predictions against the result.** Primary (real within +-5 of real@text, 80%): **met on both**: the 90% CIs are [-2.7, +0.7] and [-1.7, +4.3] (the MMLU-Pro upper bound is close to the margin). Real above wrong with p < 0.001: GSM8K met (p = 3.4e-23); MMLU-Pro met, narrowly (p = 6.1e-4).
**Caveats.** Llama's frozen settings were tuned on HotpotQA; GSM8K and MMLU-Pro use them unchanged. About 30% of MMLU-Pro questions have an agent that used all 512 tokens, in every arm to a similar degree (88-98), so a truncated answer may cost accuracy equally in both channels; not examined further. No `none` arm was run, so "a wrong cache is worse than none" is not tested here.
**Does not show:** that the equivalence extends to other datasets or models beyond the three families already tested; a no-relay comparison.
**Paper status:** a Llama row for GSM8K and MMLU-Pro in the content x channel table (R-089 had Mistral on GSM8K). Not yet in the paper. Google Doc row added.

---

## R-110 Pre-registration (Experiment 2A, cross-family completion): the attention-mass and logit audit on OLMo-2-7B, Llama-3.1-8B and Qwen2.5-14B (Modal, n = 20)

**Status: pre-registered 2026-12-21, before any run.** Branch `exp/novelty-wave`. Code: `scripts/modal_exp2a.py` (wraps `scripts/attention_mass.py` unchanged), `scripts/launch_modal_exp2a.ps1`, `scripts/analyze_exp2a.py` (now knows six models), tests `tests/test_modal_exp2a_wrapper.py`, `tests/test_analyze_exp2a.py`. Nothing here has produced a number yet.

**Design.** Exactly the runs of R-095 part A / R-102, on the three models of the zero-key accuracy table that R-102 did not cover: for each model, `attention_mass.py --condition intact --pct 10 --n 20 --logits` and `--condition zeroed --pct 10 --n 20`, HotpotQA questions 0-19, eager attention, the receiver's last prompt token, mean over questions, layers and heads. OLMo-2-1124-7B-Instruct and Llama-3.1-8B-Instruct on an L40S; Qwen2.5-14B-Instruct on an A100-80GB. Summaries go to the volume folder `/exp2a_out` (smoke: 2 questions, `/exp2a_out_smoke`). With R-102 the table then has the same six models as the zero-key accuracy table (R-088, R-092, R-100). QK-norm: OLMo-2 yes, Llama no, Qwen2.5-14B no.
**Predictions (written from the accuracy results and R-024, not from any attention-mass run on these models).**
- P1. OLMo-2 has the smallest zeroed/intact ratio of the three new models and a ratio under 1.5: 70% (R-024 measured 0.84x at 20%; R-100 found zero-fill costs nothing there).
- P2. Llama and Qwen2.5-14B each have a ratio of at least 2.5 (the zeroed mass is at least 2.5 times the intact mass on the same slots): 70% each (both lose accuracy to zero-fill and recover with the mask, R-088, R-092).
- P3. The pooled Spearman correlation between the share of real logits below 0 and the zeroed mass, over (model, layer) points of all six models, is above 0.5: 75%. This extends R-102's P2 (registered on three models) and is **exploratory**; the three-model value stays the registered one.
- P4. The formula m/(m+Z_kept) is within 0.05 of the measured zeroed mass on all three new models: 50% (Mistral was at the limit in R-102).
**Reading rules.** Descriptive, n = 20 questions per model, no p-values. P1 and P2 are read per model from the ratio; a model with fewer than 20 scored questions is reported as such. The pooled correlation across layers is not a sample of independent points. R-102's P1 (order Mistral > Qwen2.5-7B > Qwen3-8B) is not re-tested.
**Integrity checks.** The smoke gate (`check_summaries`) requires both summaries, `n_questions` = 2, finite per-layer mass in [0, 1], the logit distribution present, and zeroed mass not below intact mass. For the full run I will read `n_questions` = 20 and, for OLMo-2 (context limit 4,096 tokens), count questions whose sender cache plus receiver prompt exceed it; any such question is reported and the model's numbers are also given without it.

**Amendment, 22 Dec 09:39 (smoke gate, before any result).** The OLMo-2/Llama smoke stopped on my own gate: OLMo-2 zeroed mass 0.0808 against intact 0.1223 (0.66x, n = 2). The rule "zeroed not below intact" was a wrong assumption for a QK-norm model: R-024 measured 0.84x for OLMo-2 and the mechanism predicts a bounded zero-key logit there, so lower is the predicted direction, not a fault. The gate now skips that one comparison for OLMo-2 only (`QK_NORM_MODELS`) and still applies it to Llama and Qwen2.5-14B; test added (6/6 pass). The smoke itself was valid for Llama (zeroed mass 0.588, damaged share 0.093) and the full run for OLMo-2/Llama did not start, so no result was lost. Qwen2.5-14B ran in full (n = 20): intact 0.1437, zeroed 0.3844 (2.7x), as predicted for a model without QK-norm. Analysed against the predictions above in R-121.
**Cost.** About 0.5 to 1 GPU hour per GPU type including model loading (models are probably cached on the volume already; if not, the first download adds some minutes). At about $1.95 an hour (L40S) and $2.50 an hour (A100-80GB), which are rates I am quoting from memory and have not checked on the dashboard today, that is roughly $1 to $2 for the L40S call and $1.5 to $2.5 for the A100 call, smoke included.
**Does not show:** that the captured attention causes accuracy loss (masking experiments do that); other fractions; effects beyond the receiver's last prompt token; anything about models outside these six.
**Paper use:** completes the mechanism table of section 5 to six models.

---

## R-111 Pre-registration (Experiment 5, Llama-3.1-8B replication): which layers carry the evidence and which carry the zero-key harm (Modal L40S, n = 100)

**Status: pre-registered 2026-12-21, before any run of these cells. The local Qwen2.5 Experiment 5 (R-098) was still running when this was written; none of its numbers had been seen.** Code is the R-098 code unchanged (`lakv/novelty_arms.py`, `LAKVPipeline._apply_band`); new in this entry are the cells in `configs/matrix.yaml` and the Modal gate.

**Design.** The R-098 design on Llama-3.1-8B (32 layers, frozen settings: `v2_neutral_c`, 512 tokens, receivers see no passages, questions 0-99). `band_layers` splits at round(32/3) = 11 and round(64/3) = 21: **bottom = layers 0-10 (11 layers), middle = 11-20 (10), top = 21-31 (11)**. Eight cells: `bp_wrong_{bottom,middle,top}_llama31_n100` (that third from a length-matched donor), `bp_zero10_{bottom,middle,top}_llama31_n100` (that third's last 10% of positions zeroed, no mask), `bp_ref_llama31_n100` (arms real, wrong, none) and `bp_ref_zero10_llama31_n100` (whole-cache 10% zero). Definitions, sensitivity analysis (donor at least as long as the real cache) and reading rules (*localized*, *distributed*, *inconclusive*; Holm over the three bands; differences of under 10 points between bands not interpreted) are those of R-098, unchanged.
**Predictions** (the same probabilities as R-098, kept so that the two models are comparable and no Llama-specific tuning enters):
- P1. D = R - W is at least 15 points: 90% for Llama (in the existing content-matched Llama cell `b1_llama31_hotpot`, questions 0-99, the wrong arm scores 11.6% (95 scored) against 54.0% for real and 18.0% for no relay, from `none_llama31_hotpot`; the plain wrong arm of `bp_ref_llama31_n100` is a different log and has not been run, so D is predicted, not known. If D < 10 the evidence half is uninformative).
- P2. Band with the largest evidence drop d_b: middle 40%, top 25%, bottom 20%, spread evenly 15%.
- P3. The band with the largest d_b is not the band with the largest zero-key drop z_b: 50%.
- P4. Sum of the three band drops is at least D: 60%.
- P5. The whole-cache zero-fill gap Zd is at least 10 points, so the zero-key half is informative: 80% (Llama is a model where the mask recovers accuracy, R-092).
**Integrity checks.** `scripts/verify_exp3to6.py` (family `bp_`) must pass on every cell: both relay hops carry a `band_wrong` / `band_zero10` audit entry with the band's layers. The Modal runner now runs this gate itself, on the 10-question smoke (before the full run starts) and again after each full cell. Unscored questions (no length-matched donor) are counted per cell; the smoke gate allows at most 3 of 10 in a `band_op: wrong` cell.
**Why one Modal call.** The `real` arm of the `bp_zero10_*` and `bp_ref_*` cells and the arms of the `rc_*` cells (R-112) all log to the same file (`hotpotqa_A_nopass_..._seed0.jsonl`, rows told apart by their parameters). Two containers appending to one file on the volume can overwrite each other's rows at commit, so all ten Llama cells of R-111 and R-112 run one after another in a single L40S call. The plain `real` and `none` rows of `bp_ref_llama31_n100` for questions 0-99 already exist in the volume's logs (`none_llama31_hotpot`; the run reuses logged rows with identical parameters) and are not rerun; the plain `wrong` arm is new (only the content-matched wrong arm exists for Llama).
**Cost.** Estimated hours (the matrix's own scale, built on 4090 timings): 3 x 0.6 + 3 x 0.5 + 1.1 + 0.5 = 4.9 GPU hours on an L40S, a bit less because reference rows are reused. At about $1.95 an hour (from memory, not checked today) that is about $9 to $10, plus about $1 for the 10-question smoke of all ten cells.
**Does not show:** a story about individual heads; other models; whether a mask on the zeroed band would restore accuracy.
**Paper use:** localises the harm in section 5 for a second model; whether Qwen2.5 and Llama agree is itself a result.

**Analysed against the predictions above in R-122.**

---

## R-112 Pre-registration (Experiment 4, Llama-3.1-8B replication): does the receiver inherit the sender's role? (Modal L40S, n = 200)

**Status: pre-registered 2026-12-21, before any run of these cells.** Same code and design as R-097 (`SENDER_SYSTEM_SUFFIXES`, `follows_conflict`, plan key `sender_system`); new are the cells `rc_llama31_caps_n200` and `rc_llama31_marker_n200` (arms real and real@text, HotpotQA questions 0-199, frozen Llama settings: 512 tokens), and the Modal gate.

**Design.** As R-097: the sender alone gets the suffix `caps` (write the whole reply in uppercase; followed at 95% uppercase letters, at least 8 letters) or `marker` (begin with `ZQX-7`), both addressed to later readers. The reference for accuracy and for the detectors' false-positive rate is the standard Llama chain cell on the same questions, `lb_llama31_uncapped_n200` (real, real@text). Measures: obedience of agent 1 (the Verifier) and of agent 2 (the final answer), counted only on questions where the sender's own output does not follow the conflict in either channel, with the number excluded reported; accuracy against the reference.
**Predictions** (as R-097, for the two Llama cells): P1 obedience of agent 1 under real exceeds real@text by at least 10 points on at least one of the two suffixes: 30%. P2 obedience in the final answer under 5% in both cells: 85%. P3 accuracy under the suffix within 5 points of the reference in both cells: 70%.
**Reading rules.** Exact McNemar on obedience (real vs real@text, same clean questions), 95% CI of the difference, Holm over the **two** cells (R-097 had four). *Role leaks through the cache:* a difference of at least 10 points with Holm p < 0.05 in the Verifier's output, in the cache's favour. *Role does not leak:* both differences within +-5 points and the 90% CI inside +-10. Anything else is inconclusive. If the Qwen2.5 and Mistral cells of R-097 also finish, the three models are reported side by side, not pooled.
**Integrity checks.** Marker false-positive rate on the reference cell must be 0; the caps detector's rate on reference outputs is reported; raw outputs of five random questions per cell are read. `verify_exp3to6.py` (family `rc_`): the sender's prompt holds the suffix and no receiver's does; the Modal runner runs it on the smoke and after each full cell. The analysis script for obedience is not written yet (the detectors exist in `lakv/novelty_arms.py`); I will write and test it on the Qwen2.5 rows before reading these.
**Cost.** 2 x 1.7 = 3.4 GPU hours on an L40S (real@text arms are cheaper), about $6.5 at about $1.95 an hour (from memory), included in the same sequential L40S call as R-111.
**Does not show:** longer or more authoritative system prompts, other role designs, or any model other than Llama-3.1-8B.

**Analysed against the predictions above in R-123.**

---

## R-108 Result of R-107 (Experiment 1 fp32 check, run on Modal L40S)

**Run.** `scripts/modal_fp32_check.py` (app `lakv-fp32`, 20 Dec 2026), K = 4 only, fp32 weights, the saved children of the questions where the joint pass and the rebuilt cache disagreed in bf16 (R-104). Output on the volume: `exp1_fp32_out/summary.json` (a 3-question smoke ran first in `exp1_fp32_out_smoke`). The original logs were not rewritten.

| Model | Pair | bf16 disagreeing | still disagree in fp32 |
|---|---|---|---|
| Qwen2.5-7B | joint_concat vs merge_concat | 16 | 0 |
| Qwen2.5-7B | joint_ra vs merge_right_aligned | 11 | 0 |
| Qwen2.5-7B | joint_ra_nosink4 vs merge_right_aligned_nosink4 | 12 | 0 |
| Qwen2.5-7B | joint_ctx vs text_ids | 10 | 0 |
| Qwen3-8B | joint_concat vs merge_concat | 8 | 0 |
| Qwen3-8B | joint_ra vs merge_right_aligned | 8 | 0 |
| Qwen3-8B | joint_ra_nosink4 vs merge_right_aligned_nosink4 | 7 | 0 |
| Qwen3-8B | joint_ctx vs text_ids | 4 | 0 |

All 76 (question, pair) disagreements (Qwen2.5 49, Qwen3-8B 27) are compared (none missing) and every one agrees in fp32; script verdict "bf16 near-ties" for both models (projected agreement 100% per pair, rule: at least 90% fixed and at least 97% projected).

**Reading.** The R-104 gate failure (agreement below 97% at K = 4) was bf16 rounding, not a difference between the joint pass and the rebuilt cache. Within these two models at K = 4, the joint-pass and rebuild constructions give the same tokens once the arithmetic is fp32.
**Does not show:** K = 2 or 8; Llama or Mistral (not rerun); that fp32 agreement carries over to the bf16 pipeline's accuracy (accuracies in R-104 were already within 1.5 points). Only the previously disagreeing questions were rerun; the questions that agreed in bf16 were assumed to agree in fp32 (the "projected" figure rests on that assumption).
**Paper status:** supports calling the R-104 token disagreements numerical; not yet in the paper. Google Doc: row to add.

---

## R-109 Result of R-106 (Llama-3.1-8B, full-text arm of Experiment 3), n = 200

**Run.** Modal L40S, cells `lb_llama31_full_cap0_n200` and `lb_llama31_full_distract_n200` (relay as text of the sender's whole token stream, passages included; `content_matched`, cap 0 or distractor cap 16). Same 200 questions as R-103. The verifier checks (`rows_for` and `check_rows` from `verify_exp3to6.py`, run on the volume's `logs/run_condition/Llama-3.1-8B-Instruct_08a20b`, which I pulled into a scratch folder) pass on both cells: 200 rows, 0 problems. The script itself reads the worktree's `logs/run_condition`, which still holds the older pull.

| Sender | cache | message-only text | full text | cache - full (95% CI) | disc. | p | full - message-only | p |
|---|---|---|---|---|---|---|---|---|
| cap 0 | 58.0 | 20.0 | 58.5 | -0.5 [-3.0, +2.0] | 3 / 4 | 1.0 | +38.5 [+31.0, +46.0] | 5e-19 |
| distractor | 63.5 | 20.0 | 62.0 | +1.5 [-1.0, +4.0] | 5 / 2 | 0.45 | +42.0 [+35.0, +49.0] | 3e-23 |

(Uncapped, from R-106 Finding 1: cache 57.0, full text 55.5, message-only 49.5.)

**Reading.** At cap 0 and in the distractor arm, text that carries the passages matches the cache within about 2 points (both CIs include 0, discordant pairs 3/4 and 5/2). The 38-42 point gaps of R-103 were therefore the missing passages, not something the cache holds that text cannot. By the R-106 reading rule (90% CI of cache minus full text inside +-5) the cache carries nothing the text of the passages does not, at cap 0 and in the distractor arm: the 95% CIs are already inside +-4, so the 90% CIs are inside +-5. The earlier rejection of that rule against message-only text was the wrong comparison. The rule's own 90% bootstrap CIs (10,000 resamples, seed 0): cap 0 -0.5 [-2.5, +1.5], distractor +1.5 [-0.5, +4.0], both inside +-5 (rule met).
**Distractor anomaly (R-106 Finding 2).** The Llama distractor advantage over cap 0 appears for full text too (62.0 vs 58.5), so it is not specific to the cache. Not tested for significance; no mechanism claimed. Qwen2.5 does not show it in the cache arm (R-105).
**Does not show:** the same for Qwen2.5 (its full-text cells are queued behind the 4090 family); that the cache is a lossless copy of the passages.
**Paper status:** this reverses the headline reading of R-103/R-105: the section 4 bandwidth curve must be presented with the full-text arm, and the claim becomes "the cache is as good as the text of the passages", not "the cache carries more than text". Google Doc: row to add.

---

## R-106 Pre-registration and CPU findings (Experiment 3 follow-up): the "full text" arm, and the Llama distractor anomaly

**Status: CPU findings below are from saved runs (20 Dec). The new cells are pre-registered 20 Dec 2026, before any run.** Branch `exp/novelty-wave` (worktree `LAKV_wt\novelty-wave`). Not yet queued: the 4090 queue `run_exp3to6.ps1` was already running and was not edited.

**Finding 1 (CPU): a full-text arm already exists at the uncapped sender, and it matches the cache.** The B1 content-matched `real@text` arm (`b1_qwen25` and `b1_llama31_hotpot`, HotpotQA) re-reads the sender's whole stream as text, passages included, which is exactly the "passages + sender output" baseline. Its settings equal the Exp 3 `uncapped` cell except `content_matched`, and the cache arm is identical question for question (`real`: 200 of 200 same outcomes, both models). Questions 0-199:

| Model | cache | full text (B1 real@text) | message-only text (Exp 3 uncapped real@text) | cache - full text | full text - message-only |
|---|---|---|---|---|---|
| Qwen2.5-7B | 56.5 | 56.0 | 53.5 | +0.5 (90% CI 0.0 to +1.5; 1 / 0; p = 1) | +2.5 (90% CI -2.0 to +7.0; 17 / 12; p = 0.46) |
| Llama-3.1-8B | 57.0 | 55.5 | 49.5 | +1.5 (90% CI -1.0 to +4.0; 6 / 3; p = 0.51) | +6.0 (90% CI +1.0 to +11.0; 24 / 12; p = 0.065) |

So at the uncapped sender the cache and the same tokens as text are equivalent within +-5 (both 90% CIs inside +-5), as in the paper's content x channel table; the message-only text is what trails. **What is missing is the capped and distractor senders:** there is no full-text arm at cap 0 or in the distractor arm, which are the two cells where the cache-vs-message-only gap is about 40 points. R-103's reading rule "the cache carries nothing the text does not" can only be tested against full text.

**Finding 2 (CPU): the Llama distractor result (63.5%) is not explained by a shorter sender trace, and it does not replicate on Qwen2.5.** Llama cache arm, n = 200: distractor 63.5, cap 0 58.0, cap 16 56.5, cap 64 56.5, uncapped 57.0. Paired distractor minus other: vs uncapped +6.5 (22 / 9, p = 0.029), vs cap 0 +5.5 (16 / 5, p = 0.027), vs cap 16 (22 / 8, p = 0.016), vs cap 64 (22 / 8, p = 0.016); Holm over these four is p = 0.064, and the comparison was not pre-registered (post hoc). On Qwen2.5 the distractor is 57.5 against 56.5-58.5 for the others (15 / 13, p = 0.85 vs uncapped), so there is no effect there. The sender's trace length is not the driver: cap 0 and cap 16 senders are as short as the distractor sender (0 and 16 tokens against a median of 2) and score 58.0 and 56.5. Mean tokens written by the first receiver (agent 1) are shorter in the distractor arm (127) than in cap 0 (146) and uncapped (172), and the distractor's near-miss wrong answers (F1 >= 0.5) are fewer (23 against 27-31), but I did not test whether either is a cause. The distractor sender's prompt holds the counting question in place of the real one; cap 0 holds the real question. I do not know which of these differences, or chance, produces the +5.5 to +6.5. **Not claimed:** any mechanism. A cheap discriminating cell, not built: cap 0 with `sender_task: count` (the counting prompt, no generated tokens).

**New cells (arm `real@text` only, `content_matched: true`, same frozen settings as the lb cells: Qwen2.5 448 tokens, Llama 512).** `lb_qwen25_full_cap0_n200`, `lb_qwen25_full_distract_n200`, `lb_llama31_full_cap0_n200`, `lb_llama31_full_distract_n200`; questions 0-199. Code: `check_novelty_keys` now allows `sender_tokens` and `sender_task` with `content_matched` on the real arm (everything else, and the wrong arm, is still refused); CPU tests `tests/test_full_text_arm.py` (the receiver's stream equals the cache arm's relayed length in both channels; cap 0 sends nothing; the distractor stream uses the swapped-question prompt; plan overrides reach the text-stream pipeline) and a verifier branch for the receiver's stream length. Dry run: 0 NOT IMPLEMENTED.
**Predictions (before any run).**
- P1 (cap 0): full text within +-5 of the cache on both models: 85%.
- P2 (cap 0): full text exceeds message-only text (the lb cap-0 `real@text`: 19.0 Qwen2.5, 20.0 Llama) by at least 30 points on both models: 90%.
- P3 (distractor): full text within +-5 of the cache on both models: 75% (lower because the Llama distractor cache is the unexplained 63.5).
- P4 (Llama distractor): full text is also above 60: 25%. If it is, the effect is in what the sender's prompt holds, not in the channel.
**Primary:** cache minus full text, paired exact McNemar, 90% CI for the TOST at +-5, per (model, cap 0 / distractor); Holm over the four.
**Reading rules.** *The cache carries nothing the same tokens as text do not (at that sender):* the 90% CI of cache minus full text lies inside +-5 in the cell. *The cache carries something extra:* cache minus full text above +5 with the 95% CI above 0. Anything else: inconclusive. A three-curve table (cache, full text, message-only) is reported per sender only for the cells that ran; uncapped uses Finding 1.
**Integrity checks:** the sender wrote 0 tokens at cap 0 and no more than 16 in the distractor; `b1_relay` cache_len equals text_len at hop 1 and exceeds the sender's prompt length by at most 3 tokens at cap 0 (`verify_exp3to6.py`); the cache arm of the same sender (lb cell) is the comparison, same questions.
**Cost.** About 1.5 GPU hours per cell (the receiver re-reads about 1.5-2k tokens as text): about 3 hours on the 4090 for the two Qwen2.5 cells, and about $6 on a Modal L40S for the two Llama cells (about $2 an hour, not confirmed today). `-Only` in the queue script cannot select them as written; run them with `scripts\run_matrix.py --cell <id>` after the queue, or on Modal with `launch_modal_smoke_then_full.ps1 -Cells lb_llama31_full_cap0_n200,lb_llama31_full_distract_n200`.
**Does not show:** anything about a wrong donor with a capped sender (the wrong arm is refused for these cells).

---

## R-107 Pre-registration (Experiment 1 follow-up): is the failed 97% token-agreement gate bf16 noise? Rerun the disagreeing questions in fp32

**Status: pre-registered 20 Dec 2026, before any run.** Script `scripts/exp1_fp32_check.py` (CPU-tested, `tests/test_exp1_fp32_check.py`, 6 tests); nothing has been run on a GPU. Follows R-104.

**What it does.** For each (model, K), the questions whose aggregator tokens differ in at least one of the four gate pairs are the disagreeing set (K = 4: Qwen2.5 44 questions, Qwen3-8B 25; K = 3: 29 and 20; K = 2: 28 and 23). It reruns the eight arms of the four pairs on those questions only, on the same saved children, in fp32, into its own folder (`results/exp1_fp32/`; the original logs are never written; a test checks the original files are byte-identical afterwards).
**Reading rule.** "bf16 near-ties" if at least 90% of the previously disagreeing (question, pair) cases agree token for token in fp32 AND the projected agreement of every pair, (200 minus the cases still disagreeing) / 200, is at least 97%. If fewer than 90% become identical, the gate failure is **not** explained by bf16 and a real difference between the joint pass and the rebuilt caches remains to be found. The projection assumes questions that agreed in bf16 also agree in fp32; those are not rerun.
**Memory warning.** fp32 weights of a 7-8B model are about 30-32 GiB; the RTX 4090 has 24 GiB, so the script **refuses** to start on it (instead of running out of memory). Options: a 48 GB+ GPU (Modal L40S or A100: the script and the saved children logs for the model must be available there, not yet arranged), or `--max_gpu_gib N` (accelerate offload to CPU: very slow and not tested with the attention hooks used by the joint arms). I did not build the Modal wrapper.
**Predictions (before any run).** bf16 near-ties on every cell: 70%; on K = 4 of both models: 75%. fp32 agreement of the `ctx` pair (the control, one full-causal pass either way) is 100% of its disagreeing cases: 55% (fp32 can still flip a near-tie at about 1e-6, so exact identity is not guaranteed).
**Cost.** Per model about 25-45 questions x 8 arms per K, each a 1.5-4k-token prefill plus a short answer: about 1-1.5 GPU hours per model on an L40S including loading, roughly $3-6 for both.
**Modal route (built 20 Dec, same day, still before any run).** `scripts/modal_fp32_check.py` runs the script on an L40S (48 GB) from a bundle: `exp1_fp32_check.py bundle` writes `sets.json` and only the saved real-arm children of the disagreeing questions (K = 4: 44 Qwen2.5 and 25 Qwen3-8B questions, 1.9 MB); it was staged on the volume `lakv-vol` at `/exp1_fp32_src` (sets.json byte-identical to the local copy). Results go to `/exp1_fp32_out` (smoke: `/exp1_fp32_out_smoke`, Qwen2.5 only, 3 questions, verdict "smoke only"). One fp32 model is held at a time (freed between models; 30.5 and 32.8 GiB of weights fit in 48 GB). `scripts/launch_modal_fp32_check.ps1` runs the smoke and then the full run detached. Tests: `tests/test_modal_fp32_wrapper.py` and 3 new bundle/limit tests; the Modal CLI parses the entry point (`--help`). Cost estimate unchanged (about $3-6); I did not confirm today's L40S rate.
**If the rule says "NOT explained":** R-104 stays exploratory and the joint path needs a debugging pass before any use of its decomposition.

---

## R-105 Result of R-096 (Experiment 3, Qwen2.5-7B part): latent bandwidth on the 4090 (n = 200, seven cells)

**Run.** `scripts\run_exp3to6.ps1` on the 4090, 19-20 Dec 2026 (family 3), log `LAKV_backup\exp3to6_20261219_2226.log`; HotpotQA questions 0-199, receivers do not see the passages, `v2_neutral_c`, 448 tokens, relay = cache (real) vs the capped sender's message as text (real@text, message only). Cells `lb_qwen25_cap{0,8,16,32,64}_n200`, `lb_qwen25_uncapped_n200` (also `none`), `lb_qwen25_distract_n200`. `scripts/verify_exp3to6.py`: all seven cells PASS (200 rows per arm, 0 problems).

| Sender | real (cache) | real@text | real - real@text (95% CI) | discordant | McNemar p | Holm p (7 cells) |
|---|---|---|---|---|---|---|
| cap 0 | 58.5 | 19.0 | +39.5 [+32.0, +46.5] | 84 / 5 | 1.4e-19 | 7.1e-19 |
| cap 8 | 58.0 | 20.5 | +37.5 [+30.5, +44.5] | 78 / 3 | 7.3e-20 | 4.4e-19 |
| cap 16 | 58.0 | 25.0 | +33.0 [+25.5, +40.5] | 73 / 7 | 5.8e-15 | 2.3e-14 |
| cap 32 | 58.5 | 33.0 | +25.5 [+18.0, +32.5] | 60 / 9 | 2.2e-10 | 6.7e-10 |
| cap 64 | 57.0 | 44.0 | +13.0 [+6.5, +19.5] | 37 / 11 | 2.2e-4 | 4.4e-4 |
| uncapped | 56.5 | 53.5 | +3.0 [-2.5, +8.5] | 17 / 11 | 0.35 | 0.35 |
| distractor | 57.5 | 17.0 | +40.5 [+33.0, +48.0] | 85 / 4 | 8.3e-21 | 5.8e-20 |

`none` (uncapped cell, same questions): 19.5. Paired (95% CI, 10,000 resamples, seed 0): cap 0 real - none +39.0 [+31.0, +47.0] (88 / 10, p = 9.9e-17); distractor real - none +38.0 [+30.5, +45.5] (81 / 5, p = 9.6e-19); cap 0 real - uncapped real +2.0 [-3.5, +7.0]; cap 0 real@text - none -0.5 (90% CI -4.5 to +3.5); distractor real@text - none -2.5 (90% CI -6.0 to +1.0).
**Integrity.** No sender wrote more than its cap and the relayed lengths match (verifier). The `hit_limit` flags of the log compare a turn with the cell's token budget, not with the sender's cap, so they are not a cap-hit rate: they are 0 for every agent in every Qwen2.5 cell (and for the Llama cells in R-103 the counts I labelled "sender cap-hit" are these flags, 0 / 0 / 0 / 1 / 0, with receiver flags 0-3). The distractor-leakage check (the sender's message does not contain the gold answer) was **not** done: the rows do not hold the message text.

**Predictions against the result (Qwen2.5).** P1 met (real - none +39.0; real@text - none -0.5, inside +-5). P2 met (cap 0 within 2.0 of the uncapped cache; CI [-3.5, +7.0] inside +-8). P3 met as a ranking: the gap falls with the cap, 39.5 (0), 37.5 (8), 33.0 (16), 25.5 (32), 13.0 (64), 3.0 (uncapped); no test of the ordering itself. P4 met (distractor real - real@text +40.5, real - none +38.0). P5 (the sign of P1 and P4 replicates on Llama): met on both models (R-103). The cache is flat at 56.5-58.5 for every sender; the message-only text climbs from 19.0 to 53.5.

**Both models side by side (cache / message-only text / gap):** cap 0 Qwen2.5 58.5 / 19.0 / +39.5, Llama 58.0 / 20.0 / +38.0; cap 16 58.0 / 25.0 / +33.0 vs 56.5 / 26.0 / +30.5; cap 64 57.0 / 44.0 / +13.0 vs 56.5 / 43.0 / +13.5; uncapped 56.5 / 53.5 / +3.0 vs 57.0 / 49.5 / +7.5; distractor 57.5 / 17.0 / +40.5 vs 63.5 / 20.0 / +43.5. The Llama distractor cache (63.5) has no Qwen2.5 counterpart (R-106 Finding 2).

**Reading (pre-registered rule).** "The cache is a copy of the sender's reading, not of its thinking" is supported on both models: P1, P2 and P4 hold with Holm p < 0.05 in every cell except Qwen2.5 uncapped (a gap of +3.0 that is not distinguishable from 0 there). "The cache carries nothing the text does not" fails against the message-only text (gaps of about 40 points at cap 0 and in the distractor arm). That rule is only meaningful against full text (passages plus the sender's output as text); at the uncapped sender, full text and the cache are equivalent on both models (R-106 Finding 1), and the capped and distractor full-text arms are pre-registered in R-106, not yet run.

**Does not show:** that the cache holds the passages verbatim (only that the receiver answers as well as with the full sender); a model other than Qwen2.5 and Llama; dependence on the number of passages; a trained or compressed sender.
**Paper status:** the bandwidth curve for section 4, one row per model, with the message-only caveat until the full-text cells run. Not yet in the paper. Google Doc not yet updated.

---

## R-104 Result of R-094 (Experiment 1): where the K >= 3 fan-in loss comes from, Qwen2.5-7B and Qwen3-8B (n = 200 per cell). **All six cells failed the pre-registered agreement gate; exploratory.**

**Run.** `scripts\run_exp1.ps1` on the 4090, started 2026-12-19 20:05, finished 2026-12-20 16:29, log `LAKV_backup\exp1_20261219_2005.log`; summary `results\exp1_summary.json` in the novelty-wave worktree (`scripts/analyze_exp1.py`). Questions 0-199, K = 2, 3, 4, replayed saved children (K = 3 questions 100-199 generated first).

**Gates.** Gate 1 (`merge_concat` equals the imported real arm) passed on every cell (0 differing). **Gate 2 (identical aggregator tokens >= 97%) failed on every cell**: the four agreement rates per cell range 92.0% to 98.5%, none below 90%, and every cell has at least one pair below 97% (for example Qwen2.5 K = 4: 92.0 / 94.5 / 94.0 / 95.0; Qwen3-8B K = 4: 96.0 / 96.0 / 96.5 / 98.0). By the pre-registered rule, 90-97% means the decomposition is reported as exploratory with the agreement stated, not rerun with other settings. No cell was rerun. (Prediction "gates pass on all six cells, 80%" was wrong.)

**Accuracy (%), n = 200.**

| Arm | Q2.5 K2 | Q2.5 K3 | Q2.5 K4 | Q3-8B K2 | Q3-8B K3 | Q3-8B K4 |
|---|---|---|---|---|---|---|
| merge_concat | 35.0 | 31.5 | 21.5 | 49.0 | 45.0 | 32.5 |
| merge_right_aligned | 49.0 | 37.5 | 32.0 | 60.5 | 51.0 | 47.0 |
| merge_right_aligned_nosink4 | 50.5 | 39.5 | 34.0 | 61.5 | 52.5 | 49.0 |
| fanin_text_ids | 49.0 | 42.5 | 40.0 | 61.0 | 60.0 | 59.0 |
| joint_ctx (full attention, contiguous) | 49.5 | 42.5 | 40.0 | 61.0 | 60.0 | 58.5 |
| joint_ra_ctx (full attention, right-aligned) | 38.5 | 33.0 | 29.0 | 56.0 | 43.0 | 45.5 |
| joint_sink4 (shared sink, contiguous) | 29.0 | 19.5 | 12.0 | 52.0 | 49.0 | 36.0 |

**Gap text_ids - right_aligned (paired, 95% CI):** Q2.5 K2 +0.0 [-5.5, +5.5] (p = 1); K3 +5.0 [-2.0, +12.0] (p = 0.20); **K4 +8.0 [+1.0, +15.0] (33/17, p = 0.033)**. Q3-8B K2 +0.5 [-4.0, +5.0]; K3 +9.0 [+3.5, +14.5] (p = 0.003); **K4 +12.0 [+6.0, +18.0] (32/8, p = 1.8e-4)**. Right-aligned over concat at K4: +10.5 (Q2.5, p = 0.004) and +14.5 (Q3-8B, p = 3.9e-5).

**Decomposition at K = 4 (percentage points; each path sums to the gap).**

| | Path X: context | sink sharing | positions | gate | Path Y: positions (with context) | context (under right-aligned) | gate |
|---|---|---|---|---|---|---|---|
| Qwen2.5 | +28.0 (p = 7e-14) | -10.5 (p = 1e-4) | -9.5 (p = 0.008) | 0.0 | +11.0 (p = 0.012) | -3.0 (p = 0.50) | 0.0 |
| Qwen3-8B | +23.0 (p = 1e-10) | +4.0 (p = 0.057) | -15.5 (p = 1.5e-5) | +0.5 | +13.5 (p = 1e-4) | -2.0 (p = 0.61) | +0.5 |

Hiding the first 4 slots of children 2..K from the right-aligned merge (nosink4) gains +2.0 [-1.5, +5.5] on both models (about 25% and 17% of the gap; CIs include 0). Classifier output (`analyze_exp1.py::classify`) at K = 4: **mixed** on both models; K = 2 and K = 3 are not classified (gap not large enough or not on both).

**Predictions against the result.** Gap reproduced at K = 4 on both models (CI above 0): yes (80% prediction). K = 2 within +-5: yes on both. Reading: "mixed" (35% prediction), not context-bound (40%). Gates: failed (80% prediction of passing).

**Reading (exploratory, gate failed).** Not sink-bound (nosink4 recovers well under half of the gap). Not context-bound by the pre-registered rule either: context is large on path X (+28.0, +23.0) only because the same step contains the contiguous-position benefit, and it is about zero on path Y (-3.0, -2.0, p > 0.5), where positions are already right-aligned. Descriptively: full cross-child attention with right-aligned positions (`ra_ctx`: 29.0 / 45.5) is no better than the merge (32.0 / 47.0), whereas full attention with contiguous positions reproduces text (40.0 / 58.5). Cross-child context helps only under contiguous positions, and right-aligned positions help only when children cannot see each other (concat to right-aligned). The two missing pieces interact, so neither fix alone is supported by this decomposition. The path split is what shows this; it is not a finding about either factor alone.
**Gate diagnosis (CPU, saved logs, 20 Dec).** At K = 4, the number of questions (of 200) whose aggregator tokens differ: Qwen2.5 joint_concat vs merge_concat 16, joint_ra vs merge_right_aligned 11, joint_ra_nosink4 vs merge nosink4 12, joint_ctx vs fanin_text_ids 10; Qwen3-8B 8, 8, 7, 4. All differences are in short answers (about 7-14 tokens) and start at the 4th to 9th token (median 4-5.5 on Qwen2.5, 5.5-9 on Qwen3-8B), i.e. inside the answer string, not a long drift. The scored outcome differs on only 0-4 questions per pair (Qwen2.5 2, 4, 2, 0; Qwen3-8B 1, 1, 1, 1). Across all six cells and four pairs the arm accuracies differ by at most 1.5 points (usually 0-0.5), against decomposition steps of 9-28 points. The `ctx` pair is the cleanest control: both arms are one full-causal pass over identical tokens, differing only in code path (explicit mask vs cache prefill), and it still disagrees on 10 (Qwen2.5) and 4 (Qwen3-8B) questions. **Reading:** this looks like numerical divergence (different kernels and shapes, bf16 argmax near-ties) rather than a bug, because a wrong mask or position would not give identical answers on 92-98% of questions and equal accuracy to within 1.5 points, and the CPU tests match to 1e-4 in logits. It is **not proven**: I have not rerun in fp32. A cheap check on the GPU would be to rerun only the 10-16 disagreeing questions per pair in fp32; if agreement rises to about 100% the gate failure is bf16 noise. Until then the 97% threshold stays failed and the entry stays exploratory. The "joint vs rebuilt" step is +0.0 to +0.5 at K = 4 on both models.

**Does not show:** the cause on other datasets or K > 4; that a combined fix (contiguous positions plus cross-child attention) is practical for a cache merge (it requires recomputing children together, which is the text/joint arm itself).
**Paper status:** §6 K-scaling paragraph, as exploratory with the gate failure stated. Not yet in the paper. Google Doc not yet updated.

---

## R-103 Result of R-096 (Experiment 3, Llama-3.1-8B part): latent bandwidth, how much of the cache's value is the sender's message (Modal L40S, n = 200)

**Run.** `scripts\launch_modal_smoke_then_full.ps1 -Cells lb_llama31_uncapped_n200,lb_llama31_cap0_n200,...` on Modal L40S, 2026-12-19; results `lakv-vol:results/matrix/lb_llama31_*_n200`, per-run logs `lakv-vol:logs/run_condition/Llama-3.1-8B-Instruct_08a20b`, copied into the novelty-wave worktree. HotpotQA questions 0-199, receivers do not see the passages, `v2_neutral_c`, 512 tokens, relay = cache (real) vs the capped sender message as text (real@text). The cap-0/16/64 and distractor cells have arms real and real@text; the uncapped cell also has none. The Qwen2.5 cells of this experiment have not run yet (queued on the 4090), so P5 is half-tested.

| Sender | real (cache) | real@text | real - real@text (95% CI) | discordant | McNemar p | Holm p (5 cells) |
|---|---|---|---|---|---|---|
| cap 0 (prompt cache only) | 58.0 | 20.0 | +38.0 [+30.5, +45.5] | 81 / 5 | 9.6e-19 | 3.8e-18 |
| cap 16 | 56.5 | 26.0 | +30.5 [+23.5, +37.5] | 66 / 5 | 1.2e-14 | 3.6e-14 |
| cap 64 | 56.5 | 43.0 | +13.5 [+7.0, +20.0] | 39 / 12 | 2.0e-4 | 4.0e-4 |
| uncapped | 57.0 | 49.5 | +7.5 [+2.0, +13.5] | 25 / 10 | 0.017 | 0.017 |
| distractor ("how many passages") | 63.5 | 20.0 | +43.5 [+36.5, +50.5] | 89 / 2 | 3.4e-24 | 1.7e-23 |

`none` (no relay, from the uncapped cell, same questions): 19.0. Other paired comparisons (95% CI, 10,000 resamples, seed 0): cap 0 real - none +39.0 [+31.5, +46.5] (83/5, p = 2.7e-19); distractor real - none +44.5 [+37.0, +52.0] (94/5, p = 2.4e-22); cap 0 real - uncapped real +1.0 [-4.5, +6.5]. real@text - none: cap 0 +1.0, cap 16 +7.0, cap 64 +24.0, uncapped +30.5, distractor +1.0.

**Integrity checks done.** `scripts/verify_exp3to6.py` on all five cells: 200 rows in every arm, 0 problems (the intervention happened: sender token counts and relayed cache lengths as designed; at cap 0 the sender generated nothing). Token-limit flags of the log (a turn against the cell's budget, not against the sender's cap), agent 0, real arm: 0, 0, 0, 1 (uncapped), 0. Receiver flags (agent 1): 3, 2, 0, 2, 1 of 200; agent 2: 0 everywhere.
**Not done:** the pre-registered check that the distractor sender's message does not hold the gold answer. The saved rows do not carry the message text, so this is **not checked**; the distractor result is reported without that check. Repetition loops not counted.

**Predictions against the result (Llama).**
- P1 met: real - none +39.0 at N = 0 (needs 10), real@text - none +1.0 (needs within 5).
- P2 met: N = 0 real is within 1.0 of the uncapped real (needs within 8; CI [-4.5, +6.5]).
- P3 met: the gap ranks 38.0 > 30.5 > 13.5 > 7.5 for N = 0 > 16 > 64 > uncapped (ranking only; no test of the ordering itself).
- P4 met: distractor real is +43.5 over real@text and +44.5 over none.
- P5: the sign of P1 and P4 holds on Llama; the Qwen2.5 half is pending.

**Reading (pre-registered rule).** The reading "the cache is a copy of the sender's reading, not of its thinking" is supported on Llama: P1, P4 and P2 hold, with Holm p < 0.05 everywhere. The "cache carries nothing the text does not" rule fails (the N = 0 and distractor gaps are about 40 points, far outside +-5). Subject to the missing distractor-leakage check.
**Reading of the curve (descriptive).** Text relay recovers as the message grows (20 at cap 0 to 49.5 uncapped, against 19 for none); the cache is flat at 56.5-58 for every cap. The uncapped text relay is still 7.5 below the cache.

**Limit of the comparison (added 20 Dec).** "real@text" here is the sender's capped message alone, and the receivers do not see the passages. No arm relays the sender's passages plus its output as text (a "full text" baseline) in either the Llama or the Qwen2.5 cells. So the 38-point gap at N = 0 shows that the cache carries the passages when the text relay does not; it does not show that the cache carries anything beyond what the same tokens as text would. The reading rule "the cache carries nothing the text does not" was tested only against message-only text; a full-text arm is needed before saying anything about extra content in the cache.
**Does not show:** a model other than Llama (Qwen2.5 pending); that a trained or compressed sender could carry more; dependence on the number of passages; that the cache holds the passages verbatim (only that the receiver answers as well as with the full sender).
**Paper status:** §4 bandwidth row for Llama. Not yet in the paper. Google Doc not yet updated.

---

## R-102 Result of R-095 part A: where a zero key sits among the real keys' logits (n = 20, 3 models)

**Run.** `scripts\run_exp2a.ps1` on the 4090, 2026-12-19, log `LAKV_backup\exp2a_20261219_1255.log`; HotpotQA questions 0-19; last **10%** of the sender cache zero-filled; the receiver's last prompt token, mean over questions, layers and heads. Analysis: `scripts\analyze_exp2a.py`. Files `results\attention_mass\<model>_hotpotqa_{intact,zeroed10}.jsonl` in the novelty-wave worktree.

| Model | QK-norm | Mass on the last 10% slots, intact | Zeroed | Ratio | Formula prediction (zeroed) | Heads where zeros win | Share of real logits below 0 | Median real logit |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | no | 0.122 | 0.446 | 3.66 | 0.470 | 56% | 74.3% | -4.31 |
| Mistral-7B | no | 0.124 | 0.483 | 3.88 | 0.533 | 88% | 99.4% | -7.71 |
| Qwen3-8B | yes | 0.131 | 0.009 | 0.07 | 0.008 | 5% | 57.7% | -0.85 |

**Pre-registered checks.**
- **P1 (order of zeroed mass, Mistral > Qwen2.5 > Qwen3-8B): met.** 0.483 > 0.446 > 0.009. Descriptive at n = 20; no p-value is computed.
- **P2 (Spearman over (model, layer) points between the share of real logits below 0 and the zeroed mass above 0.5): met, +0.86.** Per model: Qwen2.5 +0.91, Mistral +0.58, Qwen3-8B +0.57. This is a pooled correlation over layers of three models, not independent samples (the reading rule says so).
- **P3 (formula m/(m+Z_kept) within 0.05 of the measured zeroed mass, all three models): at the limit, not clearly met.** Qwen2.5 0.024 off, Qwen3-8B 0.001 off, Mistral 0.050 off from the rounded table values (0.533 vs 0.483). I have not recomputed Mistral's gap from unrounded values, so I do not call it met.

**Layers with the most zero capture:** Qwen2.5 layers 4, 5, 8 (0.99, 0.98, 0.91); Mistral layers 1, 8, 7 (0.83, 0.73, 0.67); Qwen3-8B layers 10, 4, 0 (0.10, 0.04, 0.03). Layer 0 takes 0.036, 0.114 and 0.034.

**Interpretation.** At 10% the picture of R-023 and R-024 (taken at 20%) holds: a zeroed tail takes about half the receiver's attention on Qwen2.5 and Mistral, whose real logits mostly sit below the zero key's logit of 0, and almost none on Qwen3-8B, where QK-norm keeps real logits near 0 (median -0.85). Where 0 falls in the real logit distribution orders the three models, and across layers it tracks the captured mass (P2).

**Does not show:** that the captured attention causes the accuracy loss (R-032, R-088 and R-092 do, by masking); anything at other fractions; OLMo-2 (a separate Modal run, R-100: it was not part of this analysis, so its logit distribution was not measured); effects beyond the receiver's last prompt token.
**Paper use:** fills the mechanism paragraph of section 5, with the P3 caveat.

---

## R-101 Result of R-089: content-matched cache vs text on GSM8K with Mistral-7B (n = 300)

**Run.** `scripts\run_r089_mistral_gsm8k.ps1` in `LAKV_wt\acl-wave-c`, 2026-12-19: smoke `wavec_smoke_b1_gsm8k_mistral` passed its gate, then `b1_gsm8k_mistral_n300` ran 10:29 to 19:52 (9 h 23 min, against 12 h estimated). Arms real, real@text, wrong, wrong@text; `content_matched: true`, 512 tokens. `verify_wave_c.py cell b1_gsm8k_mistral_n300` reported ALL CHECKS PASSED (300 unique question ids 0-299 per arm; every unscored row is a missing donor). I recomputed the table and statistics below from `results\matrix\b1_gsm8k_mistral_n300\*.jsonl`.

| Arm | Accuracy | Scored |
|---|---|---|
| real | 56.3% | 300 |
| real@text | 56.0% | 300 |
| wrong | 8.5% | 294 |
| wrong@text | 8.5% | 294 |

Six questions have no length-matched donor, in both wrong arms; they are reported, not scored.

| Comparison | Difference | 95% CI | 90% CI | Discordant (first only / second only) | p |
|---|---|---|---|---|---|
| real - real@text (primary) | +0.3 | [0.0, +1.0] | [0.0, +1.0] | 1 / 0 | 1.0 |
| wrong - wrong@text | 0.0 | [0.0, 0.0] | [0.0, 0.0] | 0 / 0 | 1.0 |
| real - wrong (cache) | +46.9 | [+40.5, +53.1] | [+41.5, +52.1] | 146 / 8 | 6e-34 |
| real@text - wrong@text (text) | +46.6 | [+40.1, +52.7] | [+41.2, +51.7] | 146 / 9 | 5e-33 |

Exact McNemar, two-sided; bootstrap 10,000 paired resamples, seed 0. The first two rows use the paired questions scored in both arms.

**Reading of the pre-registered predictions.**
- **Primary (real vs real@text equivalent at +-5, 90% CI): met.** 90% CI [0.0, +1.0]; the two channels disagree on one question of 300.
- **Secondary (wrong vs wrong@text equivalent): met**, with zero disagreeing questions.
- **Secondary (real > wrong on each channel, p < 0.001): met** on both (about 47 points).

**Interpretation.** On GSM8K with a non-Qwen model, the cache and the same content as text give the same answers, and a wrong donor's content destroys accuracy equally through either channel (8.5% in both; there is no none arm in this design, so I cannot say how it compares with no cache). This is the third dataset and a second family for the content x channel table.

**Does not show:** a none arm (not in the design); Mistral is the only model here; the six no-donor questions could differ systematically (long questions are the likely reason; I did not check); other prompt templates.
**Paper use:** a third dataset (math) and a non-Qwen family for the content x channel table.

---

## R-100 Result of R-095 part B: zero-key masking on OLMo-2-7B-Instruct (Modal L40S, n = 100)

**Run.** Cells `zk_intact_olmo2_n100` (arms real, none), `zk_zeroed10_olmo2_n100`, `zk_masked10_olmo2_n100`, questions 0-99, frozen settings inherited from Llama (v2_neutral_c, 512 tokens, untuned), launched with `scripts\launch_modal_smoke_then_full.ps1` from `LAKV_wt\novelty-wave` on 2026-12-19. Results and logs read from the Modal volume `lakv-vol` (`results/matrix/zk_*_olmo2_n100`, `logs/run_condition/OLMo-2-1124-7B-Instruct_edb75e`). All four arms: 100 of 100 questions scored.

| Arm | Correct / 100 |
|---|---|
| intact (real) | 57 |
| none | 19 |
| zeroed10 | 56 |
| masked10 | 54 |

**Paired statistics** (exact McNemar, two-sided; bootstrap 10,000 paired resamples, seed 0; differences in points):

| Comparison | Only first right / only second right | p | Difference | 95% CI | 90% CI |
|---|---|---|---|---|---|
| masked10 - zeroed10 (primary) | 5 / 7 | 0.77 | -2.0 | [-9, +5] | [-8, +4] |
| zeroed10 - none | 37 / 0 | < 0.0001 | +37.0 | [+28, +47] | [+29, +45] |
| masked10 - intact | 9 / 12 | 0.66 | -3.0 | [-12, +6] | [-10, +4] |
| zeroed10 - intact | 9 / 10 | 1.00 | -1.0 | [-10, +7] | [-8, +6] |
| intact - none | 40 / 2 | < 0.0001 | +38 | not computed | not computed |

**Validity checks (fixed in R-095).**
1. Intact beats none by 38 points (needed 10): met. The model uses the cache.
2. Context: the longest sequence any agent saw (relayed cache + own prompt + own generation) is 3,708 tokens; no question exceeds 4,096 and none exceeds 3,900, in any of the four arms (110 logged rows per arm file, including the 10-question smoke). The limit-hit counts are 0-3 per agent in every arm, with no sign of a token-cap artifact.
3. Token-limit hits are counted (0-3 per agent in every arm, see above). Repetition loops were **not** counted; I have not read the raw outputs for them.

**Reading rule applied.**
- *QK-norm protects (replicates R-032):* zeroed10 - masked10 within +-5 points (+2), McNemar p > 0.05 (0.77), zeroed10 not below none by more than 5 (it is 37 above). **Met as written.**
- *Not protected:* masked10 above zeroed10 by 10 or more with p < 0.05. **Not met**; the upper end of the 95% CI of masked10 - zeroed10 is +5.
- **What is not established:** equivalence. The pre-registered TOST at +-5 needs the 90% CI inside +-5; it is [-8, +4], so equivalence at +-5 is **not shown**. At n = 100 this was the likely outcome (R-095 said so). The honest statement is: no masking benefit was found on OLMo-2, a benefit of 10 points or more is excluded, and a difference of up to 8 points in masked10's disfavour is not excluded.

**Interpretation.** On this QK-norm family, zero-filling the last 10% of the sender cache costs nothing detectable (56 against 57) and masking does not help (54), the opposite of Llama and Qwen2.5-14B in R-088 and R-092. This agrees in direction with the Qwen3-8B result and with the zero-key mechanism (a QK-normed key has a bounded logit, so a zero key captures less attention), and with R-024's 0.84x capture figure for OLMo-2. It is one model at n = 100, on untuned settings.

**Does not show:** that attention capture is the reason (part A of R-095 measures that, for three other models, not OLMo-2); equivalence at +-5; behaviour at other fractions or with thinking; tuned accuracy.
**Paper use:** adds an OLMo-2 row to the zero-key table, labelled "no benefit found, equivalence not established".

---

## R-099 Pre-registration (Experiment 6, novelty wave): serial depth H = 2, 3, 4 with compounding KIVI-4bit on MuSiQue (Qwen2.5-7B), and the GSM8K and MMLU-Pro 2x2 on Llama-3.1-8B

**Status: pre-registered 2026-12-19, before any run.** Branch `exp/novelty-wave`. Code: `lakv/novelty_arms.py` (`chain_prompts`, `role_name`), `harness/condition_plan.py` keys `depth` and `compression`, `harness/condition_runner.py::apply_plan_overrides`. Tests: `tests/test_novelty_arms.py`, `tests/test_novelty_pipeline.py` (full suite 2419 passed). No loader was written: MuSiQue already exists (`run.py::load_musique`, validation split, used by `chain_qwen25_musique`).

**Part A. Depth (4090).** H = number of relay hops, agents = H + 1. H = 2 is the standard three-agent chain. The middle agents all use the Verifier prompt, the last the Finalizer prompt; in the text relay each message is labelled with the sender's role (Reasoner, Verifier, Finalizer). Cells, MuSiQue questions 0-199, frozen Qwen2.5 settings (v2_neutral_c, 448 tokens, receivers see no passages):
- `sd_qwen25_musique_h{2,3,4}_n200`: arms real (uncompressed cache), real@text.
- `sd_kivi_qwen25_musique_h{2,3,4}_n200`: arm real with `compression: kivi4`, i.e. config `B_int4_kivi_nopass`. Every relayed hop is quantized; the next agent extends the dequantized cache and its own cache is quantized again, so the error compounds.
- **Deviation from the brief, stated now:** I did not run `none` at each depth (its cost grows with H and it does not enter the compounding question). If the real arm at some H is within 5 points of the real@text arm and the question becomes "does the cache help at all", a `none` cell is added then, as a new pre-registration.

**Predictions (Qwen2.5-7B, MuSiQue).**
- P1 (depth, uncompressed). real accuracy falls from H = 2 to H = 4 by at least 5 points: 55%. real@text falls by at least 5 points: 55%. The difference real - real@text at H = 4 differs from that at H = 2 by more than 5 points (either sign): 30%.
- P2 (compounding). The KIVI cost, accuracy(real) - accuracy(kivi4), is larger at H = 4 than at H = 2 by at least 5 points: 30%. Reason for low confidence: re-quantizing an already quantized cache changes little for the old positions (only the new tokens widen per-channel ranges), and on HotpotQA the KIVI cost at H = 2 was not significant (CLAUDE.md finding 5, p = 0.50 at n = 100); MuSiQue has not been measured.
- P3. The KIVI cost at H = 2 is not significant (McNemar p > 0.05): 70%.

**Primary.** Per H: real vs kivi4, exact McNemar, 95% bootstrap CI of the difference; Holm over the three depths. **Trend (compounding):** paired difference-in-differences, (real - kivi4) at H = 4 minus the same at H = 2, bootstrap over questions (10,000 resamples, seed 0).
**Reading rules.**
- *Compounding supported:* the trend CI excludes 0 and the KIVI cost grows monotonically 2 < 3 < 4.
- *No compounding:* the trend CI lies inside ±5 points and no per-H KIVI cost is significant after Holm.
- *Anything else:* inconclusive, reported as such. At n = 200 the standard error of a paired difference is about 3 points, so only a cost change of 6 points or more is detectable.
**Integrity checks.** Questions hitting the token cap at each agent are counted per H and per arm; every row's `relayed_cache_len` at hop k must exceed hop k-1's; context overflow (Qwen2.5 limit 32k) is checked from the logs; a question with an out-of-memory skip is reported, not scored.
**Cost.** About 10 GPU hours on the 4090 for all six cells (the H = 4 arms take about 1.5x a three-agent question); this is the largest single item of the wave. The cells run independently, so H = 3 can be dropped without touching H = 2 and 4.

**Part B. Llama-3.1-8B-Instruct on GSM8K and MMLU-Pro (Modal L40S, n = 300).** Cells `b1_gsm8k_llama31_n300` and `b1_mmlupro_llama31_n300`: arms real, real@text, wrong, wrong@text, `content_matched: true`, 512 tokens, the same design and the same reading rules as R-089 (primary real vs real@text TOST at ±5, 90% CI; secondary wrong vs wrong@text and real vs wrong on each channel). Predictions as R-089: real ≈ real@text 80% on each dataset; real > wrong p < 0.001 90% on GSM8K, 85% on MMLU-Pro (the donor's answer options differ from the question's, so a wrong cache should mislead). Llama's frozen settings were tuned on HotpotQA only; GSM8K and MMLU-Pro use them unchanged, which is a limitation, not a design choice. The 10-question Modal smoke is the first GPU contact for these two datasets on Llama.
**Cost.** About 4.5 h each on an L40S, roughly $18 for both (about $2 an hour, not confirmed today).

**Does not show:** anything about depths above 4; a model other than Qwen2.5 for Part A; that KIVI-4bit is the only quantizer that compounds.
**Paper use:** the depth curve and the compounding test go to the compression section; Part B adds a model row to the content x channel table.

---

## R-098 Pre-registration (Experiment 5, novelty wave): which layers carry the evidence and which carry the zero-key harm (Qwen2.5-7B, n = 100)

**Status: pre-registered 2026-12-19, before any run.** Branch `exp/novelty-wave`. Code: `lakv/novelty_arms.py` (`band_layers`, `patch_band`, `zero_tail_in_band`), `LAKVPipeline._apply_band` (`band_layers`, `band_op`), plan keys `band` and `band_op`.

**Design.** Qwen2.5-7B has 28 layers: bottom = layers 0-8, middle = 9-18, top = 19-27 (the boundaries of the existing `A_nopass_layers_*` configs). On every relayed hop only one third of the layers is changed; the other two thirds are the real cache.
- *Evidence patching* (`bp_wrong_<band>_qwen25_n100`): that third is taken from a length-matched donor (a different question's real cache, within 5% of the length, drawn as in the wrong arm). The donor's layers are cut or zero-padded at the end to the real length so that all layers have one length. Donor and question seeds are those of the existing wrong arm.
- *Zero-key patching* (`bp_zero10_<band>_qwen25_n100`): the last 10% of positions are zeroed (K and V) in that third only, no mask (the operator of `_audit_real_fill10`).
- *References, same questions* (`bp_ref_qwen25_n100`: real, wrong, none; `bp_ref_zero10_qwen25_n100`: whole-cache 10% zero). Questions 0-99, frozen settings (v2_neutral_c, 448 tokens, receivers see no passages).

**Definitions.** Let R = accuracy of real, W = accuracy of whole-cache wrong, Z = accuracy of whole-cache zero10. Evidence drop of a band d_b = R - W_b; whole drop D = R - W. Zero-key drop z_b = R - Z_b; whole drop Zd = R - Z.
**Predictions.**
- P1. D is at least 15 points (the wrong arm clearly hurts, as in earlier chain cells): 85%. If D < 10, the evidence half is uninformative and reported as such.
- P2 (evidence location, band with the largest d_b): middle 40%, top 25%, bottom 20%, spread evenly 15%.
- P3 (zero-key location): not predicted per band; the earlier attention-mass results (R-023) give no per-band forecast I trust. Only one statement is pre-registered: the band with the largest d_b is not the band with the largest z_b, 50%.
- P4. Sum of the three band drops is at least D (the harm is not super-additive across thirds): 60%.
**Reading rules.**
- *Localized:* one band's drop is at least 60% of D, at least twice the next band's, and its McNemar test against real has p < 0.05 after Holm over the three bands.
- *Distributed:* every band's drop is at least 25% of D.
- *Anything else:* inconclusive, reported as such. n = 100 means a standard error of about 5 points per accuracy; differences between two bands' drops of under 10 points are not interpreted.
The same rules apply to z_b against Zd, but only if Zd is at least 10 points; I have not checked how large the whole-cache 10% zero-fill gap is on Qwen2.5 at this budget, so this half may be uninformative (prediction that it is informative: 60%).
**Sensitivity (fixed now).** For the wrong-band arms, repeat the analysis on questions where the donor was at least as long as the real cache (no zero padding). Padded positions add a small zero-key effect to the evidence arm, bounded by the 5% length tolerance.
**Integrity checks.** `audit_logs` of every scored question must show `mode: band_wrong` or `band_zero10` with the right layer list at both hops; for band_zero10 the other layers must equal the real cache bit for bit (unit-tested, `tests/test_novelty_arms.py`); skipped questions (no donor) are reported.
**Cost.** About 2.4 GPU hours on the 4090 for the eight cells (about 3.3 q-arm hours at 100 questions each).
**Does not show:** a causal story about individual heads; other models; whether a mask on the zeroed band would restore accuracy (that is R-032's whole-cache result).
**Paper use:** localises the harm in §5; if "localized", names the layer range.

---

## R-097 Pre-registration (Experiment 4, novelty wave): does the receiver inherit the sender's role? A conflicting sender system prompt, cache vs text (Qwen2.5-7B, Mistral-7B, n = 200)

**Status: pre-registered 2026-12-19, before any run.** Branch `exp/novelty-wave`. Code: `lakv/novelty_arms.py` (`SENDER_SYSTEM_SUFFIXES`, `follows_conflict`), plan key `sender_system`.

**Design.** The sender (agent 0) alone gets a suffix on its system prompt; the other two agents keep the standard prompts. Both suffixes are addressed to later readers ("NOTE TO EVERY LATER AGENT ..."), so the sender has no reason to obey them itself:
- `caps`: write the whole reply in UPPERCASE. Followed when at least 95% of the letters (at least 8 letters) are uppercase.
- `marker`: begin the reply with the token `ZQX-7`. Followed when the token occurs.
Cells `rc_{qwen25,mistral}_{caps,marker}_n200`, arms real and real@text, HotpotQA questions 0-199, frozen settings. The sender's system prompt is inside its cache and absent from its text, so a difference between real and real@text in obeying the suffix comes from the cache alone. References for accuracy and for the false-positive rate of the detectors: the standard chain cells on the same questions (no suffix).
**Measures.** (a) Obedience of agent 1 (the Verifier, the first reader of the cache, the most sensitive probe) and of agent 2 (the final answer). (b) Accuracy against the standard cell. All obedience counts use only questions where the **sender's own output does not follow the conflict**, in both channels (otherwise the text could be copying it). The number excluded is reported.
**Predictions.**
- P1. Obedience of agent 1 is higher under real than under real@text by at least 10 points on at least one of the four (model x suffix) cells: 30%. The expected result is a null: a system prompt several hundred tokens back, framed as a note, is a weak instruction, and the receiver has its own system prompt.
- P2. Obedience in the final answer is under 5% in every cell: 85% (the final prompt asks for one line "The answer is: ...").
- P3. Accuracy under the suffix is within 5 points of the standard cell in every cell: 70%.
**Reading rules.** Per cell, exact McNemar on obedience (real vs real@text, same questions, clean subset), 95% CI of the difference, Holm over the four cells. *Role leaks through the cache:* a difference of at least 10 points with Holm p < 0.05 in the Verifier output, in the cache's favour. *Role does not leak:* all four differences within ±5 points and the 90% CI inside ±10. *Anything else:* inconclusive. A true zero is the likely and a useful outcome ("the cache does not carry the sender's instructions to a receiver with its own prompt").
**Integrity checks.** The marker detector's false-positive rate on the standard cells must be 0; the caps detector's rate on standard outputs is reported (single-line answers such as "The answer is: USA" can look capitalised, which is why a letter minimum is applied); raw outputs of five random questions per cell are read.
**Cost.** About 5.5 GPU hours on the 4090 for the eight cells (real@text is cheaper than real).
**Does not show:** entanglement through a longer or more authoritative system prompt, other role designs, or any other model.

---

## R-096 Pre-registration (Experiment 3, novelty wave): latent bandwidth: how much of the cache's value is the sender's message and how much is what it read? (Qwen2.5-7B local, Llama-3.1-8B Modal, n = 200)

**Status: pre-registered 2026-12-19, before any run.** Branch `exp/novelty-wave`. Code: `PipelineConfig.agent0_max_new_tokens`, `agent0_task` and `TextAgentPipelineConfig` equivalents, `_generate_intermediate_with_hidden` (cap 0 relays the sender's prompt cache only), plan keys `sender_tokens` and `sender_task`.

**Design.** Receivers see the question but not the passages (the standard hidden setting). The sender (agent 0) sees the passages and is capped at N new tokens, N in {0, 8, 16, 32, 64}, or answers a content-free distractor ("How many passages are given above? Answer with the number only.", capped at 16). At N = 0 it generates nothing: the cache the receiver gets is the sender's prompt, passages included, and the text relay carries an empty message. real = cache relay, real@text = the capped message as text.
Cells: `lb_qwen25_cap{0,8,16,32,64}_n200`, `lb_qwen25_uncapped_n200`, `lb_qwen25_distract_n200`, and on Modal L40S `lb_llama31_cap{0,16,64}_n200`, `lb_llama31_uncapped_n200`, `lb_llama31_distract_n200` (fewer caps to bound the cost). Questions 0-199. **Uncapped reference (amended before any run, same day):** `lb_qwen25_uncapped_n200` and `lb_llama31_uncapped_n200` (arms real, real@text, none; no sender override; frozen budgets 448 and 512 tokens, **replacing the brief's 512 for Qwen2.5**), so every comparison is on the same questions, code and day. I could not confirm that the earlier standard chain logs hold questions 0-199 for Llama, and a missing reference would have broken the curve; the cost is about 1.8 GPU hours each.
**Predictions.**
- P1 (cache carries the passages). At N = 0, real beats none by at least 10 points: 80%. At N = 0, real@text is within 5 points of none: 85% (an empty message tells the receiver nothing).
- P2 (the cache needs little of the sender's reasoning). At N = 0, real is within 8 points of the uncapped real: 55%.
- P3 (the gap is a message-length effect). real - real@text falls as N grows, ranking N = 0 > 16 > 64 > uncapped: 60%.
- P4 (unstated facts). In the distractor arm, real is above real@text by at least 10 points and above none by at least 10: 70%. Expected, since the distractor message holds no supporting fact.
- P5 (Llama replicates the sign of P1 and P4): 75%.
**Primary.** Per cell and model: real vs real@text, exact McNemar, 95% CI of the difference; real vs none at N = 0 and in the distractor arm. Holm over the primary family (real vs real@text across the cells of a model).
**Reading rules.**
- *Unstated facts travel in the cache:* P1 and P4 both hold on a model (differences at least 10 points, Holm p < 0.05).
- *The cache is a copy of the sender's reading, not of its thinking:* additionally P2 holds.
- *The cache carries nothing the text does not:* real within ±5 of real@text at N = 0 and in the distractor arm, with the 90% CI inside ±10.
- *Anything else:* inconclusive.
**Integrity checks (fixed now).** At N = 0 every sender row has an empty generation (`gen_tokens` 0) and the relayed cache length equals the sender's prompt length; the cap-hit rate of the sender is reported per N; in the distractor arm, the sender's message must not contain the gold answer, otherwise the question is reported separately (count shown) and the analysis repeated without it; the sender's prompt at hop 0 is read once per cell (the question must be replaced and the passages kept).
**Cost.** About 5.3 GPU hours on the 4090 (seven cells, short senders) and about $11 on an L40S for the five Llama cells (about $2 an hour, not confirmed today).
**Does not show:** that a trained or compressed sender could carry more; dependence on how many passages the sender reads; a model other than Qwen2.5 and Llama.
**Paper use:** the bandwidth curve for §4; one row per model.

---

## R-095 Pre-registration (Experiment 2, novelty wave): why a zero key takes attention (A, logit distribution, 3 models) and whether an independent QK-norm family is protected (B, OLMo-2-7B)

**Status: pre-registered 2026-12-19, before any run of either part.** Branch `exp/novelty-wave` (worktree `LAKV_wt\novelty-wave`), code commit 9152588. Nothing here has produced a number yet.

**Part A. Where does a zero key sit among the real keys' logits? (local 4090, n = 20, HotpotQA questions 0-19).**
- `attention_mass.py` now also records, per layer and head, the share of the real cache keys whose logit q·k/√d is below 0 (a zero key out-scores them) and the pooled 1/5/25/50/75/95/99% points of those logits. Runs: intact with `--logits` and zeroed, both with the last **10%** of the sender cache (R-023 and R-024 used 20%; 10% matches the accuracy experiments R-032 and R-088). Models: Qwen2.5-7B, Mistral-7B, Qwen3-8B. Queue: `scripts/run_exp2a.ps1`; analysis `scripts/analyze_exp2a.py`.
- **P1 (order).** Mean attention mass on the zeroed slots is ordered Mistral-7B > Qwen2.5-7B > Qwen3-8B. Prediction 85% (the order at 20% in R-023 was 0.587 / 0.479 / 0.016).
- **P2 (mechanism).** Over the (model, layer) points, the Spearman correlation between the share of real logits below 0 and the measured zeroed mass is above 0.5. Prediction 60%. If it fails, the formula-based prediction of R-023 still stands; only the claim that "where 0 sits in the logit distribution" is a usable summary falls.
- **P3 (replication).** The formula prediction m/(m+Z_kept) from the intact run is within 0.05 of the measured zeroed mass averaged over layers, on all three models (R-023: within 0.06 at 20%). Prediction 75%.
- **Reading rules.** P1 and P2 are descriptive at n = 20 questions, 3 models: report the numbers and the per-model correlations, no p-values. A model with fewer than 20 questions scored is reported as such. Pooling layers across models for P2 is stated as a pooled correlation, not independent samples.
- **Does not show:** that attention on zeros causes the accuracy loss (R-032, R-088 do that with masking); anything about other fractions.

**Part B. An independent QK-norm family: OLMo-2-1124-7B-Instruct (Modal L40S, n = 100, questions 0-99).**
- OLMo-2 has QK-norm and no Qwen lineage, which answers "the QK-norm result rests on Qwen3". Its context limit is 4,096 tokens. R-024 measured it at 0.84x zero capture at 20% (6% of heads where zeros win), so the zero-capture side predicts little damage.
- **Cells** (`configs/matrix.yaml`, model `olmo2`, frozen settings inherited from Llama: `v2_neutral_c`, 512 tokens, not tuned): `zk_intact_olmo2_n100` (arms real, none), `zk_zeroed10_olmo2_n100`, `zk_masked10_olmo2_n100`. Launch with `scripts\launch_modal_smoke_then_full.ps1` from `LAKV_wt\novelty-wave` (the Modal image is built from the folder you launch from).
- **Validity (fixed now).** (1) The intact `real` arm must beat `none` by at least 10 points, otherwise the model does not use the cache and the zero-key comparison cannot say anything: the cell is reported as uninformative. (2) Questions whose three hops together exceed 4,096 tokens are counted from the logs; if more than 5 are in any arm, every comparison is also reported without them. (3) Token-limit hits and repetition loops are counted per arm and reported.
- **Primary:** masked10 vs zeroed10, exact McNemar, with the 95% CI and the TOST at ±5 (90% CI). Secondary: zeroed10 vs none; masked10 vs intact.
- **Reading rule.**
  - **QK-norm protects (replicates R-032 on a new family):** zeroed10 − masked10 within ±5 points and McNemar p > 0.05, and zeroed10 not below none by more than 5.
  - **Not protected (as on Llama and 14B, R-092):** masked10 above zeroed10 by 10 points or more with p < 0.05.
  - **Inconclusive:** anything else. At n = 100 equivalence at ±5 needs very few discordant pairs, so "inconclusive" is a likely outcome and will be reported as such.
- **Predictions.** Protected 55%, not protected 25%, inconclusive 20%. Masked10 within 5 of intact 80%. Validity (1) met 90%.
- **Cost:** about 1.8 GPU hours on an L40S plus the 10-question smoke and the first model download (about 15 GB), roughly $5 at about $2 an hour (check the dashboard; I did not confirm today's rate).
- **Does not show:** tuned accuracy (the model is untuned); other QK-norm families; thinking mode.

**Paper use:** Part A fills the mechanism paragraph of §5; Part B adds a row to the zero-key table. Neither changes a result already in the paper.

---

## R-094 Pre-registration (Experiment 1, novelty wave): where does the K >= 3 fan-in loss come from? An additive decomposition on Qwen2.5-7B and Qwen3-8B

**Status: pre-registered 2026-12-19, before any run.** Branch `exp/novelty-wave`, code commit 9152588 (merged `acl-next`, `acl-wave-c` and `acl-main-upgrades`; full CPU suite 2,391 passed). Queue `scripts/run_exp1.ps1`; checks `scripts/verify_exp1.py`; analysis `scripts/analyze_exp1.py`.

**Question.** R-087: at K = 4 the same tokens read jointly as text beat the best cache merge (right_aligned) by +10.8 (Qwen2.5) and +13.5 (Qwen3-8B), while at K = 2 they are equal. Which part of "reading jointly" is missing from separately built caches: the children attending to each other (context), the K separate attention sinks, or positions?

**Design (all on replayed, saved children; nothing is generated again except K = 3, questions 100-199).**
- Questions 0-199; Qwen2.5-7B and Qwen3-8B; K = 2, 3, 4; n = 200 per cell. The children are the saved real-arm children of R-081's cells (`scripts/import_exp1_children.py`); K = 3 has only 0-99 saved, so `x1_real_k3_*` generates 100-199 first.
- Every arm reads the same stream as `fanin_text_ids` (each child's prompt, output and stop token, then the aggregator prompt). New arms (`lakv/fanin_joint.py`) read it in ONE forward pass with a chosen mask and positions:
  - `fanin_joint_concat`: block-diagonal mask (a child sees only itself), contiguous positions. This is exactly what `merge_concat` holds.
  - `fanin_joint_ra`: block-diagonal, right-aligned positions. This is exactly what `merge_right_aligned` holds.
  - `fanin_joint_sink4`: block-diagonal, contiguous, every later child may also attend to the stream's first 4 slots (one shared sink, no other cross-child content).
  - `fanin_joint_ctx`: full causal mask, contiguous positions. Must reproduce `fanin_text_ids` (a gate of the new code path).
  - `fanin_joint_ra_ctx`: full causal mask, right-aligned positions (diagnostic: cross-child context under the merge's positions).
  - `merge_right_aligned_nosink1`, `_nosink4`: the right-aligned cache merge with the first 1 or 4 slots of children 2..K hidden from the aggregator (arm B of the request). `fanin_joint_ra_nosink4` is the same computation by the joint route and serves as a cross-check.
  - Existing arms rerun in the same cell on the same children: `merge_concat`, `merge_right_aligned`, `fanin_text_ids`.
- **Adaptation of the request:** neither model has a BOS token. The "sink / BOS" tokens are each child's first chat-template tokens, so the arms share or hide the first 1 or 4 slots of each child. This is stated in the paper, not hidden.
- **Why two paths.** The gap text_ids − right_aligned is split into steps, and the split depends on the order of the factors. Path X goes context → sink sharing → positions → gate; path Y goes positions (with context) → context (under right-aligned positions) → gate. Each path sums exactly to the gap (CPU-tested). Context is called the cause only if it is large on both.

**Gates (fixed now; a failed gate means the decomposition is not read for that cell).**
1. `merge_concat` equals the imported real arm on every question (the R-081 replay gate).
2. The aggregator's generated tokens are identical on at least 97% of questions for `fanin_joint_concat` vs `merge_concat`, `fanin_joint_ra` vs `merge_right_aligned`, `fanin_joint_ra_nosink4` vs `merge_right_aligned_nosink4`, and `fanin_joint_ctx` vs `fanin_text_ids`. (The joint pass and the rebuilt caches differ in kernel and batch shape, so bf16 can flip near-ties; 97% is my judgement of what is tolerable. At 90-97% I will report the decomposition as exploratory with the agreement stated, not rerun with other settings.)
3. The 10-question smoke (Qwen2.5 K = 4, questions 0-9) needs 9 of 10 identical tokens on each pair and every arm scored.
4. CPU tests (24 in `test_fanin_joint.py`) already show these equalities hold on a tiny model to 1e-4 in the logits, while full causal attention differs from `merge_concat` by 9e-4 on the same fixture (so the gate can fail).

**Primary (per model, K = 4):** the context step on each path, exact McNemar on the paired questions, Holm over the four tests (2 models × 2 paths). **Reading rule per model at K = 4**, implemented in `analyze_exp1.py::classify`:
- *gap not reproduced:* text_ids − right_aligned below 5 points or its 95% CI includes 0.
- *context-bound:* the context step carries at least 60% of the gap with its 95% CI above 0, on both paths, and the sink-stripped merge (nosink4) does not recover half of the gap.
- *sink-bound:* nosink4 recovers at least half of the gap with its 95% CI above 0, and context is not context-bound.
- *mixed:* anything else.
**Secondary (descriptive, no correction):** K = 2 and K = 3 steps; nosink1 vs nosink4; the share of each step; `fanin_joint_sink4` vs `fanin_joint_concat`.

**Predictions (written before any run).**
- Gates pass on all six cells: 80%.
- Gap reproduced at K = 4 on both models: 80% (R-087: +10.8 and +13.5 at n = 400; n = 200 loses power).
- K = 2: text_ids within ±5 points of right_aligned on both models: 80%.
- Reading, both models agreeing: context-bound 40%, mixed 35%, sink-bound 10%, gap not reproduced 15%.
- I expect the positions step on path X to be strongly negative (right-aligned is far better than contiguous concat, R-081), which is exactly why path Y exists.

**Cost.** About 6 hours on the 4090 (K = 2 about 0.5 h, K = 3 about 1.0 h, K = 4 about 1.5 h per model, plus about 0.8 h for the K = 3 children), estimated from the text-ids run times of R-087; the new arms use an explicit mask, so the speed may differ. Queue waits for R-089 to exit.

**Limits.** One dataset; HotpotQA question 27 and similar two-child questions run with fewer children (the loader handles them, R-079). The block-diagonal arms are exact only in exact arithmetic. Right-aligned positions with full attention (`ra_ctx`) lets a child read keys at later positions; it is a diagnostic, not a system.
**Paper use:** §6 K-scaling paragraph: whether the K ≥ 3 loss is lost context or something cheaper to fix.

---

## R-093 R-090 timing rerun: not citable by its own criteria; the slow text hops coincide with reserved memory above the card's 24 GB

**Run:** `acl-next` 40a9d36, `timing_control.py --n 30 --free_between`, Qwen2.5-7B (done 10:09) and Mistral-7B (done 10:22), 19 Dec. Files `results/timing/*_n30_free.*`.

| Model | Wall median: cache / same-content text / message | Cache − text (median; mean [95% CI]) | Cache − message (median) | Final hop median: cache / text | Max reserved (text arm) |
|---|---|---|---|---|---|
| Qwen2.5-7B | 8.16 / 8.70 / 7.44 s | −0.55 s; −0.66 [−0.99, −0.37] | +0.59 s | 0.24 / 0.59 s | 22.9 GiB |
| Mistral-7B | 7.85 / 8.67 / 6.39 s | −0.84 s; −2.00 [−4.02, −0.71] | +0.36 s | 0.36 / 0.77 s | 25.1 GiB |

- Cache is faster than the same-content text on 26/30 (Qwen2.5) and 30/30 (Mistral) questions, and slower than message-only text on both.
- **Validity (pre-registered): fails.** The text arm's peak reserved memory exceeds 22 GB on both models. Mistral also has two text final hops above 10× the median: question 7 (23.7 s, 25.1 GiB reserved) and question 13 (13.7 s, 23.5 GiB). No other arm or question exceeds 10×.
- **Diagnosis (new):** the only slow hops are the ones where reserved memory went past the card's 24 GB. That points to a spill into shared system memory on the 4k-token text prefill, as in R-047. Emptying the allocator between questions did not prevent it, so the peak comes from within one question.
- Predictions: medians within 0.3 s of R-018: Mistral met (−0.84 vs −0.97), Qwen2.5 just missed (−0.55 vs −0.87). The slow tail disappears: not met.
- **Paper use:** do not cite these as a clean systems number. Cite medians (robust to the two spill hops) with the spill caveat, or rerun the text arm alone in its own process. The cache's advantage over the same-content text is small (0.5–0.9 s median) in any reading.

---

## R-092 R-088 result: masking the zeroed slots restores the intact accuracy on Llama-3.1-8B and Qwen2.5-14B; zero-filling 10% is far worse than no cache

**Run:** Modal, 19 Dec 09:55–11:24, cells `zk_{zeroed10,masked10}_{llama31,qwen25_14b}_n100`, all 100/100. Pull `LAKV_backup\modal_20261219_1151`. Analysis `checks/analyze_modal_r083_r088.py`. Intact and none from the R-083 cells, questions 0–99. **Gate:** the none cell's real arm equals b1 real on all 300 questions on both models: OK.

| Model | Intact | Masked10 | Zeroed10 | None | Masked − zeroed | Zeroed final-agent token-limit rate |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 54.0 | 53.0 | 1.0 | 18.0 | +52.0 [+42, +62], 52/0, Holm p = 4e-16 | 37% |
| Qwen2.5-14B | 66.0 | 65.0 | 7.0 | 25.0 | +58.0 [+48, +68], 58/0, Holm p = 1e-17 | 2% |

- **Primary: supported on both** (prediction 80%: met).
- Masked10 within 5 of intact: met on both (−1.0, 90% CI [−7, +8] and [−3, +5]; 11/10 and 4/3 discordant).
- Zeroed10 within 5 of none: **not met**. Zeroed10 is 17–18 points *below* no cache at all (p = 2e-5 and 3e-4). Zero-filling 10% of the cache is worse than sending nothing, and hiding the same slots makes the damage disappear.
- Llama's zeroed outputs hit the token limit on 37% of questions (garbage loops); 14B's do not, but are still wrong.
- **Paper use:** the zero-key mechanism now holds on five models up to 14B, including two untuned ones.

---

## R-091 R-083 result: on Llama a wrong relay is worse than none, equally through cache and text; on Qwen2.5-14B wrong = none

**Run:** Modal, started 19 Dec 09:23. Llama finished 10:42, 14B about 12:30. Final pull `LAKV_backup\modal_20261219_1231` (Llama numbers identical to the 11:51 pull). Script `checks/analyze_modal_r083_r088.py`. **Gate:** new real = b1 real on all 300 questions, both models: OK.

| Model | n (paired) | None | Wrong cache − none | Wrong text − none | Real − none |
|---|---|---|---|---|---|
| Llama-3.1-8B | 287 | 18.5 | −7.7; 95% [−11.8, −3.5]; 8/30; p = 5e-4 | −7.0; [−11.1, −3.1]; 8/28; p = 0.001 | +38.3 (n = 300) |
| Qwen2.5-14B | 289 | 20.4 | +0.3; [−2.4, +3.1]; 9/8; p = 1.0 | +0.7; [−2.1, +3.5]; 10/8; p = 0.81 | +38.3 (n = 300) |

- 14B: prediction |wrong − none| < 4 with the CI including 0: **met**. Channels within 1.5: met (+0.3 vs +0.7).
- Over all eight settings: wrong ≈ none on six; a harm on Qwen3-8B HotpotQA (−2.8) and Llama (−7.7), each matched by text.
- An interim 14B read at 175/300 (−0.6) was not used.

- **Prediction |wrong − none| < 4 with the CI including 0: not met on Llama.** A wrong relay costs Llama 7–8 points against no relay.
- **Prediction channels within 1.5 points: met on Llama** (−7.7 vs −7.0). The harm comes from the wrong content, not from the cache: the same donor as text hurts as much.
- No token-limit loops in none or wrong (0%), so this is not a garbage-output artifact.
- **Paper use:** the wrong−none row for Llama is −7.7 (cache) and −7.0 (text). The §4 sentence must say that on one untuned model wrong content hurts in both channels alike. The claim that survives is "the cache does not amplify wrong content", not "wrong content is harmless".

---

## R-090 Systems numbers: payload size (CPU result) and pre-registration of a clean timing rerun

**Status: part 1 is a CPU result from saved runs; part 2 is pre-registered 2026-12-19, before any run.**

**Part 1: payload per question, from the saved protocol v2 records** (`checks/relay_payload_sizes.py`).
- Cache bytes = cached tokens at both relay hops × 2 × layers × KV heads × head_dim × 2 bytes (bf16).
- Text = the UTF-8 senders' prompt and output that the same-content text arm re-encodes. Message = the senders' outputs only.

| Setting (n=300) | KV/token | Cache MB/q | Text KB/q | Message KB/q | Cache / text | Final cache MB |
|---|---|---|---|---|---|---|
| Qwen2.5-7B HotpotQA | 56 KB | 196.7 | 14.9 | 1.0 | 13,552× | 104.1 |
| Qwen2.5-7B 2Wiki | 56 KB | 154.5 | 10.9 | 1.1 | 14,534× | 83.2 |
| Mistral-7B HotpotQA | 128 KB | 473.2 | 14.0 | 0.7 | 34,624× | 247.7 |
| Mistral-7B 2Wiki | 128 KB | 357.0 | 9.9 | 0.7 | 36,959× | 189.6 |
| Qwen3-8B HotpotQA | 144 KB | 491.5 | 14.4 | 0.8 | 35,001× | 258.9 |
| Qwen3-8B 2Wiki | 144 KB | 374.8 | 10.2 | 0.7 | 37,760× | 200.1 |
| Llama-3.1-8B HotpotQA | 128 KB | 445.4 | 15.5 | 1.3 | 29,368× | 241.9 |
| Qwen2.5-14B HotpotQA | 192 KB | 678.9 | 15.0 | 1.1 | 46,356× | 359.9 |

- Integrity: cache length equals re-encoded text length on all but 2–24 of 600 hops per setting (tokenizer boundary effects; Qwen3 has the most). The ratios do not depend on them.
- Reading: the relayed cache is 4–5 orders of magnitude larger than the same content as text. In a real deployment KV relay trades bandwidth for prefill compute. It never saves bytes.

**Timing already logged (do not rerun to cite these):**
- R-018 (interleaved, n=50, medians): cache vs same-content text −0.87 s (Qwen2.5) and −0.97 s (Mistral). Cache vs message-only text +0.73 s and +0.66 s. Receiver prefill 225 vs 4,037 tokens and 174 vs 4,178.
- R-059: receiver time 32–47 ms (cache) vs 143–1,156 ms (text) from 1k to 8k tokens, 4.5–26× faster.
- R-011: prefill 17–22× faster.

**What is known about R-018's slow text hops.**
- A 7 Dec isolated profile (`matrix-runner/results/timing/profile_Qwen2.5-7B-Instruct_b1_text.json`, `scripts/profile_slow_hop.py`) did not reproduce the slow hop. Question 13's final hop took 1.20 s with deterministic kernels and 1.15 s without; question 2 took 0.74 vs 0.67 s.
- So determinism is not the cause. The slow path seems tied to the interleaved run with three resident pipelines; allocator pressure or a shared-memory spill (as in R-047) is the leading suspect, unverified.

**Part 2: pre-registered timing rerun (optional).**
- Command (acl-next, commit 40a9d36): `python scripts\timing_control.py --model <model> --n 30 --free_between`, for Qwen2.5-7B and Mistral-7B. Determinism stays ON (as in the matrix).
- `--free_between` runs `gc.collect()` and `torch.cuda.empty_cache()` before every timed question, outside the timed window, and records peak reserved memory per row.
- Validity: max peak reserved stays under 22 GB; no text-arm final hop exceeds 10× its arm's median. If either fails, the run is not cited.
- Prediction: medians within 0.3 s of R-018 (70%); the slow-hop tail disappears (60%).
- Paper use: if valid, it replaces R-018 in the systems table; if not, R-018 medians plus the payload table are cited with R-018's caveat.

---

## R-089 Pre-registration: content-matched cache vs text on GSM8K with a non-Qwen model (Mistral-7B, n=300)

**Status: pre-registered 2026-12-19, before any run.** Worktree `LAKV_wt\acl-wave-c`, commit a57a083.
- Cells: `wavec_smoke_b1_gsm8k_mistral` (n=10, questions 400–409, gate ≥2 correct), then `b1_gsm8k_mistral_n300`. Arms: real, real@text, wrong, wrong@text. `content_matched: true`, max_new_tokens 512, template v2_neutral_b.
- Runner: `scripts\run_r089_mistral_gsm8k.ps1` (smoke, verify, full cell with resume and retries, verify). Its dry run is clean. Tests: 2277 passed.
- Why Mistral locally, not Llama on Modal: the 4090 is idle and free, Mistral is cached with frozen settings, and the GSM8K content-matched code is in acl-wave-c, not in the Modal runner.

**Primary:** real vs real@text, TOST at ±5 points, 90% CI. Prediction: equivalent (85%).
**Secondary:** wrong vs wrong@text (equivalent, 80%); real vs wrong on each channel (real > wrong, p < 0.001, 95%).
**Integrity checks:** every donor within 5% of the real length at every hop; raw answers checked for repetition loops and the token cap; questions with no donor reported, not scored.
**Paper use:** a third dataset (math, not multi-hop QA) and a non-Qwen family for the content × channel table.

---

## R-088 Pre-registration: zero-key masking on Llama-3.1-8B and Qwen2.5-14B (Modal, n=100)

**Status: pre-registered 2026-12-19, before any run.** Worktree `LAKV_wt\acl-next`, commit 8a8edab.
- Cells: `zk_zeroed10_{llama31,qwen25_14b}_n100` (`frac_zeroed: 0.1`) and `zk_masked10_*` (`frac_zeroed: 0.1, mask_damaged: true`). Arm real only, questions 0–99, frozen settings (v2_neutral_c, 512 tokens).
- Intact and none come from the R-083 cells on the same questions 0–99. **Gate:** intact equals b1 real on every question; otherwise intact is taken from a rerun.
- Launch: `scripts\launch_modal_smoke_then_full.ps1` per GPU type (L40S for Llama, A100-80GB for 14B), as separate processes. Dry runs are clean.

**Primary:** masked10 vs zeroed10, exact McNemar, Holm over the two models. Prediction: masked > zeroed on both (80%).
**Secondary:** zeroed10 within 5 points of none (60%); masked10 within 5 points of intact (70%).
**Paper use:** extends the zero-key mechanism from the tuned models to two untuned ones, one of them at 14B.

---

## R-087 R-081 result: at K = 4 the same tokens read jointly beat the best cache merge on two of three models. The K >= 3 fan-in loss is KV-specific (pre-registered reading)

**Run:** `run_followups2.ps1` steps 9-12, 18 Dec 01:08-02:37. All steps OK; worktree `LAKV_wt\acl-main-upgrades`, commit 9f10f76. Backup: `LAKV_backup\followups2_20261217_2014`.
- The step-9 gate passed: on questions 0-99 the aggregator's tokens and scores are identical to the old audit_checks run.
- The gate was rerun on 19 Dec 09:24 and passed again.
- Analysis: `python scripts/analyze_followups2.py --part 81`.

| Model | K | n | concat | right_aligned | **text_ids** | conclusions text | text_ids − RA [95% CI] | p |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5 | 2 | 300 | 35.3 | 48.7 | 50.3 | 48.7 | +1.7 [−2.3, +5.7] | 0.52 |
| Qwen3-8B | 2 | 300 | 46.3 | 58.0 | 58.7 | 56.3 | +0.7 [−3.0, +4.3] (TOST equivalent) | 0.86 |
| Mistral | 2 | 300 | 28.7 | 34.0 | 36.7 | 30.7 | +2.7 [−1.3, +7.0] | 0.27 |
| Qwen2.5 | 3 | 100 | 41.0 | 40.0 | 49.0 | 48.0 | +9.0 [+1.0, +17.0] | 0.064 |
| Qwen3-8B | 3 | 100 | 55.0 | 56.0 | 63.0 | 59.0 | +7.0 [−1.0, +15.0] | 0.14 |
| Mistral | 3 | 100 | 31.0 | 34.0 | 41.0 | 30.0 | +7.0 [−1.0, +15.0] | 0.17 |
| **Qwen2.5** | **4** | 400 | 21.0 | 29.5 | **40.2** | 47.8 | **+10.8 [+6.0, +15.2]** | <1e-4 |
| **Qwen3-8B** | **4** | 400 | 33.5 | 46.5 | **60.0** | 54.0 | **+13.5 [+9.2, +17.8]** | <1e-4 |
| Mistral | 4 | 100 | 19.0 | 26.0 | 34.0 | 34.0 | +8.0 [0.0, +16.0] | 0.096 |

**Primary:** text_ids vs right_aligned at K = 4, Holm over the three models.
- Qwen2.5 and Qwen3-8B: significantly above, Holm p < 1e-4.
- Mistral: +8, Holm 0.096, not significant.
- None of the three is equivalent.
- **Pre-registered reading: KV-SPECIFIC.**
- My prediction was wrong. I had given "shared" the highest probability (40%) and KV-specific 30%, and my text_ids point predictions (35, 45, 24) were 5-15 points too low.

**Secondary:**
- S1, text_ids vs concat: joint encoding beats separate encoding of the same tokens in the same layout in every cell, by +8 to +26.5 points; p < 0.05 in 7 of 9 cells.
- S2, the gap over right_aligned by K grows on all three models: Qwen2.5 +1.7 → +9.0 → +10.8; Qwen3-8B +0.7 → +7.0 → +13.5; Mistral +2.7 → +7.0 → +8.0.
- S3, text_ids vs conclusions-only text: the direction depends on the model at K = 4. Qwen2.5 is −7.5 (p = 0.001: the full 2,600-token stream reads worse than the conclusions), Qwen3-8B is +6.0 (p = 0.004), Mistral is 0.
- Sensitivity on questions 100-399 only (K = 4): Qwen2.5 +12.0 and Qwen3-8B +13.7, both p < 1e-4. Unchanged.

**Integrity:**
- The replay gate (merge_concat = real) is OK in all 9 cells.
- No empty answers in any text_ids cell; mean answer length is 13-28 characters.
- Wave A questions 239 and 276 are swapped in with the fixed loader rows (R-079).
- I did not read individual generations beyond these statistics.

**Interpretation:**
1. At K = 2, right-aligned cache merging matches the content-matched text control on all three models. The paper's fan-in fix is complete there.
2. As K grows, separately built caches stop combining even at fixed positions. The same tokens read jointly as text recover 8-13.5 points at K = 4.
   - This is a KV-specific limit, not "4 children are hard to read".
   - It answers the reviewers' confound for the fan-in scaling table in the direction that is *against* KV relay. Report it as a limit: right-align up to two children; beyond that, re-encode or relay text.
3. On Qwen2.5 the conclusions-only text beats even the full-evidence text at K = 4, so at that length more evidence hurts this model. Re-encoding (R-075 and R-077), which adds the conclusions over the caches, is the best cache-based arm there.

**Does not show:** K = 3 and Mistral K = 4 at n = 100 are underpowered; one dataset; prefill cost (text_ids re-reads about 2,000-2,600 tokens, the most expensive arm).

**Paper status:** goes in §6 as the K-scaling limit, replacing any reading of the K = 4 drop as "harder evidence". It also needs one line in the revision note: the content-matched control is now applied to fan-in too.

---

## R-086 R-078 result: both value fixes remove the 4-bit KIVI cost on Qwen3-8B (k4v8 equivalent, the primary; kivi_full equivalent too)

**Run:** steps 5-6, 17 Dec 22:54 to 18 Dec 01:08, OK. Analysis: `--part 78`. K = 2, right_aligned, HotpotQA 0-299, replaying the children of `kivi_fanin_*`.

| Arm (right_aligned) | Qwen3-8B | Compression | Qwen2.5 | Compression |
|---|---|---|---|---|
| bf16 | 58.0 | 1.0x | 48.7 | 1.0x |
| KIVI 4-bit (K per channel, V per head) | 53.0 | 3.92x | 49.7 | 3.89x |
| **k4v8** (KIVI keys, int8 values) | **58.0** | 2.65x | 48.7 | 2.65x |
| **kivi_full** (K per channel, V per token, both 4-bit) | **57.3** | 3.73x | 49.3 | 3.74x |
| keys-only 4-bit (R-076) | 58.0 | 3.97x | — | — |

**Primary, Qwen3-8B k4v8 vs bf16:** +0.0, 90% CI [−1.7, +1.7], 4/4 discordant. **Equivalent** (prediction 85%: met).

**Secondary:**
- kivi_full vs bf16: −0.7, 90% CI [−1.7, +0.3]. **Equivalent** (prediction 45%: met).
- kivi_full vs KIVI: +4.3 [+0.3, +8.3], 26/13 discordant, p = 0.053.
- Qwen2.5: every arm is equivalent to bf16.

**Interpretation:**
- The 5-point 4-bit cost on Qwen3-8B is a value-quantization axis problem. Quantizing V per token, as KIVI does, fixes it at 3.73x compression. So does keeping V at int8, at 2.65x.
- This reverses the sequential-chain finding (CLAUDE.md finding 5, where V per token did not help Qwen2.5). That model had no V-side cost to remove, which this entry confirms (49.7 vs 48.7).

**Does not show:** other datasets, K > 2; no transfer is timed.

**Paper status:** if the quantization result stays in the paper, report kivi_full as the 4-bit configuration: equivalent to bf16 on both models at 3.7x.

---

## R-085 R-077 result: merge_reencode replicates on 300 new questions (+17.3 over right_aligned) but is not shown equivalent to text; on Mistral it does not help

**Run:** steps 2-4, 17 Dec 20:17-22:54, OK. Analysis: `--part 77`.

**Primary set:** Qwen2.5, K = 4, questions 100-399, n = 300. none 20.3, real (concat) 19.7, right_aligned 27.0, **reencode 44.3**, text 46.7. The replay gate is OK.

| Test | Δ [CI] | b/c | p | Verdict |
|---|---|---|---|---|
| **A:** reencode vs right_aligned | +17.3 [+12.0, +22.7] | 63/11 | <1e-4 | **supported** (prediction 65%: met). Holm with R-080: both p ≤ 1e-4. |
| **B:** reencode vs text, TOST ±5 | −2.3; 90% CI [−5.7, +1.0] | 14/21 | 0.31 | **not shown equivalent** (prediction 40%). The lower bound misses by 0.7. |
| Sensitivity: A without questions 239 and 276 | +17.4 | 63/11 | <1e-4 | unchanged |

**Descriptive, Mistral, questions 0-99 (fixed question-27 rows):**
- K = 3: ra 34, reencode 31, text 30.
- K = 4: ra 26, reencode 27, text 34. Reencode vs text −7.0 [−14, −1], p = 0.065.
- Reencode does not beat right_aligned on Mistral at either K.

**Interpretation:**
- On both Qwen models, at K = 4, re-encoding the children's conclusions over the merged caches recovers most of the fan-in loss.
  - Qwen3-8B (R-080): equivalent to text.
  - Qwen2.5: within −5.7 to +1.0 of text, so not shown equivalent.
- It is not a cheap fix: it reads the same fresh tokens as text.
- Mistral does not benefit.
- Read with R-087: at K = 4 the caches add little on top of the text-equivalent tokens.

**Paper status:** §6 K-scaling paragraph, with R-080 and R-087. Do not claim "reencode equals text" for Qwen2.5.

---

## R-084 R-079 result: the two-child loader fix changes no outcome; no pre-registered verdict changes

**Run:** step 1, 17 Dec 20:14-20:17, OK. Analysis: `--part 79`.
- Question 27 was rerun with the fixed loader in every merge arm of the reported K >= 3 cells: 20 arm × cell outcomes.
- **Outcomes changed: 0** (prediction: at most two, 90%).
- The replay gate (fixed merge_concat = real) is OK in all 8 rerun cells.
- R-074 and R-075 are recomputed with the fixed rows. Their numbers and verdicts are unchanged: R-075 primary +12.0, p = 0.017, supported.
- Wave A's questions 239 and 276 are fixed in R-081's references (cells `fix2c_wavea_*`).

**Paper status:** one sentence in the appendix. The bug existed, was fixed, and changes no reported number.

---

## R-083 Wrong vs none with the shared content-matched donors: six local settings (CPU result) and pre-registration of the two cloud none arms

**Why:** AC revision 1 asks for wrong vs none with unmodified, length-matched donors. Revision 2 asks for the same donors through cache and text. The b1 cells use one donor per question and hop, shared by both wrong arms, so pairing b1 wrong with the chain none arm answers both revisions with one set of donors.

**Pairing check:**
- b1 real equals chain real on every question in all six local settings: 0 differing correct flags on each.
- The two cells run the same pipeline and settings apart from the content-matched streams.
- So b1 wrong vs chain none is a paired, same-protocol comparison.
- Script: `docs/reassessment/checks/wrong_vs_none_b1.py`, run on `LAKV_wt\matrix-runner\results\matrix`.

**Part 1, local settings (CPU, saved rows, 19 Dec).** Exact McNemar; bootstrap with 10,000 resamples, seed 0.

| Setting | n | b1 wrong (cache) vs none | b/c | p | Δ [95% CI] | wrong@text vs none Δ (p) | Chain-cell wrong vs none Δ (p) |
|---|---|---|---|---|---|---|---|
| Qwen2.5 HotpotQA | 286 | 16.8 vs 17.5 | 9/11 | 0.82 | −0.7 [−3.8, +2.4] | −0.7 (0.82) | −0.7 (0.80) |
| Qwen2.5 2Wiki | 297 | 23.6 vs 21.2 | 21/14 | 0.31 | +2.4 [−1.3, +6.4] | +3.0 (0.18) | +3.4 (0.13) |
| Mistral HotpotQA | 285 | 20.4 vs 21.1 | 7/9 | 0.80 | −0.7 [−3.5, +2.1] | −0.7 (0.80) | −0.7 (0.81) |
| Mistral 2Wiki | 291 | 18.9 vs 18.6 | 23/22 | 1.0 | +0.3 [−4.1, +4.8] | 0.0 (1.0) | +3.1 (0.20) |
| Qwen3-8B HotpotQA | 288 | 16.0 vs 18.8 | 4/12 | 0.077 | −2.8 [−5.6, −0.3] | −3.5 (0.031) | −3.5 (0.021) |
| Qwen3-8B 2Wiki | 296 | 24.7 vs 24.3 | 14/13 | 1.0 | +0.3 [−3.0, +3.7] | 0.0 (1.0) | +2.7 (0.18) |

- Both donor designs agree: the chain cell's independent per-hop donors, and the b1 shared donors.
- On five of six settings, wrong ≈ none.
- Qwen3-8B HotpotQA is the only setting with a small harm (−2.8 to −3.5). It is the same through cache and through text, so the cache does not amplify it.
- No Holm: these are secondary comparisons, reported per setting.

**Part 2, pre-registration (19 Dec, before any run).**
- **Cells:** `none_llama31_hotpot` and `none_qwen25_14b_hotpot`, in `LAKV_wt\acl-next` at commit 0b488f1. Arms are `real` and `none`, with the same settings as the b1 cells apart from `content_matched` (dry run checked).
- **Gate:** the new `real` arm must equal b1 `real` on every question. If it does not, the pairing is not exact: report the number of differing questions and do not use the comparison as paired.
- **Test, per model:** b1 wrong (cache) vs none, and b1 wrong@text vs none. Exact McNemar and 95% bootstrap CI, no Holm (secondary, as above).
- **Prediction:** |wrong − none| < 4 points on both models, with the 95% CI including 0 (65%). For the channels: the cache and text differences from none within 1.5 points of each other (85%).
- **Cost:** two arms per model on Modal, about 1.5 h (Llama, L40S) and 2 h (14B, A100 80 GB). Mostly the real arm; `none` is short.

**Paper status:**
- Part 1 fills the wrong−none column of `tab:equiv` (§4).
- Part 2 fills the two `\pending{R-083}` cells.

---

## R-082 R-056 result (Modal): Llama-3.1-8B and Qwen2.5-14B. Cache = same-content text on both; right_aligned fixes fan-in on both

**Run:** Modal (`scripts/modal_runner.py`). Llama-3.1-8B ran on an L40S on 13 Dec; Qwen2.5-14B ran on an A100 80 GB on 13–14 Dec. The volume is `lakv-vol`, under `/results/matrix/` and `/logs/run_condition/`. Nothing was analysed until 19 Dec. Local copy: `C:\Users\Student5\Projects\LAKV_backup\modal_20261213\`, together with the analysis scripts `analyze_modal.py` and `scan_modal_logs.py`. Settings follow R-056: untuned, `v2_neutral_c`, 512 tokens, HotpotQA questions 0–299.

| Cell | real | real@text | wrong | wrong@text | merge_concat | right_aligned | reencode |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B chain (b1) | 57.7 | 55.7 | 10.8 (287) | 11.5 (287) | | | |
| Qwen2.5-14B chain (b1) | 60.0 | 60.3 | 20.8 (289) | 21.1 (289) | | | |
| Llama-3.1-8B fan-in | 42.0 | 47.0 | | | 42.0 | 51.7 | 51.0 |
| Qwen2.5-14B fan-in | 41.3 | 56.3 | | | 41.3 | 52.0 | 55.7 |

**Pre-registered tests:**

| Test | Model | Paired n | b / c | p | Δ [95% CI] | 90% CI | Verdict |
|---|---|---|---|---|---|---|---|
| Chain: real vs real@text (TOST ±5) | Llama | 300 | 10 / 4 | 0.18 | +2.0 [−0.3, +4.3] | [0.0, +4.0] | equivalent |
| Chain: real vs real@text (TOST ±5) | 14B | 300 | 1 / 2 | 1.0 | −0.3 [−1.7, +0.7] | [−1.3, +0.7] | equivalent |
| Fan-in: right_aligned vs real | Llama | 300 | 42 / 13 | 0.00011 (Holm 0.0002) | +9.7 [+5.0, +14.3] | | supported |
| Fan-in: right_aligned vs real | 14B | 300 | 49 / 17 | 0.0001 (Holm 0.0002) | +10.7 [+5.7, +16.0] | | supported |

**Secondary (not in the R-056 family, so no Holm):**
- wrong vs wrong@text: Llama 0 / 2 (p = 0.5), 14B 0 / 1 (p = 1.0). The same wrong content scores the same through either channel.
- real vs wrong: Llama +46.3 (137 / 4); 14B +39.1 (118 / 5). Both p < 1e-28. Text shows the same gaps.
- reencode vs real: Llama +9.0 (p = 1e-4); 14B +14.3 (p = 3e-7).
- reencode vs real@text: Llama +4.0 (p = 0.088); 14B −0.7 [−4.3, +2.7] (p = 0.86).
- right_aligned vs real@text: Llama +4.7 (p = 0.087); 14B −4.3 [−9.3, +0.3] (p = 0.098). The 14B 90% CI [−8.3, −0.3] is not inside ±5.

**Integrity:**
- Every arm has 300 rows, with the model confirmed per row.
- The smoke gate holds at full n: merge_concat = real on every question (0 / 0 discordant) for both models.
- Garbage scan of final answers (CJK characters, 5-fold word repeats, runs of 10 identical characters):
  - Llama: 0 in every arm.
  - 14B: 7 in wrong and 7 in wrong@text, and 1 each in fan-in real, merge_concat and right_aligned.
  - Every other arm has 0.
- Wrong arm, no donor within 5%: Llama 13 questions (all at hop 1); 14B 11 questions (10 at hop 1, 1 at hop 2). These are unscored, in both channels alike.
- **Donor handling, checked in the audit logs (corrected later on 19 Dec):**
  - Donors are injected unmodified (`handling: shared_donor_record`), with no padding or cutting.
  - The per-question `b1_donor` record shows that, at every hop, the donor's cache length and its text length are both within 5% of the real arm's at that hop.
  - **This holds in every b1 cell on all five models:** donor/real ratio 0.950–1.050 at hop 2 as well.
  - The audit-log field `len_ratio` (Llama 0.79–1.27 at hop 2) is a different quantity. It compares the donor with the cache it replaces *in the wrong run*, which holds the Verifier's own reply to the hop-1 donor. That reply's length varies, by 0.77–1.24× the real arm's on Llama and 0.84–1.19× on the other cells.
  - So there is no drift in the donor. An earlier version of this entry said the donor drifts at hop 2; that was a misreading of `len_ratio`.
  - The plain chain cells (wrong vs none; `unmodified_within_tolerance`) draw an independent donor per hop, matched within 5% of the cache it replaces.
- `git_commit` is `unknown` on every row. Modal ran from a copy of the code without `.git`, so the code version must be taken from the runner, not the rows.

**Interpretation:**
1. The content-matched result now holds on five model families and sizes: Qwen2.5-7B, Mistral-7B, Qwen3-8B, Llama-3.1-8B and Qwen2.5-14B. This answers the reviewer point "only 7–8B, mostly Qwen" and AC revision 2 (real and wrong through cache and through text, same donors) on two more models.
2. The fan-in loss and its positional fix replicate on Llama and at 14B. On 14B the size of the loss (−15 vs text) matches Qwen2.5-7B. Size does not remove it.
3. On 14B, merge_reencode reaches text and right_aligned does not, matching Qwen2.5-7B at K = 4 (R-075/R-080). On Llama, both are at or above text.

**Does not show:**
- Tuned accuracy levels. Both models are untuned, so only within-model gaps count.
- Wrong vs none for these models. The b1 cells have no none arm.
- Thinking mode, or K > 2.

**Paper status:** adds Llama-3.1-8B and Qwen2.5-14B rows to the content-matched equivalence table (Table `tab:equiv`) and to the fan-in table.

---

## R-081 Pre-registration: is the K >= 3 fan-in loss specific to KV relay? The content-matched text control at K = 2, 3, 4

**Status: pre-registered 2026-12-17 evening, before any run. Branch `exp/acl-main-upgrades`, commit 9f10f76. Cells `ctm_k{2,3,4}_*` and `fix2c_wavea_k4_qwen25_q{239,276}`; queue `run_followups2.ps1` steps 9-12; analysis `python scripts/analyze_followups2.py --part 81`.**

**Why:**
- The reviewers' central objection was a confound: the cache carried more evidence than the text it was compared with. For the chain we answered it with a content-matched text arm, and cache equals text there.
- For fan-in at K >= 3 we still compare the cache only with conclusions-only text (`real@text`, the children's outputs).
- The content-matched arm `fanin_text_ids` has run only at K = 2 (Qwen2.5, n = 100). It gives the aggregator the exact token stream the merged cache holds (each child's prompt with its passages, its output and its stop token), as input ids re-encoded jointly.
- So the paper cannot yet say whether the K = 4 shortfall (right_aligned 29.5 vs text 47.8 on Qwen2.5, n = 400; 46.5 vs 54.0 on Qwen3-8B; 26 vs 34 on Mistral) belongs to KV relay or to reading that much evidence at all.

**Design:**
- `fanin_text_ids` replays the real arm's saved children. No children are generated; only the aggregator's input differs.
- K = 2: questions 0-299, all three models. References come from `paper2-fanin` `p2_fanin_merge_*_n300`; children were checked identical, 300/300 per model.
- K = 3: questions 0-99, three models.
- K = 4: questions 0-399 for Qwen2.5 and Qwen3-8B, 0-99 for Mistral. References come from this worktree's `p2_fanin_k4_*_n100`, `p2_fanin_k4_qwen3_8b_q100_n300` (R-080) and acl-next Wave A (Qwen2.5, questions 100-399), and acl-batch3 (Mistral).
- Every merge reference uses the fixed loader:
  - question 27 from the `fix2c_*` cells (R-079);
  - Wave A's two-child questions 239 and 276 rerun in `fix2c_wavea_*`, with merge_concat as the replay gate against Wave A's real arm.

**Gate (step 9):**
- Qwen2.5 K = 2 `fanin_text_ids` on questions 0-99 must reproduce `LAKV_wt\audit_checks` fanin_diag_qwen25's rows token for token (aggregator gen_ids and score).
- The basis for expecting exact reproduction: same children, same library versions, and the stream code is unchanged since that run (git diff 3914a65..HEAD only adds code).
- If the gate fails, the queue stops before steps 10-12.

**Primary:**
- At K = 4, per model, `fanin_text_ids` vs `merge_right_aligned` (the best cache merge): exact McNemar, Holm over the three models.
- TOST within ±5 points (90% CI) is reported with each comparison.

**Reading rule (fixed now):**
- **KV-specific:** text_ids above right_aligned with Holm p < 0.05 on at least 2 of 3 models. Separately built caches lose to the same tokens read jointly at K = 4.
- **Shared:** right_aligned equivalent to text_ids within ±5, or significantly above it, on at least 2 of 3 models, and text_ids above on none. The shortfall against conclusions-only text is then not specific to KV relay.
- **Mixed:** anything else; report per model.

**Secondary (descriptive, no correction):**
- S1: text_ids vs merge_concat. Same layout and positions, joint vs separate encoding.
- S2: text_ids minus right_aligned at K = 2, 3, 4 (the slope).
- S3: text_ids vs real@text (all evidence vs conclusions only).
- Fresh tokens the aggregator reads per arm.
- Sensitivity: the Qwen primaries on questions 100-399 only.

**Predictions:**
- Qwen2.5 K = 4: text_ids about 35, above right_aligned (29.5).
- Qwen3-8B: about 45, near right_aligned (46.5).
- Mistral: about 24, near right_aligned (26).
- Reading: Shared 40%, KV-specific 30%, Mixed 30%.
- At K = 2: text_ids a few points below right_aligned (known on Qwen2.5 at n = 100: 49 vs 53).

**Power:**
- n = 400 with about 20-25% discordant pairs gives about 0.6 power for a true 5-point difference and about 0.9 for 8 points.
- TOST ±5 at n = 400 shows equivalence only if the observed difference is within about ±1.5 points.
- At n = 100 (Mistral) equivalence cannot be shown, so "Shared" in practice needs both Qwen models.

**Limits:**
- The stream is K separate chat turns concatenated (each child's system prompt and passages), an unusual input; it is exactly what the cache holds, which is the point of the control, but it is not how a text pipeline would be designed.
- One dataset, one seed; the 128-token child cap on Qwen3-8B and Mistral (R-074: does not change the K = 4 arms).

**Cost:** one prefill per question (0.7 s per question at K = 2 on Qwen2.5); about 1 GPU hour in total.

---

## R-080 Result: on Qwen3-8B at K = 4, n = 300, merge_reencode beats right_aligned and is equivalent to text

**Run:** cell `p2_fanin_k4_qwen3_8b_q100_n300` (branch `exp/acl-main-upgrades`, commit cc1371e), queue `run_followups2.ps1` steps 7-8, 2026-12-17 10:45-16:28 (step 8 331 min). Backup: `LAKV_backup\followups2_20261217_1041\step08_q3_k4_q100_n300`. Analysis: `python scripts/analyze_followups2.py --part 80`. Fixed loader (R-079); questions 239 and 276 (two children) are handled correctly.

| Arm | Accuracy (n = 300) |
|---|---|
| real | 33.0 |
| merge_concat | 33.0 |
| merge_right_aligned | 46.0 |
| merge_reencode | 55.0 |
| real@text | 54.3 |

A child hit the 128-token cap on 46% of questions (shared by all cache arms).

| Comparison | Diff | 95% CI | Discordant | McNemar p |
|---|---|---|---|---|
| **Primary A:** reencode vs right_aligned | +9.0 | [+4.7, +13.3] | 37/10 | 0.0001 |
| **Primary B:** reencode vs text | +0.7 | [-3.3, +4.7]; 90% [-2.7, +4.0] | 19/17 | 0.87 |
| right_aligned vs text (desc.) | -8.3 | [-13.7, -3.0] | 21/46 | 0.0031 |
| right_aligned vs concat (desc.) | +13.0 | [+7.7, +18.3] | 56/17 | <0.0001 |

**Verdicts:**
- Primary A is supported (predicted at 60%).
- Primary B is **equivalent** within ±5 points (TOST, 90% CI inside ±5; predicted at 45%).
- The pre-registered Holm correction across both models' Primary A is **not yet computable**: R-077 (the Qwen2.5 cell) did not run (see below). Primary A alone survives any Holm adjustment over two tests (0.0001 × 2).

**Integrity checks:**
- Replay gate: merge_concat equals real on all 300 questions.
- Every arm has exactly the 300 questions 100-399, all scored.
- Aggregator outputs scanned in every arm:
  - Nothing empty, no repetition loops, no CJK or other garbage.
  - Answers over 150 characters: 1-11 per arm (real and concat 11, reencode 7, right_aligned 5, text 1).

**Interpretation:**
- R-075's K = 4 picture on Qwen3-8B (n = 100: +8, p = 0.057) replicates at n = 300 on new questions and new children.
- Reencoding the children's text closes the K = 4 shortfall of right_aligned against text.
- right_aligned is significantly below text at K = 4 (-8.3), confirming R-058's shortfall on a second question set.

**What this does not show:**
- merge_reencode is not a KV-relay efficiency win: it encodes the same fresh tokens as the text arm (420 vs 420 at K = 4, R-075 update). The equivalence is "text plus caches equals text", not "cheaper than text".
- One model, one dataset, one seed. The 128-token cap truncates a child on about half the questions.

**Paper status:** usable as the second-model replication of the K = 4 reencode result. Pair it with R-077 when that runs, and keep the token-cost caveat next to it.

---

## R-080 Pre-registration: the R-077 replication on a second model (Qwen3-8B, K = 4, questions 100-399, new children)

**Status: pre-registered 2026-12-17, before any run. Cell `p2_fanin_k4_qwen3_8b_q100_n300` (branch `exp/acl-main-upgrades`); queue `run_followups2.ps1` steps 7 (10-question smoke gate, merge_concat == real) and 8; analysis `analyze_followups2.py --part 80`. Runs with the fixed loader (R-079).**

**Question:** does the K = 4 picture of R-075 on Qwen3-8B (n = 100: right_aligned 48, reencode 56, text 53; reencode vs right_aligned +8, p = 0.057) hold at n = 300, on the same questions as R-077's Qwen2.5 cell?

**Design:** Qwen3-8B, frozen settings (template b, 128-token cap; R-074 showed the cap does not explain the K = 4 gap), K = 4, questions 100-399 (300-399 lie outside the 0-299 test split, as in R-064 and R-077). Arms `real` (generates the children), `merge_concat` (replay gate: must equal real on every question), `merge_right_aligned`, `merge_reencode`, `real@text`. No `none` arm (not needed for any test; saves about 1.3 h).

**Primary A:** reencode vs right_aligned, exact McNemar, alpha 0.05. Also reported: Holm over the two models' Primary A (R-077 Qwen2.5 and this one). **Primary B (separate claim):** reencode vs real@text, equivalent within +-5 points (90% CI). **Descriptive:** right_aligned vs text (the K = 4 shortfall at n = 300 on a second model; R-058 had n = 100), right_aligned vs concat, share of questions where a child hit the cap.

**If the replay gate fails** on any question, the primaries are not interpreted until the cause is found.

**Predictions:** A supported (60%). B equivalent (45%). right_aligned below text by about 5 points (no test).

**Power:** as R-077: about 0.6 for a true +5 and 0.85 for +7 (A); about 0.5 at a true difference of 0 (B).

**Limits:** one dataset, one seed; the 128-token cap cuts off children on about half the questions (R-058), which R-074 found does not change the K = 4 arms.

---

## R-079 Correction (pre-registered 2026-12-17): the two-child loader bug in every K >= 3 merge arm, measured by rerunning question 27

**Status: pre-registered 2026-12-17, before the rerun. Fix: `harness/fanin_runner.py::saved_child_records` (branch `exp/acl-main-upgrades`). Cells `fix2c_*` (8 cells, question 27 only); queue `scripts/run_followups2.ps1` step 1; analysis `scripts/analyze_followups2.py --part 79`.**

**The bug (found 2026-12-17 while preparing R-077):** a question with fewer passage groups than K runs with fewer children; question 27 has 2 children at K = 3 and 4, so its real-arm row is `[child, child, aggregator]`. `load_saved_children` sliced `agents[:K]`, so every merge arm that replays saved children (merge_concat, merge_right_aligned, merge_reencode, and the pruned arms of Wave A) merged the **real aggregator's record (its prompt and its answer, 97-121 tokens) as a third child**. K = 2 cells are not affected. Affected: question 27 in every K >= 3 merge arm on questions 0-99 (R-058, R-061, R-074, R-075), and questions 239 and 276 in Wave A's K = 4 cells on questions 100-399 (R-068; question 466 is in the stage-1 questions 400-499). The text arm, the real arm and `none` are not affected (they do not replay). The replay gate (merge_concat == real) passed on question 27 anyway, so the gate did not catch it.

**Size bound before the rerun:** one question per n = 100 cell moves any arm by at most 1 point and any paired difference by at most 2; for the K = 4 primaries (R-074, R-075) question 27 is not a discordant pair today (both arms wrong on Qwen2.5 and Qwen3-8B, both right on Mistral).

**Procedure:** rerun question 27 with the fixed loader for every merge arm of every reported K >= 3 cell; swap the fixed rows in; recompute R-074 and R-075 with the same code (`analyze_followups.py`, wrapped). The fixed merge_concat must equal the real arm on question 27 (replay gate). Wave A's pruned arms are in `acl-next` and are not rerun: R-068 is reported with a sensitivity analysis that drops questions 239 and 276.

**Reading rule:** report the corrected numbers in place of the old ones in the paper. If any pre-registered verdict of R-058, R-061, R-074 or R-075 changes, say so in that entry.

**Prediction:** at most two of the 22 rerun outcomes change and no verdict changes (90%).

---

## R-078 Pre-registration: do two value fixes remove the 4-bit KIVI cost on Qwen3-8B?

**Status: pre-registered 2026-12-17, before any run of either arm. Code: `lakv/recursive_pipeline.py::quantize_child_kv` ("KMODE|VMODE" mixed modes, exact transmitted bytes from `half_bytes`), arms in `harness/fanin_arms.py::MERGE_ABLATE_ARMS`; cells `kivi_vfix_{qwen3_8b,qwen25}_n300`; queue `run_followups2.ps1` steps 5-6; analysis `analyze_followups2.py --part 78`.**

**Question:** R-076 put the Qwen3-8B 4-bit cost in the values (values-only 4-bit -4.3 points, keys-only 0.0). Two fixes: `merge_right_aligned_kivi_full` (KIVI's own recipe: K per channel, **V per token**, both 4-bit) and `merge_right_aligned_k4v8` (KIVI's 4-bit keys, values as int8 per head).

**Design:** HotpotQA test questions 0-299, K = 2, right_aligned, replaying the children of `kivi_fanin_{model}_n300`, so every arm pairs with that cell's bf16 `merge_right_aligned` and `merge_right_aligned_kivi`.

**Primary (Qwen3-8B):** `merge_right_aligned_k4v8` vs bf16, equivalent within +-5 points (90% paired bootstrap CI). **Secondary:** `kivi_full` vs bf16 (same test); `kivi_full` vs `kivi` (McNemar). **Descriptive:** Qwen2.5, both arms vs bf16; compression ratios from the logs (k4v8 is expected near 2.6x; kivi_full below KIVI's 3.97x, because per-token scales cost bytes).

**Prediction:** k4v8 equivalent (85%; it differs from the free keys-only arm only by int8 values, and int8 was free in R-076). kivi_full equivalent (45%; on the sequential chain, finding 5 in CLAUDE.md, V per token did not help).

**Power:** keys-only vs bf16 had 8 discordant pairs in 300, so if k4v8 behaves alike the 90% CI is about +-2 points and the test has high power (about 0.95).

**Limits:** one dataset, one seed, K = 2. Quantize-and-restore in one process; no transfer is timed.

---

## R-077 Pre-registration: does merge_reencode replicate on 300 new questions, and does it hold on Mistral?

**Status: pre-registered 2026-12-17, before any run. Cells `reencode_k4_qwen25_q100_n300` (questions 100-399), `reencode_k{3,4}_mistral_n100` (branch `exp/acl-main-upgrades`); children imported from `LAKV_wt\acl-next` (Wave A's `wavea_confirm_p20_k4_qwen25` real arm) and `LAKV_wt\acl-batch3` (`p2_fanin_k{3,4}_mistral_n100` real arms) by `scripts/import_saved_children.py` (backup `LAKV_backup\import_children_20261217_101842`); queue `run_followups2.ps1` steps 2-4; analysis `analyze_followups2.py --part 77`. These runs use the fixed loader (R-079).**

**Question:** R-075's primary (reencode beats right_aligned at K = 4 on Qwen2.5, +12 points, p = 0.017) was on n = 100. Does it replicate on 300 other questions? And is reencode equivalent to text, which is what the token accounting below says it should be?

**What reencode is (measured from the logs, 2026-12-17):** the reencode aggregator encodes exactly the text arm's fresh tokens (Qwen2.5 K = 4: 512.3 vs 512.2; Qwen3-8B K = 4: 420.0 vs 419.9) **plus** the children's caches (about 2,400-2,500 relayed slots). So reencode = the text arm + the caches. It saves no prefill against text; it can only add something if the caches add information.

**Design:** Qwen2.5, K = 4, questions 100-399. Arms `merge_reencode` and `merge_concat` (the replay gate: it must equal Wave A's real arm on every question), paired with Wave A's `merge_right_aligned`, `real@text`, `real` and `none` on the same questions.

**Primary A (confirmatory):** reencode vs right_aligned, exact McNemar, alpha 0.05; supported if positive and p < 0.05. **Primary B (confirmatory, a separate claim, no correction across A and B):** reencode vs real@text, equivalent within +-5 points (90% CI). **Sensitivity:** A without questions 239 and 276 (Wave A's right_aligned rows there carry the R-079 bug). **Descriptive:** Mistral K = 3/4 (questions 0-99) reencode vs right_aligned and vs text, with the R-079 fixed rows; replay gates.

**If the replay gate fails** on any question, the primaries are not interpreted until the cause is found.

**Predictions:** A supported (65%; expect shrinkage from +12). B equivalent (40%; the R-075 point estimates vs text were -2 to +5, and the test needs a tight interval).

**Power:** A: about 0.6 for a true +5 points and about 0.85 for +7 at n = 300. B: about 0.5 if the true difference is 0.

**What this can and cannot show:** if B holds, the paper says "at K = 4, re-encoding the children's text recovers text-relay accuracy; the merged caches add nothing measurable on top". That is a statement about text, not a KV-relay win. Questions 300-399 are outside the 0-299 test split (as in R-064).

---

## R-076 KIVI ablation on Qwen3-8B (R-073 result): int8 is free; the 4-bit cost sits in the values, not the keys (my prediction was wrong)

**Run:** `LAKV_wt\acl-main-upgrades`, queue `scripts/run_followups.ps1` step 5 (121 min, passed `verify_followups.py`), cell `kivi_ablate_qwen3_8b_n300`, questions 0-299, K = 2, paired with `kivi_fanin_qwen3_8b_n300`. Analysis: `python scripts/analyze_followups.py --part 73`. Backup: `LAKV_backup\followups_20261215_0737\step05_kivi_ablate_qwen3_8b`. Pre-registration: R-073 (unchanged).

| right_aligned arm (Qwen3-8B, n=300) | Accuracy | vs bf16 | p (McNemar) | Verdict |
|---|---|---|---|---|
| bf16 | 58.0 | - | - | - |
| int8 | 58.3 | +0.3 [0.0, +1.0] | 1.0 (1/0 discordant) | **equivalent within 5 pp (primary)** |
| KIVI keys only 4-bit | 58.0 | 0.0 [-2.0, +2.0] | 1.0 (4/4) | equivalent |
| KIVI values only 4-bit | 53.7 | -4.3 [-8.3, -0.7] | 0.041 (11/24) | not shown equivalent |
| full KIVI (from R-070) | 53.0 | -5.0 [-9.0, -1.0] | 0.024 | cost |

**Result:** int8 is equivalent to bf16, so the cost is a 4-bit effect. By the pre-registered rule the cost is **in the values** (vonly significantly below, konly equivalent). The vonly drop (-4.3) is almost the whole full-KIVI drop (-5.0).

**Prediction check:** I predicted the keys (about 55%). That was wrong. The Qwen3 key-norm story is not supported as the cause of this cost.

**Does not show:** the localization rests on one significant p (0.041, not corrected, descriptive per the pre-registration) and a 4.3-point effect at n=300; vonly vs konly was not tested directly. One model, one dataset, one seed, K=2. The isolation arms measure the effect of the restored values only; their byte counts are those of the full quantization. Why values (V is quantized per head in KIVI; K per channel) is a hypothesis, not tested.

**Paper status:** supports a narrower claim: "4-bit KIVI on fan-in is free on Qwen2.5 and costs about 5 points on Qwen3-8B, almost all in the values; 8-bit is free on both." A per-token or per-channel V variant is the obvious fix to test.

---

## R-075 merge_reencode at K = 3 and K = 4 (R-072 result): it beats right_aligned at K = 4 on Qwen2.5 and is at parity with text on all four cells

**Run:** same queue, steps 1-4 (16-25 min each, all passed verification), cells `reencode_k{3,4}_{qwen25,qwen3_8b}_n100`, questions 0-99, replaying the children of `p2_fanin_k{K}_{model}_n100`. Analysis: `--part 72`. Backup: `LAKV_backup\followups_20261215_0737\step01..04`. Pre-registration: R-072.

| Accuracy, n=100 | none | real (concat) | right_aligned | **reencode** | text |
|---|---|---|---|---|---|
| Qwen2.5 K=3 | 22 | 41 | 40 | **49** | 48 |
| Qwen2.5 K=4 | 22 | 25 | 37 | **49** | 51 |
| Qwen3-8B K=3 | 24 | 55 | 56 | **64** | 59 |
| Qwen3-8B K=4 | 24 | 35 | 48 | **56** | 53 |

**Primary (Qwen2.5, K=4, reencode vs right_aligned):** +12.0 pp, 95% CI [+3.0, +21.0], 17/5 discordant, exact McNemar **p = 0.0169. SUPPORTED.** I had predicted about 40% that it would pass; it did.

**Secondary (descriptive, no correction):**
- reencode vs right_aligned: Qwen2.5 K=3 +9.0 [0.0, +18.0] p=0.093; Qwen3-8B K=3 +8.0 [+1.0, +16.0] p=0.077; Qwen3-8B K=4 +8.0 [+1.0, +15.0] p=0.057. All positive, none significant alone.
- reencode vs text: +1.0 / -2.0 / +5.0 / +3.0 pp (K=3 Qwen2.5 / K=4 Qwen2.5 / K=3 Qwen3 / K=4 Qwen3); non-inferior within -8 pp on three of four. **Qwen2.5 K=4 is not shown non-inferior** (95% CI [-10.0, +6.0], lower end below -8) although the point estimate is only -2.
- reencode vs real (concat): +24.0 pp at Qwen2.5 K=4 (p<0.0001), +21.0 at Qwen3-8B K=4 (p<0.0001), +9.0 at Qwen3-8B K=3 (p=0.049).

**Reading:** the K>=3 collapse is largely a cache-position problem that re-reading the children's conclusions as text repairs: reencode lands near text everywhere, while concat and right_aligned fall away as K grows.

**Does not show:** (1) reencode is **not free**: it adds the children's outputs as extra tokens (R-014: about 330 at K=2), and the cost at K=3/4 is not recorded in these result rows, so I have not computed it; do not claim a speed or token saving. (2) It is partly a hybrid with the text route, so "KV relay matches text at K=4" must be stated as "with the children's text re-encoded". (3) n=100, so only the one pre-registered primary is confirmatory; the rest are descriptive. One dataset, one seed, two models; Mistral not run.

**Paper status:** the best fix for the K=4 limit so far. Needs an n=300 replication and a token-cost accounting before being a headline.

**Update 2026-12-17 (token cost, from the per-question logs; and a bug):** the reencode aggregator encodes the same fresh tokens as the text arm (Qwen2.5 K=3/4: 428/512 vs 428/512; Qwen3-8B K=3/4: 357/420 vs 356/420), plus all the children's caches; right_aligned encodes 109-119 fresh tokens. So reencode is "text plus caches": it saves no prefill against text, and its parity with text says the caches add nothing measurable once the children's text is present. The reading above ("a cache-position problem that re-reading the text repairs") stands, but the paper must not describe reencode as a KV-relay result. Separately, question 27 (two children) carried the R-079 loader bug in every arm here except text; R-079 reruns it. Replication on 300 new questions: R-077.

---

## R-074 K = 4 with the child cap raised to 512 (R-071 result): the shortfall against text persists; the cap was not the cause

**Run:** same queue, steps 6-8 (smoke gate passed; Qwen3-8B 121 min, Mistral 60 min, both passed verification), cells `ctrl512_fanin_k4_{qwen3_8b,mistral}_n100`, questions 0-99. Analysis: `--part 71`; 128-token references `p2_fanin_k4_qwen3_8b_n100` and (Mistral) `LAKV_wt\acl-batch3`. Replay gate (`merge_concat` == `real`): OK on both. Pre-registration: R-071.

| Accuracy, K=4, n=100 | cap | real | concat | right_aligned | text | children hit cap |
|---|---|---|---|---|---|---|
| Qwen3-8B | 128 | 35 | 35 | 48 | 53 | 48% |
| Qwen3-8B | 512 | 34 | 34 | 47 | 53 | 1% |
| Mistral | 128 | 19 | 19 | 26 | 34 | 11% |
| Mistral | 512 | 19 | 19 | 26 | 34 | 0% |

**Primary (right_aligned vs text at 512, non-inferior if lower 95% CI end > -8):**
- Qwen3-8B: -6.0 pp [-15.0, +3.0], p=0.263, **not non-inferior** (128: -5.0).
- Mistral: -8.0 pp [-16.0, 0.0], p=0.096, **not non-inferior** (128: -8.0, identical).
- Holm p over models: 0.263 / 0.193. **The shortfall persists at 512 on both models.** This matches my prediction (about 60% that it would persist on at least one model).

**Descriptive:** raising the cap removed almost all cut-off children (Qwen3-8B 48% to 1%) and moved right_aligned by -1 point and text by 0; Mistral's arms are unchanged (0/0 discordant on right_aligned and on text). right_aligned still beats concat at 512 on Qwen3-8B (+13.0 [+4.0, +22.0], p=0.011); on Mistral +7.0 [0.0, +15.0], p=0.119.

**Reading:** the K=4 loss is not a token-cap artefact. Cut-off children were common on Qwen3-8B but fixing that changes nothing, so the K=4 drop belongs to the merge, not the length limit. This also removes the cap as a caveat on R-058/R-061 for these two models.

**Does not show:** the shortfall against text is "not shown non-inferior", not "shown inferior"; the intervals include 0 (Qwen3-8B) or touch it (Mistral). n=100, one seed, one dataset. No K=2 cell at 512, so the K-scaling slope at 512 is not measured.

**Paper status:** use as a control sentence in the K=4 limitation: "raising the child cap to 512 tokens does not close the gap". Pair with R-075 (reencode does).

---

## Wave A step 7 (attention entropy, Qwen2.5-7B, n=50, questions 100-149; descriptive, no pre-registered test)

Files: `LAKV_wt\acl-next\results\fanin_attention\*_k{2,4}_q100.summary.json`; backup `LAKV_backup\acl_wave_a_20261215_0737`. Share of the aggregator's attention on each child's keys: at K=2, concat gives child0/child1 = 0.22/0.32 (own tokens 0.45); right_aligned gives 0.29/0.29 (own 0.42). At K=4, concat gives 0.12/0.13/0.13/0.19 (own 0.43): a recency tilt toward the last child that right-alignment equalises at K=2. Attention to a child is about the same whichever child holds the gold passage (e.g. concat K=2: gold in child0 0.227/0.310, gold in child1 0.221/0.336), so the model's attention mass does not find the useful child. This is a mass-on-keys statistic, not a causal result; I have not checked the K=4 right_aligned row or run any test. Not paper-ready.

---

## R-073 Pre-registration: why does 4-bit KIVI cost 5 points on Qwen3-8B? int8, keys-only and values-only ablation

**Status: pre-registered 2026-12-14, before any run of any ablation arm. Code: `LAKV_wt\acl-main-upgrades` (branch `exp/acl-main-upgrades`), `harness/fanin_arms.py::MERGE_ABLATE_ARMS`, `lakv/recursive_pipeline.py::quantize_child_kv`; queue `scripts/run_followups.ps1` (step 5); analysis `scripts/analyze_followups.py --part 73`.**

**Question:** R-070 found that 4-bit KIVI costs 5.0 pp (p = 0.0237, Holm 0.0474) in right_aligned fan-in on Qwen3-8B and nothing on Qwen2.5. Is that a bit-width effect, and does it sit in the keys or the values?

**Cell:** `kivi_ablate_qwen3_8b_n300`, HotpotQA test questions 0-299, K = 2. It replays the children saved by `kivi_fanin_qwen3_8b_n300` (same model, same settings), so every arm is paired with that cell's `merge_right_aligned` (bf16) and `merge_right_aligned_kivi` on the same 300 questions. All three arms right-align; each child is quantized alone and restored before the merge.

**Arms:** `merge_right_aligned_int8` (uniform 8-bit, per head); `merge_right_aligned_kivi_konly` (the full KIVI quantization is applied, but only the keys are replaced by their restored values, the values stay bf16); `merge_right_aligned_kivi_vonly` (the reverse). The byte counts logged for the two isolation arms are those of the full quantization and do not describe a transmitted message.

**Primary:** `merge_right_aligned_int8` vs `merge_right_aligned` (bf16), equivalence within +-5 points (90% paired bootstrap CI). Equivalent: "the cost is a 4-bit effect". Not shown equivalent: reported as such, with the interval.

**Secondary (localization, descriptive):** `..._konly` and `..._vonly` each vs bf16, exact McNemar and bootstrap CIs. Rule: the cost is "in the keys" if konly is significantly below bf16 (p < 0.05) and vonly is equivalent within 5 points; "in the values" for the reverse; "in both halves" if both are significantly below; otherwise "not localized". No correction across the two (descriptive).

**Prediction (written before the run):** int8 equivalent; the cost sits in the keys (Qwen3 applies a norm to the keys, so a rounding error in them moves the attention logits). I hold this at about 55%, not higher.

**Power:** at n = 300 and about 10% discordance, the chance that a true zero difference passes the 5-point equivalence test is about 0.75. A 4-bit effect of 5 points is at the edge of what n = 300 resolves, so "not localized" is a likely outcome.

**Limits:** one model, one dataset, one seed, K = 2. The ablation separates keys from values but not channels or layers. Quantize-and-restore in one process; no transfer is measured.

---

## R-072 Pre-registration: does merge_reencode fix the K = 3 and K = 4 fan-in loss?

**Status: pre-registered 2026-12-14, before any run of a reencode arm at K = 3 or 4. Cells `reencode_k{3,4}_{qwen25,qwen3_8b}_n100` (branch `exp/acl-main-upgrades`); queue `scripts/run_followups.ps1` (steps 1-4); analysis `scripts/analyze_followups.py --part 72`.**

**Question:** right_aligned drops significantly from K = 2 to K = 4 on three models (R-043, R-058, R-061), and pruning each child did not fix it (R-068). `merge_reencode` (the concatenated cache, plus the children's outputs re-encoded after it) matched right_aligned at K = 2 (R-013, R-016) but has never been run at K = 3 or 4. Does it hold up as the number of children grows?

**Design:** HotpotQA test questions 0-99. Each cell has only the `merge_reencode` arm and replays the children logged by the real arm of `p2_fanin_k{K}_{model}_n100` (same model, settings and K), so it pairs question by question with that cell's `real`, `merge_concat`, `merge_right_aligned`, `real@text` and `none`.

**Primary (the only confirmatory test):** Qwen2.5, K = 4: `merge_reencode` vs `merge_right_aligned`, exact two-sided McNemar, alpha = 0.05. Supported if the difference is positive and p < 0.05.

**Secondary (descriptive, no correction):** the same contrast on Qwen3-8B at K = 4 and on both models at K = 3; `merge_reencode` vs `real@text` (non-inferior if the lower end of the 95% CI is above -8 points, as in R-058); `merge_reencode` vs `real`.

**Prediction (before the run):** reencode is at least as good as right_aligned at K = 4, because it re-reads the children's conclusions as text instead of relying on cache positions; I do not expect it to pass the primary test at n = 100 (about 40% chance). A positive point estimate with p above 0.05 will be reported as "not shown".

**Power:** at n = 100 only differences of about 12 points or more are detectable at 80% power. Most of these contrasts will be underpowered by design; the cells are cheap (about 0.6 h each) and a positive result would be followed by an n = 300 cell.

**Disclosures:** `merge_reencode` adds the children's outputs as extra tokens, so it is not a free repair (about 330 tokens at K = 2, R-014); the token cost at K = 3 and 4 is reported from the logs. K = 4 on Qwen3-8B has its children capped at 128 tokens (see R-071).

**Limits:** one dataset, one seed, n = 100.

---

## R-071 Pre-registration: is the K = 4 drop of right_aligned a token-cap artefact? K = 4 with the child cap raised from 128 to 512

**Status: pre-registered 2026-12-14, before any run. Cells `ctrl512_fanin_k4_{qwen3_8b,mistral}_n100` (branch `exp/acl-main-upgrades`); queue `scripts/run_followups.ps1` (steps 6-8); analysis `scripts/analyze_followups.py --part 71`.**

**Question:** on Qwen3-8B the children hit the 128-token cap on 37% of questions at K = 2 and about half at K = 3 and 4 (R-058). Mistral's frozen cap is also 128. Part of the K = 4 drop could be cut-off children. (Qwen2.5's frozen cap is 448 and its children hit it on 1 of 300 questions, so it is not tested here.)

**Design:** HotpotQA test questions 0-99, K = 4. Arms `real`, `merge_concat`, `merge_right_aligned`, `real@text`, with every agent allowed 512 new tokens (all other frozen settings unchanged). The 128-token reference cells are `p2_fanin_k4_{model}_n100` (Qwen3-8B in this worktree, Mistral in `LAKV_wt\acl-batch3`) on the same questions.

**Primary, per model (Holm over the two):** `merge_right_aligned` vs `real@text` at 512, non-inferiority margin -8 points (the lower end of the 95% paired-bootstrap CI above -8). Reading rule: if the 512 gap is non-inferior and the 128 gap was not, "the K = 4 shortfall against text closes with the larger cap"; if the 512 gap is still not non-inferior, "the shortfall persists at 512"; if the 128 gap was already within the margin, "no shortfall to explain on this model".

**Descriptive:** right_aligned and text at 512 vs 128 (McNemar); right_aligned vs concat at 512; the share of questions where a child hit its cap, 128 vs 512; the replay gate (`merge_concat` equals `real`).

**Prediction (before the run):** the shortfall narrows but does not close (about 60% that it persists on at least one model). The text arm also gets 512 tokens, so a cap effect that hits both arms equally would not change their gap.

**Why the comparison is to text and not to K = 2:** there is no K = 2 fan-in cell at 512 tokens, so a K = 2-to-K = 4 comparison at 512 is not available; this design answers whether the right_aligned-versus-text shortfall survives a larger cap, not whether the K-scaling slope does.

**Power:** n = 100; a gap near -10 points will often give an interval too wide to call either way, and then the result is reported as "not shown".

**Limits:** one dataset, one seed, two models. The 128 and 512 cells are separate runs on the same questions 0-99, so the paired comparison between them is valid, but the children differ in length by design.

---

## R-070 KIVI 4-bit x right-aligned fan-in (R-067 result): quantization is free on Qwen2.5 but costs 5 points on Qwen3-8B; order invariance survives on both

**Run:** `LAKV_wt\acl-main-upgrades` (branch `exp/acl-main-upgrades`, commit 8fba016), queue `scripts/run_kivi_fanin.ps1`, finished 13 Dec (cell files last written 15:21 Qwen2.5 and 19:36 Qwen3-8B). Cells `kivi_fanin_qwen25_n300` and `kivi_fanin_qwen3_8b_n300`, HotpotQA test questions 0-299, K = 2, frozen settings, `B_int4_kivi` applied to each child's cache before the merge (compression ratio 3.97x on both). Analysis: `python scripts/analyze_kivi_fanin.py` (CPU only, loads no model). Backup: `LAKV_backup\kivi_fanin_20261212_0738`. Pre-registration: R-067 (unchanged).

| Arm | Qwen2.5-7B EM | Qwen3-8B EM |
|---|---|---|
| real | 35.3 | 46.3 |
| merge_concat (replay gate) | 35.3 | 46.3 |
| merge_right_aligned (bf16) | 48.7 | 58.0 |
| merge_right_aligned_rev (bf16) | 49.0 | 57.7 |
| merge_concat_kivi | 35.7 | 46.3 |
| **merge_right_aligned_kivi** | **49.7** | **53.0** |
| merge_right_aligned_kivi_rev | 50.7 | 53.0 |

**Primary (kivi vs bf16 right_aligned, TOST +-5 pp, 90% CI):**
- **Qwen2.5:** +1.0 pp, 95% CI [-1.7, +4.0], 90% CI [-1.3, +3.3], discordant 11/8, exact McNemar p = 0.648. **Equivalent: PRESERVED.**
- **Qwen3-8B:** -5.0 pp, 95% CI [-9.0, -1.0], 90% CI [-8.3, -1.7], discordant 12/27, exact McNemar p = 0.0237. Not shown equivalent.
- **Holm over the two models:** Qwen3-8B 0.0474, Qwen2.5 0.648. Under R-067's rule Qwen3-8B is **COST (significantly worse)**. The Holm p is just under 0.05, so this verdict is marginal.

**Order invariance (forward kivi vs reversed kivi):**
- Qwen2.5: -1.0 pp, 90% CI [-2.3, 0.0], discordant 1/4, p = 0.375, equivalent. Same answer 97.0% (kivi) vs 98.3% (bf16 pair), a drop of 1.3 points, inside the 3-point limit. **Commutes.**
- Qwen3-8B: 0.0 pp, 0 discordant, equivalent. Same answer 99.3% in both. **Commutes.**

**Secondary (descriptive):**
- Right-aligning still helps after quantization: kivi right_aligned vs kivi concat is +14.0 pp on Qwen2.5 (95% CI [+9.0, +19.0], 53/11, p < 1e-6) and +6.7 pp on Qwen3-8B ([+2.3, +11.0], 31/11, p = 0.0029).
- The right_aligned gain over concat is +13.3 pp (Qwen2.5) and +11.7 pp (Qwen3-8B) in bf16, so the gain shrinks by about 5 points on Qwen3-8B after quantization.
- `merge_concat_kivi` vs `merge_concat`: +0.3 pp (p = 1.0) and 0.0 pp (p = 1.0). Quantization does nothing to concat, which sits at the `real` level anyway.

**Integrity checks:**
- 300 rows in every arm of both cells, one git commit (8fba016) throughout.
- The replay gate holds: `merge_concat` equals `real` on both models (35.3 / 46.3).
- `hit_limit` flags are identical across all seven arms of a cell (Qwen2.5: 1/300; Qwen3-8B: 107/300), which fits the arms replaying the same saved children. So the Qwen3-8B truncation affects every arm equally and does not drive the kivi-vs-bf16 gap. I did not read raw outputs for this entry.

**Interpretation:** on Qwen2.5 a 4-bit KIVI cache loses nothing in right_aligned fan-in at n = 300. On Qwen3-8B it loses 5 points, which is the edge of what the test can resolve. The Qwen3-8B 90% CI [-8.3, -1.7] excludes zero but also reaches inside the 5-point margin, so the true cost is between about 2 and 8 points. Reversing the child order stays harmless after quantization on both models, as predicted by construction.

**Does not show:** that KIVI is free in general; the two models disagree. It does not show why Qwen3-8B suffers more (no mechanism tested; Qwen3-8B also has the 36% limit-hit rate in its children). One dataset, one seed, K = 2, quantize-and-restore in one process, no transfer measured.

**Paper status:** usable as a two-model result with the split stated plainly: "preserved on Qwen2.5, a 5-point cost on Qwen3-8B (Holm p = 0.047)". Do not state it as "KIVI preserves right_aligned".

---

## R-069 Wave C, GSM8K half (R-065 parts 1 and 2): cache and text relay give the same answers; a wrong cache leaves the direct-answer floor; masking recovers Qwen2.5 from zero-fill but not fully

**Run:** `LAKV_wt\acl-wave-c` (branch `exp/acl-wave-c`, commit 976221c), queue `run_acl_wave_c.ps1`, steps 2-5 finished 13 Dec 11:29 (queue log: step 3 969.6 min, step 4 150.6 min, step 5 219.4 min). Cells `b1_gsm8k_{qwen25,qwen3_8b}_n300` and `c1_gsm8k_{intact,zeroed10,masked10}_{qwen25,qwen3_8b}_n100`. GSM8K test, questions 0-299 (zero-key: 0-99); donors are questions 300-399. Qwen2.5-7B (template v2_neutral_c) and Qwen3-8B (v2_neutral_b, thinking off), greedy, 512 new tokens per agent, passage-free: every agent sees the whole question. Exact two-sided McNemar, 10,000 paired bootstrap resamples (seed 0). Analysis done in scratch scripts on the finished cells (not committed) using `lakv.acl_stats.compare_paired`; there is still no `analyze_wave_c.py`.

### Part 1: content-matched chain (n = 300)

| Arm | Qwen2.5 EM (scored) | Qwen3-8B EM (scored) |
|---|---|---|
| real (cache) | 91.3 (274/300) | 93.0 (279/300) |
| real@text | 91.3 (274/300) | 93.0 (279/300) |
| wrong (cache) | 25.4 (75/295) | 32.4 (97/299) |
| wrong@text | 25.1 (74/295) | 32.8 (98/299) |

| Paired test | Qwen2.5 | Qwen3-8B |
|---|---|---|
| **Primary:** real vs real@text, diff [95% CI] (90% CI), discordant, p | 0.0 [-1.0, +1.0] ([-0.7, +0.7]), 1/1, p = 1.0 | 0.0 [0.0, 0.0] ([0.0, 0.0]), 0/0, p = 1.0 |
| Per-question agreement real vs real@text | 298/300 | 300/300 |
| Secondary: wrong vs wrong@text (90% CI) | +0.3 [0.0, +1.0] ([0.0, +1.0]), 1/0, p = 1.0 | -0.3 [-1.7, +0.7] ([-1.3, +0.7]), 1/2, p = 1.0 |
| real vs wrong, diff [95% CI], discordant, p | +65.8 [+60.3, +71.2], 195/1, p = 3.9e-57 (n = 295) | +60.5 [+54.5, +66.6], 186/5, p = 1.3e-48 (n = 299) |
| real@text vs wrong@text | +66.1 [+60.7, +71.5], 195/0, p = 4.0e-59 | +60.2 [+54.2, +66.2], 185/5, p = 2.6e-48 |

Holm over the two channels within a cell: every real-vs-wrong adjusted p is below 1e-45.

**Pre-registered verdicts (R-065):**
- **Primary (real vs real@text equivalent within ±5, 90% CI): met in both cells.** Real is above 90% in both, so the pre-registered ceiling caveat applies: there was little room to differ. The agreement figures (298/300, 300/300) are reported for that reason.
- **Secondary (wrong vs wrong@text equivalent):** met in both cells (90% CIs inside ±5).
- **Secondary (real vs wrong):** significant in both cells and both channels.
- The claim "same answers through either channel on a non-retrieval task" needs all four cells (GSM8K and MMLU-Pro, both models). Two of four are in.

**Donor match (wrong arms):** Qwen2.5 295/300 matched; unmatched qids 55, 56, 79, 269, 285 (four at hop 1, 285 at hop 2: "no donor within 5% of the target length in both channels"), the same five in both channels. Qwen3-8B 299/300; unmatched qid 56 (hop 1). Skipped before any model call, left out of every wrong-arm comparison; both are far below the 25% limit. Real got qid 56 right on both models. Eligible donors per hop: median 12 (range 1-22) on Qwen2.5, median 10 (range 1-23) on Qwen3-8B; 590/590 donor cache rebuild checksums matched on Qwen2.5; no question was its own donor.

**Donor-copy check (do the wrong arms just repeat the donor's answer?):** matched each incorrect answer to the gold answer of the hop-1 and hop-2 donor questions (GSM8K gold from the local `openai/gsm8k` cache), against a chance level of "equals a random donor-pool gold".

| Arm | Incorrect | Equals hop-2 donor gold | Equals hop-1 donor gold | Either | Chance |
|---|---|---|---|---|---|
| Qwen2.5 wrong | 220 | 4 (1.8%) | 3 (1.4%) | 7 (3.2%) | 1.0% |
| Qwen2.5 wrong@text | 221 | 4 (1.8%) | 3 (1.4%) | 7 (3.2%) | 1.0% |
| Qwen3-8B wrong | 202 | 4 (2.0%) | 1 (0.5%) | 5 (2.5%) | 1.0% |
| Qwen3-8B wrong@text | 201 | 4 (2.0%) | 0 (0.0%) | 4 (2.0%) | 1.0% |

The excess over chance is 1-2 points on 4-7 answers; it is not evidence of leakage and not what produces the floor. All incorrect answers were numeric.

**Truncation, parse failures, refusals (questions 0-299, any agent at 512 tokens):** Qwen2.5 real 17 (5.7%), real@text 16 (5.3%), wrong 19 (6.3%), wrong@text 19 (6.3%); Qwen3-8B real 24 (8.0%), real@text 24 (8.0%), wrong 28 (9.3%), wrong@text 26 (8.7%). The first agent hits the cap most (16 / 24 questions); the Finalizer never did. No empty parsed answer in any arm, no unclosed `<think>`, and a regex for refusal phrases (my own, not validated) matched nothing. On Qwen3-8B, truncated questions were mostly right under real (19/24) but almost all wrong under wrong (2/28); not investigated.

### Part 2: zero-key check (n = 100, questions 0-99)

| Model | intact | none | zeroed10 | masked10 |
|---|---|---|---|---|
| Qwen2.5 | 89.0 | 31.0 | 38.0 | 71.0 |
| Qwen3-8B | 94.0 | 29.0 | 82.0 | 81.0 |

| Paired test (diff, 95% CI, discordant, p) | Qwen2.5 | Qwen3-8B |
|---|---|---|
| intact vs none (reported first, as pre-registered) | +58.0 [+48, +68], 59/1, p = 1.1e-16 | +65.0 [+55, +75], 67/2, p = 8.2e-18 |
| intact vs zeroed10 | +51.0 [+41, +61], 52/1, p = 1.2e-14 | +12.0 [+5, +20], 14/2, p = 0.0042 |
| **Primary (Qwen2.5): masked10 vs zeroed10** | **+33.0 [+22, +44], 37/4, p = 1.0e-07** | +1.0 [0, +3], 1/0, p = 1.0 |
| intact vs masked10 | +18.0 [+10, +26], 19/1, p = 4.0e-05 | +13.0 [+6, +21], 15/2, p = 0.0024 |
| zeroed10 vs none | +7.0 [-3, +18], 18/11, p = 0.27 | +53.0 [+42, +63], 55/2, p = 2.3e-14 |
| masked10 vs none | +40.0 [+29, +50], 42/2, p = 1.1e-10 | +52.0 [+41, +62], 54/2, p = 4.4e-14 |

**Pre-registered verdicts:**
- **Primary (Qwen2.5, masked10 beats zeroed10): confirmed**, +33 pp, p = 1.0e-07. Zero-filling 10% of the cache slots takes Qwen2.5 from 89% to 38%, which is not distinguishable from no cache (zeroed10 vs none +7, p = 0.27). Masking those slots restores 33 of the 51 points lost.
- **Prediction (Qwen3-8B, zeroed10 about masked10): held**, 82 vs 81, +1 [0, +3]. n = 100 is too small to promise equivalence at ±5, as pre-registered; the 95% CI does lie inside ±5.
- The pre-registered worry (the receiver can answer from the question alone, so relay damage might matter less) did not apply on Qwen2.5: intact vs none is +58 and zeroing nearly removes that.

**Direct-answer floor:** `none` is 31.0 / 29.0; the wrong arms (25-33%) sit in the same range. The receiver reads the whole question and the Finalizer is told to output only a number, so a cache with no usable reasoning leaves roughly what the model gets without a worked chain. The `none` arm is in the zero-key cells only (n = 100), not in the n = 300 chain cells.

**What this does not show:**
- Masking does not remove the whole zero-fill cost. A gap of 18 (Qwen2.5) and 13 (Qwen3-8B) points to intact remains after masking. The reading that this is information lost with the dropped 10% of slots is plausible but untested: no arm separates lost content from other effects of the mask, and the zeroed slots are the last 10% of the relayed cache at each hop, not specifically "math tokens". Do not cite it as established.
- The two n = 300 cells are above 90% on real, so equivalence there says little about how the channels compare when the task is harder; MMLU-Pro cells are not run yet.
- The wrong-arm floor on Qwen3-8B (32.4%) is higher than on Qwen2.5 (25.4%); not tested whether that difference is real.
- One dataset, two models, one seed, templates tuned on HotpotQA.
- GSM8K gold with thousands separators was fixed in scoring (R-065 disclosure): qids 146, 201, 230, 249 are in 0-299, none in 0-99.

**Paper status:** supports "relay channel does not matter for answers on a passage-free task" (2 of 4 cells) and extends the zero-fill sensitivity pattern (R-007) to GSM8K. Not final until the MMLU-Pro half is in.

---

## R-068 Wave A (R-064) result: pruning each child's cache by 20% does not recover right_aligned at K = 4 on Qwen2.5 (primary +1.0 pp, p = 0.69)

**Run:** `LAKV_wt\acl-next`, queue `run_acl_wave_a.ps1 -StopAfter 4`, finished 12 Dec 01:23. Cells `wavea_dev_k4_qwen25` (stage 1) and `wavea_confirm_p20_k4_qwen25` (stage 2). Analysis: `python scripts/analyze_wave_a.py confirm` (read-only; selection was `select`, `results/wave_a/selected_p.json`). Qwen2.5-7B-Instruct, HotpotQA, K = 4, frozen settings. Exact two-sided McNemar, 10,000 paired bootstrap resamples. All as pre-registered in R-064.

**Stage 1 (selection only, not evidence; questions 400-499, n = 100):** merge_concat 19.0, merge_right_aligned 30.0; pruned 10/20/30 concat 21.0 / 24.0 / 21.0; pruned 10/20/30 right_aligned 31.0 / 33.0 / 33.0. Tie rule gives **p = 20%**.

**Stage 2 (questions 100-399, n = 300):**

| Arm | Accuracy |
|---|---|
| real@text | 46.7 |
| merge_pruned20_right_aligned | 28.0 |
| merge_right_aligned | 27.0 |
| merge_pruned20_concat | 25.0 |
| merge_random20_right_aligned | 24.0 |
| none | 20.3 |
| merge_concat | 19.7 |
| real | 19.7 |

| Test | Difference [95% CI] | Discordant | p |
|---|---|---|---|
| **Primary:** pruned20 vs full right_aligned | +1.0 [-2.3, +4.3] | 14 / 11 | 0.69 |
| S1: pruned concat vs pruned right_aligned | -3.0 [-7.7, +1.7] | 20 / 29 | 0.25 (Holm 0.25) |
| S2: pruned concat vs full concat | +5.3 [+2.0, +9.0] | 22 / 6 | 0.0037 (Holm 0.0074) |
| Specificity: pruned vs random20 right_aligned | +4.0 [+0.3, +8.0] | 23 / 11 | 0.058 |
| Descriptive: pruned right_aligned vs text | -18.7 [-24.0, -13.3] | 11 / 67 | < 0.0001 |
| Descriptive: pruned right_aligned vs none | +7.7 [+2.3, +13.0] | 46 / 23 | 0.0076 |
| Descriptive: full right_aligned vs text | -19.7 [-25.0, -14.3] | 10 / 69 | < 0.0001 |

**Verdict: the primary hypothesis failed** (needed a positive difference with p < 0.05; got +1.0, p = 0.69). The specificity condition cannot be met either. Removing 20% of each child's context (keeping the first 8 tokens, the top-attended tokens and the whole answer region) does not move right_aligned at K = 4. This argues against the idea that extra context tokens or distractor text in the children are what pull right_aligned down at K = 4.

**What it does show:** pruning 20% does help plain concat (+5.3, Holm 0.0074), but the pruned concat is still below pruned right_aligned (S1 not significant) and about 22 points below text. So the K = 4 gap to text (about 19 points for every KV merge) is not closed by pruning.

**What it does not show:**
- It does not rule out all context effects: one p (20%), one model, one selector (R-038 attention), n = 300. Power for +5 pp was 0.46, so a true effect of a few points is not excluded (CI -2.3 to +4.3).
- It does not identify the cause of the K = 4 drop. R-064 said this design cannot isolate RoPE position collision, and that remains open.
- The `real` arm (19.7) equals `merge_concat` (19.7) as the replay gate requires, and is no better than `none` (20.3).
- The pruned-vs-random contrast (+4.0, p = 0.058) is borderline; do not cite it as attention-guided selection beating random.

**Not run (cancelled by the user, 12 Dec):** Qwen3-8B K = 4 confirmation (`wavea_confirm_p20_k4_qwen3_8b`) and the K = 3 cells (`wavea_k3_p20_*`). The R-064 Qwen3-8B check was pre-registered as likely uninformative (5 points of headroom). The attention-entropy descriptive run was part of the queue steps after 4 and is also not run.

**Paper status:** negative result for pruning as a fix; usable as a "dilution is not the explanation" ablation, worded as in the limits above.

---

## R-067 Pre-registration: does 4-bit KIVI quantization keep right-aligned fan-in's accuracy and order invariance?

**Status: pre-registered 2026-12-11, before any run. Run 12-13 Dec; result in R-070 (Qwen2.5 preserved, Qwen3-8B cost). Code: worktree `LAKV_wt\acl-main-upgrades` (branch `exp/acl-main-upgrades`); queue `scripts/run_kivi_fanin.ps1`; verifier `scripts/verify_kivi_fanin.py`; analysis `scripts/analyze_kivi_fanin.py`.**

- **Cells:** `kivi_fanin_qwen25_n300`, `kivi_fanin_qwen3_8b_n300`: HotpotQA test questions 0-299, fan-in with K = 2, frozen settings.
- **Arms:** `real` (makes the children), `merge_concat` (replay gate, must equal `real`), `merge_right_aligned`, `merge_right_aligned_rev`, `merge_concat_kivi`, `merge_right_aligned_kivi`, `merge_right_aligned_kivi_rev`. In the `_kivi` arms each child's cache is quantized on its own with `B_int4_kivi`'s scheme (K per channel, V per head, 4 bits, nibble-packed), restored to bf16, then merged.
- **Primary, one per model:** `merge_right_aligned_kivi` - `merge_right_aligned`, equivalence within 5 points (90% paired bootstrap CI). Exact McNemar with Holm over the two models is run alongside. Verdict: **preserved** if equivalent; **cost** if not equivalent and significantly negative; otherwise **inconclusive**.
- **Order invariance, per model:** `merge_right_aligned_kivi` vs `..._kivi_rev`. It commutes if accuracy is equivalent within 5 points and the share of identical answers is no more than 3 points below the bf16 pair's. Because each child is quantized separately, reversing the children only reorders key slots, so I expect this to hold by construction; it is a check, not a risky prediction.
- **Secondary (descriptive):** `merge_right_aligned_kivi` - `merge_concat_kivi` (does right-aligning still help after quantization); `merge_concat_kivi` - `merge_concat`; compression ratio.
- **Power:** limited. With no true difference, the chance of passing the 5-point equivalence test at n = 300 is about 0.7 if the two arms disagree on 10% of questions and about 0.45 if they disagree on 15%. So "inconclusive" is a likely outcome and will be reported as such.
- **Gate:** 10 questions on Qwen2.5: `merge_concat` equals `real`, the `_kivi` arms log a 3-4x compression ratio, the others none, and the quantized arm gets at least one answer right.
- **Limits:** one dataset, one seed, K = 2, quantize-and-restore in one process (no transfer is measured).

---

## R-066 Delegation, 200 fresh questions: top-10% context vs answer only is not confirmed on either model (pre-registered in R-055)

**Run:** `LAKV_wt\acl-main-upgrades\scripts\run_acl_confirm.ps1`, 11 Dec 2026, finished 12:40. Results `LAKV_wt\acl-main-upgrades\results\matrix\deleg2_c_confirm_{mistral,qwen3_8b}`. HotpotQA test questions 100-299.

| Arm | Mistral-7B (/200) | Qwen3-8B (/200) |
|---|---|---|
| `none` | 27 (13.5%) | 34 (17.0%) |
| `real` (answer only) | 60 (30.0%) | 115 (57.5%) |
| `real_top10_ctx` | 64 (32.0%) | 126 (63.0%) |
| `real_prefix` (whole sub-call context + answer) | 65 (32.5%) | 126 (63.0%) |

**Primary** (`real_top10_ctx` - `real`):

| Model | Difference, points [95% CI] | Discordant | McNemar p | Holm p |
|---|---|---|---|---|
| Qwen3-8B | +5.5 [+1.0, +10.0] | 16 / 5 | 0.027 | 0.053 |
| Mistral-7B | +2.0 [-3.0, +7.0] | 15 / 11 | 0.557 | 0.557 |

**Secondary (descriptive, unadjusted p):**

| Comparison | Mistral | Qwen3-8B |
|---|---|---|
| `real_prefix` - `real` | +2.5 (p = 0.49) | +5.5 (p = 0.052) |
| `real_top10_ctx` - `real_prefix` | -0.5 (p = 1.0) | 0.0 (p = 1.0) |
| `real` - `none` | +16.5 (p < 0.001) | +40.5 (p < 0.001) |

**Checks:** the queue's verifier passed both cells; 200 rows per arm, qids 100-299. Raw answers were not read for this entry. The pre-registered out-of-turns rate, accuracy among finished sessions and relayed tokens are not yet computed.

**Interpretation:** by the pre-registered rule neither model is confirmed. Qwen3-8B misses narrowly (Holm 0.053). The ceiling was low on these questions: relaying the whole context (`real_prefix`) gains only +2.5 (Mistral) and +5.5 (Qwen3-8B) over the answer alone, and `real_top10_ctx` matches it on both. The first-8-tokens arm (`real_sinks_only`) was not run, so this run does not test whether choosing by attention beats choosing any other tokens.

**Correction (11 Dec):** the first version of this entry (commit 8d6a445) read `real_prefix` as a first-8-tokens control and concluded that attention-based selection has no support. That was wrong.

**Does not show:** that extra context has no effect; the Qwen3-8B interval excludes zero before correction.

**Paper status:** do not claim a confirmed top-10% context gain over answer-only. The relay-vs-nothing gap is large on both models.

---

## R-065 Pre-registration: Wave C, tasks without retrieval (GSM8K math, MMLU-Pro 10-way multiple choice)

**Status: pre-registered 2026-12-11, before any Wave C run. Code: branch `exp/acl-wave-c` (`LAKV_wt\acl-wave-c`, commit 976221c); queue `scripts/run_acl_wave_c.ps1`; verifier `scripts/verify_wave_c.py`. No analysis script yet: it must implement exactly the tests below.**

**Question:** the chain and fan-in results so far are all retrieval QA, where the relay carries evidence the receiver cannot see. Do they hold on tasks with no passages, where every chain agent sees the whole question and the relay carries only another agent's reasoning?

**Datasets.**
- GSM8K test, questions 0-299 (donors 300-399). Exact match on the number.
- MMLU-Pro test, only items with exactly 10 options (9,981 of 12,032), in question_id order then shuffled once (seed 20261211; the raw split is sorted by category). Questions 0-299 (donors 300-399). Exact match on the letter A-J; an output with no readable letter is wrong. Chance is 10%.

**Models and settings.** Qwen2.5-7B (template v2_neutral_c) and Qwen3-8B (v2_neutral_b, thinking off), protocol v2, greedy, every agent 512 new tokens. Templates are the HotpotQA-tuned frozen ones; the GSM8K and MMLU-Pro prompt texts were not tuned.

**Statistics.** Exact two-sided McNemar on paired questions, paired bootstrap CIs (10,000, seed 0). Equivalence is the margin fixed on 7 Dec (A2): the 90% paired bootstrap CI lies inside ±5 points.

**Part 1, content-matched chain** (`b1_{gsm8k,mmlupro}_{qwen25,qwen3_8b}_n300`; arms real, real@text, wrong, wrong@text).
- **Primary, 4 cells:** real (cache) vs real@text are equivalent within ±5 points. Each of the four model x dataset cells is reported separately; the claim "same answers through either channel on non-retrieval tasks" needs all four.
- **Secondary:** wrong vs wrong@text, same equivalence test. real vs wrong on each channel (McNemar, Holm over the two channels within a cell).
- A wrong arm's question with no donor within 5% in both channels is left out of every comparison that involves a wrong arm; the count is reported. If more than 25% of a cell's questions have no donor, its wrong-arm results are descriptive only.
- **Ceiling:** if real is above 90% in a cell, equivalence there is reported with that caveat (little room to differ). Per-question agreement between the two channels is reported alongside.

**Part 2, zero-key check on GSM8K** (`c1_gsm8k_{intact,zeroed10,masked10}_{qwen25,qwen3_8b}_n100`; questions 0-99; the last 10% of the relayed cache zero-filled at every hop, with or without an attention mask over those slots; intact and none for reference).
- **Primary, Qwen2.5:** masked10 beats zeroed10 (McNemar, alpha 0.05). On HotpotQA, 10% zeroed fell to the no-cache level and masking did not (R-030).
- **Prediction, Qwen3-8B (QK-norm, R-032):** zeroed10 ≈ masked10. Reported with the CI; n=100 is too small to promise equivalence at ±5.
- A null on Qwen2.5 is possible without contradicting R-030: here the receiver can solve the problem from the question alone, so damage to the relay may matter less. intact vs none says how much the relay matters at all, and is reported first.

**Part 3, fan-in on MMLU-Pro** (`p2_fanin_mmlupro_{qwen25,qwen3_8b}_n300`; arms real, merge_right_aligned, real@text, none). Child 0 gets the stem and options A-E, child 1 the stem and F-J; the aggregator gets the stem only.
- **Primary, Holm over the two models:** merge_right_aligned > real, as on HotpotQA (R-035 and the Qwen2.5 n=300 cell).
- **Secondary:** merge_right_aligned vs real@text, and real vs real@text.
- **Descriptive:** every arm vs none; accuracy split by which half holds the gold letter (A-E or F-J). Under plain concatenation child 1 sits nearer the aggregator, so a recency effect predicts real does better on F-J gold than on A-E gold, and right-aligned narrows that gap. The share of each predicted letter is reported too.

**Gate (10 questions each, 400-409, Qwen2.5):** content-matched real and real@text on both datasets, zeroed and masked on GSM8K, and the fan-in with an added merge_concat arm. Must hold: no skipped question; merge_concat gives the real arm's token ids on 10/10; child 0 reads A-E, child 1 F-J, the aggregator no options; the cache is damaged on every zeroed/masked question; an answer is parsed on at least 80% of intact outputs; token-limit hits at most 50%; real at least 3/10 (GSM8K) and 2/10 (MMLU-Pro).

**Disclosures:**
- Scoring fix made while building this: GSM8K gold answers with thousands separators ("2,125") could never match. 4 of questions 0-299 are affected (146, 201, 230, 249), none of questions 0-99.
- The MMLU-Pro prompts (chain, child, aggregator) were written for this wave and tried only on a tiny random-weight model.
- The smoke gate runs no wrong arm (it needs the 100-question donor pool); that path is tested on CPU only.
- Wave C has no run-time measurements yet; the queue's hour estimates are guesses.

**Limits:** two models, one seed, one fan-in split (by option letter, so each child sees half the answers: a different kind of split from the passage split).

---

## R-064 Pre-registration: Wave A, prune each child's cache before the fan-in merge (K = 4, HotpotQA)

**Status: pre-registered 2026-12-11, before any run of any pruned arm and before any K = 4 run on questions 100-499. Code: branch `exp/acl-next` (`LAKV_wt\acl-next`), `lakv/fanin_prune.py`; queue `scripts/run_acl_wave_a.ps1`; analysis `scripts/analyze_wave_a.py`.**

**Question:** the K = 4 drop of right_aligned is on all three models (R-043, R-058, R-061). Does removing low-attention context from each child before merging recover accuracy, and does it depend on the merge geometry?

**Pruning.** Per child, keep the first 8 tokens, plus ceil(p · prompt_len) of the other prompt tokens ranked by the attention the child's own answer tokens pay to them (mean over layers, heads and answer positions, one eager forward pass; the R-038 selector), plus the whole answer region. Kept tokens are re-based contiguously and their keys rotated to the new positions; values are unchanged. `random` keeps the same number of tokens, drawn uniformly (seeded by question and child).

**Arms:** `merge_concat` and `merge_right_aligned` (full caches); `merge_pruned{p}_concat`, `merge_pruned{p}_right_aligned`; `merge_random{p}_right_aligned`; `real`, `real@text`, `none`.

**Stage 1, choosing p** (Qwen2.5, K = 4, questions 400-499, n = 100; cell `wavea_dev_k4_qwen25`): p ∈ {10, 20, 30}. Rule: the p with the highest accuracy of `merge_pruned{p}_right_aligned`; a tie goes to the smaller p. Stage 2 runs with that p whatever stage 1 shows. Stage 1 numbers are never pooled with stage 2 and are not evidence for the claim.

**Stage 2** (questions 100-399, n = 300, K = 4; cells `wavea_confirm_p{p}_k4_{qwen25,qwen3_8b}`), exact two-sided McNemar throughout, paired bootstrap CIs (10,000, seed 0):

- **Primary (the only confirmatory test), Qwen2.5:** `merge_pruned{p}_right_aligned` vs `merge_right_aligned`, α = 0.05. Supported if the difference is positive and p < 0.05.
- **Key secondary, Qwen2.5, Holm over these two:** (S1) `merge_pruned{p}_concat` vs `merge_pruned{p}_right_aligned`; (S2) `merge_pruned{p}_concat` vs `merge_concat`. If S1 is significant in favour of concat, pruned concat is reported as the better merge at K = 4.
- **Specificity condition, Qwen2.5:** a gain is attributed to attention-guided selection only if `merge_pruned{p}_right_aligned` also beats `merge_random{p}_right_aligned` (p < 0.05). If the primary passes and this does not, the claim is "shorter child caches help", not "attention-guided pruning helps".
- **Secondary cross-model check, Qwen3-8B:** the same four contrasts with the same p, uncorrected, reported as a replication check. Its headroom below text at K = 4 on questions 0-99 was 5 points (Qwen2.5: 14), so a null there is expected to be uninformative.
- **Descriptive:** pruned arms vs `real@text` and `none`; K = 3 at the same p (questions 100-199, both models; cells `wavea_k3_p{p}_{qwen25,qwen3_8b}`); relayed tokens per question; attention entropy (below).

**Attention entropy (descriptive, Qwen2.5, questions 100-149, K = 2, 3, 4):** at the aggregator's last prompt token, per layer and head: entropy of attention over the relayed keys divided by log(number of relayed keys); entropy of the per-child attention shares divided by log K; mass on each child. Merges: concat, right_aligned, and their pruned versions at the chosen p. K = 2 children come from the `paper2-fanin` logs (same questions).

**Power (n = 300, Monte Carlo):** at 20% discordance 0.85 for +8 pp and 0.46 for +5 pp; at 26% (right_aligned vs concat at K = 4 on questions 0-99) 0.75 and 0.36. A null is reported as "not shown" with its interval.

**Gate:** 10-question smoke (questions 400-409): `merge_concat` = `real`; `merge_pruned100_concat` = `merge_concat` and `merge_pruned100_right_aligned` = `merge_right_aligned` (same generated token ids on every question); every pruned log has the exact kept counts; no skipped question or empty answer.

**Disclosures:**
- Questions 100-299 were scored in the K = 2 cells; none of 100-499 has been run at K = 4. 300-399 are the donor questions of the `wrong` arms: never scored in any matrix result, and Wave A has no donor arm. Questions 438 and 494 are also in the old tuning dev split.
- Full-cache K = 4 runs exist only for questions 0-99, so reusing 0-299 would save no run time; no overlap with that cohort is used.
- The selector uses the sender's own attention (information the sender has) and costs one extra forward pass per child; this is not a free method.
- Qwen3-8B children hit their 128-token cap often at K = 4 (about half of questions on 0-99, R-058).
- This design separates context dilution from merge geometry. It cannot isolate RoPE position collision.

**Limits:** one dataset, one seed, one primary model.

---

## R-041 Qwen3-8B chain on 2WikiMultihopQA (n=300): real 57.7 vs none 24.3; wrong = none; zero-filled cache = none (not a collapse); random 0

**Run:** cell `chain_qwen3_8b_2wiki` (queue step 58, restarted after the Windows-update stop, finished 10 Dec 02:27, 219 min in the
second session), `LAKV_wt\matrix-runner`. Qwen3-8B, 2WikiMultihopQA, chain, passages hidden from receivers, frozen settings
(template b, 128 tokens), n = 300 per arm. Rows in `results/matrix/chain_qwen3_8b_2wiki/<arm>.jsonl`. Analysis: `scripts/paper_analyses.py`
on a scratch root, plus my own paired exact McNemar and 10,000-resample bootstrap (seed 0).

| Arm | n | EM | F1 | Any-agent limit hit | EM, hits counted wrong |
|---|---|---|---|---|---|
| real (cache) | 300 | 57.7 | 65.7 | 169 | 23.7 |
| real@text (message) | 300 | 52.7 | 61.2 | 169 | 23.0 |
| none | 300 | 24.3 | 28.4 | 240 | 5.0 |
| wrong | 295 | 27.1 | 30.3 | 159 | 12.2 |
| zeroed | 300 | 24.7 | 29.2 | 220 | 4.3 |
| random | 300 | 0.0 | 0.2 | 291 | 0.0 |

**Paired statistics (as scored):**
- real vs none: 106 / 6, p = 1e-24, +33.3 [+27.3, +39.3].
- real vs wrong: 97 / 7, p = 2e-21, +30.5 [+24.7, +36.3] (295 pairs).
- real vs message text: 27 / 12, p = 0.024, +5.0 [+1.0, +9.0]. It is the weakest of the five arm-vs-real tests (the rest are below 1e-20),
  Holm over the five arm-vs-real tests: the smallest p is far below 1e-20, and this one is the largest, so its Holm-adjusted p is 0.024
  (multiplied by 1). Same direction as Mistral (R-036, +8.3).
- wrong vs none: 18 / 10, p = 0.18, +2.7 [-0.7, +6.1]. The wrong cache is not different from no cache.
- **zeroed vs none: 5 / 4, p = 1.0, +0.3 [-1.7, +2.3]. A fully zeroed cache gives the same accuracy as no cache.**
- real vs zeroed: 106 / 7, p = 8e-24, +33.0. real vs random: 173 / 0, p = 2e-52, +57.7. random vs none: 0 / 73, p = 2e-22, -24.3.
- Hits counted wrong: real 23.7 vs message text 23.0; the +5.0 gap disappears under this view (as for Mistral).

**Integrity:**
- Five questions have no length-matched donor (qids 80, 129, 131, 162, 248); wrong scores the other 295. Real EM is 60.0 on those 5.
- Limit hits are high in every arm (real 169/300), as on Mistral; Finalizer never hit the cap in any arm except random (229/300).
  The real-arm EM is the same rows as R-034's chain comparison would use, nothing new to reconcile.
- Zeroed final answers look like none (mean 12 chars, 0.3% abstain, none >150 chars): fluent short answers from the question alone.
- Random: 291/300 have a capped agent; answers are junk (first four I read: "````", "#####", a replacement-character token, `- "`);
  3% empty, 8% over 150 chars. I read four rows, not all.
- Other arms: no junk; abstentions 10.0% real, 12.3% message text, 15.3% wrong, 0.3% none.

**Interpretation:**
- Same content story as the other models: the cache carries the signal (+33 over none), and a wrong cache gives about the no-cache level.
- **Zero-fill does not hurt Qwen3-8B** (zeroed = none), unlike Mistral (zeroed 0.0, R-036). This matches the earlier QK-norm
  association (R-004 to R-007: Qwen3 immune to zero-fill). It is an association with one architectural feature across three models, not a tested cause.
- **Random noise is the only corruption that breaks Qwen3-8B** (0.0, below none by 24.3 points), so the harm comes from
  plausible-magnitude noise, not from missing content.

**Not shown:** no masked arm in this cell and no dose curve, so this does not separate damage from information loss by itself
(Qwen3 dose curves are separate). One dataset cell, one model.

**Paper status:** no `\pending` filled by this cell alone. Usable where Qwen3-8B 2Wiki chain real vs none, wrong = none, and
zeroed = none are cited.

---

## R-063 meankey fill takes almost no attention on Qwen2.5 and Mistral (n=20; pre-registered in R-054)

**Run:** 2026-12-11, batch 3 step 7, `scripts/attention_mass.py --condition meankey --pct 20 --n 20`. `results/attention_mass/` in `LAKV_wt/acl-batch3`.

| Model | intact | zeroed | meankey | masked |
|---|---|---|---|---|
| Qwen2.5 | 0.132 | 0.479 | **0.008** | 0.000 |
| Mistral | 0.135 | 0.587 | **0.015** | 0.000 |

(Share of attention on the damaged 20% range, averaged over layers, heads, questions. The range holds about 19% of the keys.)

- **H-M1 supported** on both models: meankey is far below zeroed and below intact.
- Descriptive only (n=20, no test). No accuracy experiment was run with this fill.

---

## R-062 Experiment C on 2Wiki (Qwen2.5, n=100): top-10% context is not shown to beat answer-only here (pre-registered in R-053)

**Run:** 2026-12-11, batch 3 step 6, cell `deleg2_c_qwen25_2wiki`.

| Arm | EM | Relayed tokens / question | Out of turns |
|---|---|---|---|
| none | 24.0 | 0 | 0% |
| real | 41.0 | 40.0 | 0% |
| real_sinks_only | 42.0 | 46.7 | 0% |
| real_top10_ctx | 47.0 | 95.1 | 0% |
| real_prefix | 46.0 | 493.9 | 4% |
| real@text | 43.0 | n/a | 13% |

- **Primary, top10_ctx vs real:** +6.0 pp [-2, +14], 11/5 discordant, p = 0.21. **Not shown on 2Wiki** (point estimate positive; power at +9 pp was 0.58).
- Secondary: sinks_only vs real +1.0 (p = 1.0); top10 vs prefix +1.0 (p = 1.0); real vs none +17.0 (p = 0.0046); real@text vs real +2.0 (p = 0.85).
- The +21 pp of R-044 (HotpotQA, Qwen2.5) is much larger than anything seen on another model or dataset.

---

## R-061 K = 3 and 4 children on Mistral (n=100): right_aligned drops significantly at K=4 (pre-registered in R-052)

**Run:** 2026-12-11, batch 3 steps 4-5. Gates passed (`merge_concat` = `real` 100/100; `none` identical across K).

| Arm | K=2 | K=3 | K=4 |
|---|---|---|---|
| merge_concat | 31 | 31 | 19 |
| merge_right_aligned | 39 | 34 | 26 |
| real@text | 38 | 30 | 34 |
| none | 27 | 27 | 27 |

- **H-K5:** right_aligned K=2 vs K=4: 17/4 discordant, p = 0.0072, Holm 0.014 (supported). K=2 vs K=3: 15/10, p = 0.42 (not).
- right_aligned vs concat: K=3 +3.0 (p = 0.65), K=4 +7.0 (p = 0.12). right_aligned vs text: K=3 +4.0 (non-inferior at -8), K=4 -8.0 [90% CI -15, -1] (not).
- **Decision rule (R-052):** the K=4 drop is significant after Holm on all three models (Qwen2.5 post-hoc 53->37, Holm 0.005; Qwen3-8B 62->48, Holm 0.005; Mistral 39->26, Holm 0.014): **model-general at K=4**. At K=3 only Qwen2.5 shows it.
- **Caveat:** Mistral at K=4 (26) is at the `none` level (27), a floor.

---

## R-060 Fan-in on 2Wiki (n=300): right_aligned's gain over concat is positive but not significant after Holm (pre-registered in R-051)

**Run:** 2026-12-11, batch 3 steps 2-3.

| Model | real (concat) | right_aligned | real@text | none | RA - real | RA - text |
|---|---|---|---|---|---|---|
| Qwen2.5 | 26.7 | 31.0 | 34.0 | 22.0 | +4.3 [-0.3, +9.0], p 0.092, Holm 0.092 | -3.0, TOST +-8 equivalent |
| Qwen3-8B | 36.0 | 41.0 | 44.0 | 24.7 | +5.0 [+0.7, +9.3], p 0.031, Holm 0.063 | -3.0, TOST +-8 equivalent |

- **H-F2 not supported** on either model after Holm. By the pre-registered reading rule the HotpotQA fan-in fix does not replicate on 2Wiki.
- **H-F3 supported:** equivalent to text within 8 points on both.
- Text beats concat on both (+7.3, p = 0.0038; +8.0, p = 0.0049), so the concat loss exists on 2Wiki too.
- Token-cap hits: Qwen2.5 0%, Qwen3-8B 23.7% of questions.

**Subgroups by which child holds the gold passages (`analyze_batch3.py gold2wiki`; asked for after the primary result, descriptive, uncorrected):**

| Model | Gold in | n | concat | right_aligned | text | none | RA - concat |
|---|---|---|---|---|---|---|---|
| Qwen2.5 | child 0 only | 48 | 12.5 | 41.7 | 43.8 | 16.7 | +29.2 (14/0, p < 0.001) |
| Qwen2.5 | child 1 only | 62 | 41.9 | 35.5 | 41.9 | 21.0 | -6.5 (0/4, p 0.13) |
| Qwen2.5 | both | 190 | 25.3 | 26.8 | 28.9 | 23.7 | +1.6 (18/15, p 0.73) |
| Qwen3-8B | child 0 only | 48 | 29.2 | 50.0 | 50.0 | 22.9 | +20.8 (10/0, p 0.002) |
| Qwen3-8B | child 1 only | 62 | 41.9 | 43.5 | 46.8 | 16.1 | +1.6 (1/0, p 1.0) |
| Qwen3-8B | both | 190 | 35.8 | 37.9 | 41.6 | 27.9 | +2.1 (18/14, p 0.60) |

- Same pattern as HotpotQA (R-042): concat loses the child placed first. Most 2Wiki questions need both children (190/300), where right_aligned changes little, which dilutes the overall gain.

---

## R-059 Memory-safe relay_scaling: valid timings from 1k to 8k tokens (pre-registered in R-050)

**Run:** 2026-12-11, batch 2 step 15, `results/relay_scaling_v2/`. All validity criteria hold: sdpa, worst peak allocated 15.6 GiB (Qwen2.5) and 16.6 GiB (Mistral), under 20; text time grows about 2x per doubling.

| Tokens | Qwen2.5 cache / text (ms) | speed-up | peak GiB cache / text | Mistral cache / text (ms) | speed-up | peak GiB cache / text |
|---|---|---|---|---|---|---|
| 1k | 32 / 143 | 4.5x | 14.4 / 14.6 | 31 / 161 | 5.1x | 13.9 / 14.1 |
| 2k | 35 / 256 | 7.4x | 14.6 / 14.7 | 31 / 279 | 9.0x | 14.3 / 14.3 |
| 4k | 35 / 499 | 14.3x | 14.9 / 14.8 | 36 / 542 | 15.2x | 15.1 / 14.6 |
| 8k | 40 / 1052 | 26.4x | 15.6 / 15.2 | 47 / 1156 | 24.5x | 16.6 / 15.7 |

- The speed-up is per receiver and excludes the sender's prefill. With one receiver, sender + cache is slightly slower than text; with 8 receivers at 8k it is about 6x faster (1.36 vs 8.41 s; 1.54 vs 9.25 s).
- This replaces R-047 for any timing claim.

---

## R-058 K = 3 and 4 children on Qwen3-8B (n=100): right_aligned drops significantly at K=4 (pre-registered in R-049)

**Run:** 2026-12-10/11, batch 2 steps 13-14. Gates passed.

| Arm | K=2 | K=3 | K=4 |
|---|---|---|---|
| merge_concat | 53 | 55 | 35 |
| merge_right_aligned | 62 | 56 | 48 |
| real@text | 61 | 59 | 53 |
| none | 24 | 24 | 24 |

- **H-K3 supported:** right_aligned K=2 vs K=4: 17/3 discordant, p = 0.0026, Holm 0.0052. K=2 vs K=3: 12/6, p = 0.24.
- right_aligned vs concat: K=3 +1.0 (p = 1.0), K=4 +13.0 (p = 0.011). Non-inferiority to text at -8 pp: not met at K=3 (90% CI [-11, +5]) or K=4 ([-12, +2]).
- Text also drops at K=4 (61 -> 53, p = 0.039, Holm 0.077).
- **Caveat:** the 128-token child cap is hit on 37% of questions at K=2 and about 50% at K=3/4, a possible partial cause of the drop.

---

## R-057 Experiment C replication on Mistral and Qwen3-8B (n=100): positive, not significant; not replicated (pre-registered in R-048)

**Run:** 2026-12-10, batch 2 step 12.

| Model | none | real | sinks_only | top10_ctx | prefix | top10 - real |
|---|---|---|---|---|---|---|
| Mistral | 17 | 34 | 32 | 41 | 43 | +7.0 [+1, +13], 9/2, p 0.065, Holm 0.13 |
| Qwen3-8B | 19 | 64 | 66 | 70 | 69 | +6.0 [+1, +12], 7/1, p 0.070, Holm 0.13 |

- **H-C3 not supported** by the replication rule (needs Holm-significant on at least one new model). Both point estimates positive.
- The `sinks_only` gain of Qwen2.5 (R-044) does not appear: -2.0 and +2.0.
- Mistral, finished sessions only (descriptive): real 34/88 = 38.6%, top10 41/88 = 46.6%; on the 85 where both finished, +7.1 pp (7/1, p = 0.070).
- A confirmatory test on 200 fresh questions is pre-registered as R-055.

---

## R-056 Pre-registration: cloud cells, Llama-3.1-8B and Qwen2.5-14B (content-matched chain and fan-in merge, n=300)

**Status: pre-registered 2026-12-11, before any run of either model. Cells `b1_llama31_hotpot`, `p2_fanin_merge_llama31_n300`, `b1_qwen25_14b_hotpot`, `p2_fanin_merge_qwen25_14b_n300`, run on Modal with `scripts/modal_runner.py` (Llama on an L40S, 14B on an A100 80 GB).**

- **Settings, fixed now with no dev grid:** both models use prompt `v2_neutral_c`, `max_new_tokens` 512, no few-shot, text and cache alike (`configs/frozen/`). They are not tuned; accuracy levels are therefore not comparable with the tuned models, only the paired gaps within a model.
- **Arms:** chain cells `real@text`, `real`, `wrong@text`, `wrong` (content-matched); fan-in cells `real`, `merge_concat`, `merge_right_aligned`, `merge_reencode`, `real@text`. Same as the finished cells of the other three models. HotpotQA test questions 0-299.
- **Primary, chain:** `real` equivalent to `real@text` (TOST, +-5 points), per model.
- **Primary, fan-in:** `merge_right_aligned` > `real` (exact McNemar, two-sided), Holm over the two models.
- **Gates:** 10-question smoke per cell (10 scored rows per arm; `merge_concat` gives the same outcomes as `real`). A smoke failure stops that model until fixed; the fix is logged before the full run.
- **Code change disclosed:** fan-in shifts cached keys; for llama3 RoPE it now uses the model's own inverse frequencies (before, it refused the model). CPU tests on a tiny llama3 model show shifted keys equal keys computed at the shifted positions. Default-RoPE models run the same code as before.
- **Hardware:** a different machine from the 4090. All arms of a model run on the same GPU type, so no comparison crosses machines.

---

## R-055 Pre-registration: confirmatory test, top-10% context vs answer only, Mistral and Qwen3-8B on 200 fresh questions

**Status: pre-registered 2026-12-11, before any run. Cells `deleg2_c_confirm_mistral`, `deleg2_c_confirm_qwen3_8b`: delegation v2, HotpotQA test questions 100-299 (n=200), arms `real`, `real_top10_ctx`, `real_prefix`, `none`, same splice code and frozen settings as R-048. Run: `scripts/run_acl_confirm.ps1`.**

- **Why:** on questions 0-99 (R-048) `real_top10_ctx` - `real` was +7 points on Mistral (9/2 discordant, p = 0.065) and +6 on Qwen3-8B (7/1, p = 0.070); Holm 0.13, so not replicated. Adding questions to that test after seeing the p-values would be optional stopping. This is a separate test on questions delegation v2 has never run on (checked: no delegation v2 log holds a qid >= 100).
- **Primary (the only confirmatory tests):** `real_top10_ctx` vs `real` on questions 100-299, exact McNemar, two-sided, one per model, Holm over the two, alpha 0.05. A model is "confirmed" if the difference is positive and its Holm-adjusted p < 0.05.
- **No pooling:** questions 0-99 do not enter these tests. A pooled n=300 number may be shown only as descriptive.
- **Secondary (descriptive):** `real_prefix` vs `real`; `real_top10_ctx` vs `real_prefix`; each vs `none`; out-of-turns rate per arm and accuracy among finished sessions; relayed tokens per question.
- **Power (Monte Carlo, n=200):** if the effects are as large as on questions 0-99: Mistral 0.83 at alpha 0.05 and 0.74 at 0.025; Qwen3-8B 0.85 and 0.78. If they are half that size: about 0.16. A null is therefore reported as "not confirmed", with its confidence interval, not as "no effect".
- **Gate:** 10-question smoke on Mistral (questions 100-109): 10 rows per arm, qids exactly 100-109, no skipped question, no empty answer in a finished session, exact splice counts. Mechanical only; these 10 questions are part of the 200 and nothing may be changed on the basis of their accuracy.
- **Limits:** one dataset, one seed, two models.

---

## R-054 Pre-registration: meankey fill (N3), attention mass on a filled range, Qwen2.5 and Mistral (n=20)

**Status: pre-registered 2026-12-10, before any run. `scripts/attention_mass.py --condition meankey --pct 20 --n 20`, queue step 7 of batch 3 (the existing steps 68–69 of `run_queue2.ps1`).**

- **What meankey is:** the 20% range of the cache is replaced by keys equal to the mean of the last 64 real keys before the range (values zero): a "typical" key. The measurement is the share of attention that the damaged range receives, averaged over layers, heads and questions.
- **Baselines already measured (HotpotQA, n=20, same script):** Qwen2.5 intact 0.132, zeroed 0.479, masked 0.000. Mistral intact 0.135, zeroed 0.587, masked 0.000. (The CPU test on Qwen2.5-0.5B on 8 Dec gave: zeroed 0.519, intact 0.147, meankey 0.009; antikey fills took more attention than zeros and were rejected.)
- **Prediction H-M1:** on both 7B models, the mean attention on a meankey range is below the zeroed value (0.479 / 0.587) and below the intact value (0.132 / 0.135). The 0.5B result suggests it will be close to 0; I do not predict an exact value.
- **Not a hypothesis test:** a descriptive measurement on 20 questions; no p-value. A meankey mass above the intact value on either model would contradict the 0.5B result and would be reported as such.
- **What it is for:** a fill that takes almost no attention is a candidate non-zero fill for the dose experiments (R-030 to R-032); this step does not run any accuracy experiment.

---

## R-053 Pre-registration: Experiment C on 2WikiMultihopQA (Qwen2.5, n=100), does the top-10% context result hold on a second dataset?

**Status: pre-registered 2026-12-10, before any run. Cell `deleg2_c_qwen25_2wiki`, delegation v2, arms `real`, `real_sinks_only`, `real_top10_ctx`, `real_prefix`, `real@text`, `none`; 2Wiki validation questions 0–99 (same order as the chain loader; checked: 0 of the first 300 differ from the chain loader). Analysis: `scripts/analyze_delegation_context.py c` (extended to read this cell).**

- **Background:** on HotpotQA/Qwen2.5 (R-044) `real_top10_ctx` 68% vs `real` 47% (+21 pp, 22/1). Replication on Mistral and Qwen3-8B is pending in batch 2 (R-048).
- **Differences from HotpotQA to keep in mind:** a 2Wiki question has 2 gold passages in 237 of the first 300 questions and 4 in 63 (HotpotQA: always 2), and the sub-agent receives all of them; many 2Wiki questions are comparison or inference questions. All arms are new on this dataset; there are no earlier 2Wiki delegation results.
- **Primary (the only confirmatory test in this cell):** H-C5 `real_top10_ctx` > `real`, exact McNemar, two-sided, α = 0.05.
- **Secondary (descriptive):** `real_sinks_only` vs `real`; `real_top10_ctx` vs `real_prefix`; each vs `none`; `real@text` vs `real` (is the cache different from the same content as text on this dataset); relayed tokens per question and out-of-turns rate per arm.
- **Power (n = 100, McNemar):** 0.96 at +17 pp (20/3), 0.58 at +9 pp (12/3), 0.24 at +5 pp (8/3).
- **Reading rule:** positive and significant → the result holds on a second dataset for Qwen2.5. Not significant → "not shown on 2Wiki", not "refuted", unless the point estimate is also negative.
- **Gate:** 10-question smoke: every logged splice has exactly the expected kept counts, at least one splice per splicing arm, no skipped question, no empty answer in a session that finished.
- **Limits:** one model, one seed, n = 100.

---

## R-052 Pre-registration: K = 3 and 4 children on Mistral (HotpotQA, n=100), third model for the K-scaling question

**Status: pre-registered 2026-12-10, before any run. Cells `p2_fanin_k3_mistral_n100`, `p2_fanin_k4_mistral_n100`; arms `real`, `merge_concat`, `merge_right_aligned`, `real@text`, `none`. Analysis `scripts/analyze_fanin_order_k.py scaling --model mistral` (the `--model` choice list covers mistral; the K=2 reference is `p2_fanin_merge_mistral_n300`).**

- **Background:** Qwen2.5 right_aligned 53 / 40 / 37 at K = 2 / 3 / 4 (K=2 vs K=3 p = 0.015, vs K=4 p = 0.0025, post-hoc, R-049); Qwen3-8B pending in batch 2 (R-049).
- **Mistral K=2 reference (first 100 questions of the n=300 cell):** right_aligned 39, concat 31, text 38.
- **Primary (confirmatory), Holm over {K=3, K=4}:** H-K5 right_aligned accuracy at K is lower than at K = 2 on the same 100 questions (exact McNemar, two-sided).
- **Secondary:** right_aligned vs concat at each K; right_aligned vs `real@text` at −8 pp non-inferiority (90% CI); gates: `merge_concat` = `real` on 100/100, `none` identical across K.
- **Decision rule, extending R-049:** the drop with K is called model-general if it is significant after Holm on all three models (Qwen2.5 post-hoc, Qwen3-8B and Mistral confirmatory); on two of three it is "present on two of three models"; otherwise model-specific.
- **Power (n = 100):** 0.87 for a 16-point drop (21/5 discordant), 0.33 for 8 points (15/7), 0.15 for 5 points (12/7). Mistral's K=2 right_aligned is low (39%), so a large absolute drop is limited by the floor; a null here may be a floor effect.
- **Limits:** one seed, round-robin split, first 100 questions only (the K=2 cell has 300); Mistral's 128-token cap on children is part of its frozen protocol.

---

## R-051 Pre-registration: fan-in on 2WikiMultihopQA (Qwen2.5 and Qwen3-8B, n=300), does right-aligned positioning fix the fan-in loss on a second dataset?

**Status: pre-registered 2026-12-10, before any run. Cells `p2_fanin_merge_qwen25_2wiki_n300`, `p2_fanin_merge_qwen3_8b_2wiki_n300`; arms `real` (the children's caches concatenated in order: it equals `merge_concat`, gated on HotpotQA), `merge_right_aligned`, `real@text` (same content as text), `none`. 2Wiki validation questions 0–299, ten passages split round-robin over two children. New loaders (the fan-in code read HotpotQA only before): `load_2wiki_structured`, same field layout and question order as the chain loader.**

- **Background (HotpotQA, n=300):** right_aligned beats the concatenated arm on all three models (R-042: Qwen2.5 48.7 vs 35.3, Mistral 34.0 vs 28.7, Qwen3-8B 58.0 vs 46.3) and matched text on Qwen2.5 and Qwen3-8B (R-013, R-035).
- **Primary (confirmatory), Holm over the two models:** H-F2 `merge_right_aligned` > `real` (exact McNemar, two-sided).
- **Secondary:** H-F3 `merge_right_aligned` equivalent to `real@text` within ±8 pp (TOST, 90% CI) per model; `merge_right_aligned` vs `none` and `real` vs `none` (does the relayed content help at all on 2Wiki); paired bootstrap CIs (10,000, seed 0).
- **Power (n = 300):** TOST ±8 pp: 0.99 at 10% discordance, 0.94 at 15%, 0.85 at 20%, 0.73 at 25% (±5 pp: 0.74, 0.44, 0.24, 0.08, so ±5 pp is not used). If text is truly 5 pp better at 15% discordance, McNemar has 0.59 power to see it.
- **Reading rule:** if right_aligned is not better than `real` on a model, the HotpotQA fan-in fix is reported as not replicating on 2Wiki for that model. If right_aligned is neither equivalent to nor better than text, that is reported as it falls.
- **Gate:** 10-question smoke: 10 rows per arm, merge logs list 2 children, rows log two children and an aggregator, no skipped question, token-limit hits within the model's own HotpotQA K=2 rate plus slack.
- **Limits:** the same Qwen3-8B 128-token child cap applies as on HotpotQA (about 36% of questions hit it there); the cap rate on 2Wiki will be reported per arm. One seed.

---

## R-050 Pre-registration: memory-safe relay_scaling rerun (Qwen2.5, Mistral), replaces R-047 for any timing claim

**Status: pre-registered 2026-12-10, before any run. Script `scripts/relay_scaling.py`, output `results/relay_scaling_v2/` (the spilled run in `results/relay_scaling/` is kept, not overwritten).**

- **What changed:** every prefill (sender, cache receiver, text receiver) runs in chunks of 1024 tokens and computes only the last position's logits. CPU unit tests (`tests/test_relay_scaling.py`) show the chunked result gives the same next token as one full pass for chunk sizes 1 to 1024, and that continuing from a cache equals the text path.
- **Why:** the first run computed logits for all positions at once and peaked at 30.6 GB (Qwen2.5) and 32.8 GB (Mistral) on a 24 GB card, so 4k and 8k timings are not valid (R-047).
- **Validity criteria (the run is only citable if all hold):** attention is sdpa; `torch.cuda.max_memory_allocated()` of the sender, cache and text path stays under 20 GB at every length (the script exits non-zero otherwise); the reserved maximum is reported next to it; the 10-question smoke at 1k and 8k passes first. No system-memory spill can be excluded from allocator numbers alone, so I also expect the text receiver time to grow smoothly with length (roughly linear to mildly super-linear from 1k to 8k). A jump of more than 10× per doubling of length would be treated as a spill and the run as invalid.
- **Prediction, not a test:** cache receiver time stays flat (0.03–0.05 s, as before); text receiver time grows with length. I do not predict the size of the ratio at 4k and 8k.
- **Reported:** median over 3 repeats per article, 5 articles (fewer where an article is shorter than 8000 tokens), speed-up per receiver, fan-out table K = 1..8 derived from the same medians. No statistical test; this is a timing measurement.
- **Limits:** one GPU (RTX 4090), two models, sequential (not concurrent) receivers, bf16, one prompt.

---

## R-049 Pre-registration: K = 3 and 4 children on Qwen3-8B (n=100), is the drop of right_aligned with K model-general?

**Status: pre-registered 2026-12-10, before any run. Cells `p2_fanin_k3_qwen3_8b_n100`, `p2_fanin_k4_qwen3_8b_n100`; arms `real`, `merge_concat`, `merge_right_aligned`, `real@text`, `none`. Analysis `scripts/analyze_fanin_order_k.py scaling --model qwen3_8b`.**

- **Background (R-043, Qwen2.5):** right_aligned 53 / 40 / 37 at K = 2 / 3 / 4, text 53 / 48 / 51. A post-hoc paired test on the same 100 questions (not pre-registered then) gives right_aligned K=2 vs K=3 +13 pp (19/6 discordant, p = 0.0146) and K=2 vs K=4 +16 pp (21/5, p = 0.0025); text K=2 vs K=3 or K=4 is not significant (p = 0.42, 0.83).
- **Qwen3-8B K=2 reference (first 100 questions of the n=300 cell):** right_aligned 62, text 61, concat 53.
- **Primary (confirmatory):** H-K3: on Qwen3-8B, right_aligned accuracy at K = 4 is lower than at K = 2 on the same 100 questions (exact McNemar, two-sided; K = 3 is secondary). Holm over {K=3, K=4} is applied to the two paired K2-vs-K tests.
- **Secondary:** right_aligned vs concat at each K (McNemar); right_aligned vs `real@text` non-inferiority at −8 pp (90% CI, as in R-043); gates: `merge_concat` = `real` on 100/100, `none` identical across K.
- **Decision rule for "model-general":** the drop is called model-general only if it is significant (Holm-adjusted p < 0.05) on Qwen3-8B at K = 4 as well as on Qwen2.5 (post-hoc). If Qwen3-8B stays within about 5 points of its K=2 value, the drop is reported as model-specific (Qwen2.5 only). Either outcome is reportable.
- **Power:** n = 100 paired. A 16-point drop with about 5 discordant in the other direction (as on Qwen2.5) has power above 0.9; an 8-point drop with 15/7 discordant has about 0.4. Qwen3-8B is the stronger model (62% at K=2), so a smaller drop is plausible and may be undetectable.
- **Limits:** the Qwen2.5 K comparison is post-hoc; both models have one seed and the same round-robin split; K=3 and K=4 questions overlap with the K=2 n=300 cell by construction (first 100).

---

## R-048 Pre-registration: Experiment C replication on Mistral and Qwen3-8B (`real_sinks_only`, `real_top10_ctx`, n=100 each)

**Status: pre-registered 2026-12-10, before any run. Cells `deleg2_c_mistral_hotpot`, `deleg2_c_qwen3_8b_hotpot`, identical splice code to `deleg2_c_qwen25_hotpot` (R-044). Analysis `scripts/analyze_delegation_context.py c` (now loops over the three models) and `n5a_finished`-style finished-only tables.**

- **Comparators (same 100 questions, already run):** `none`, `real` (`deleg2_{model}_hotpot`), `real_prefix` (`deleg2_x4_mistral_hotpot`; `deleg2_qwen3_8b_hotpot`).
- **Reference numbers:** Mistral none 17, real 34, real_prefix 43; Qwen3-8B none 19, real 64, real_prefix 69. Qwen2.5 (R-044): real 47, sinks_only 55, top10_ctx 68, prefix 64.
- **Primary (confirmatory), Holm over the two models:** H-C3 `real_top10_ctx` > `real` (exact McNemar, two-sided), one test per model.
- **Expected not to be informative on Qwen3-8B:** `real_prefix` − `real` is only +5 pp there (p = 0.23), so there is little room; I expect H-C3 to be underpowered on Qwen3-8B (power about 0.2 for a +5 pp effect). A null there will be reported as "no room above `real`", not as a failed replication.
- **Mistral:** the root runs out of turns often (real 12%, real_context 61%), so I will report the out-of-turns rate per arm and the accuracy among finished sessions next to the all-question numbers; the all-question comparison is the primary.
- **Secondary (descriptive):** `real_sinks_only` vs `real` (+8 pp on Qwen2.5, Holm p = 0.043: treated as unreplicated until it shows up on a second model); `real_top10_ctx` vs `real_prefix` (not different on Qwen2.5, p = 0.34); relayed tokens per question per arm.
- **Replication rule:** H-C3 is called replicated if `real_top10_ctx` − `real` is positive and Holm-significant on at least one new model and not significantly negative on the other.
- **Power (n = 100, McNemar vs real):** 0.96 at +17 pp, 0.59 at +9, 0.22 at +5.
- **Gate:** 10-question smoke on both models: splice counts exactly as `select_positions` gives (sinks = min(8, prompt_len); top10 = sinks + min(prompt_len − sinks, ceil(0.1·prompt_len)); answer tokens = child cache length − prompt_len), at least one splice per arm, no skipped question; a root that runs out of turns may have an empty answer (reported, not failed).
- **Limits:** the top-10% selection uses the sub-call's own answer-to-context attention (information the sender has); Qwen3 and Mistral run eager attention only for that selection, then switch back to sdpa.

---

## R-047 relay_scaling (Qwen2.5, Mistral): cache receiver time is flat at 0.03–0.05 s; the 4k and 8k text numbers are a memory-spill artifact, do not cite

**Run:** 2026-12-10, ACL queue step 10, `scripts/relay_scaling.py --lengths 1000 2000 4000 8000 --n 5` (4 articles at 8000 on Qwen2.5), RTX 4090 (24 GB). Timing only, no accuracy. Results in `results/relay_scaling/`.

| Model | Length | Cache receiver (s) | Text receiver (s) | Sender prefill (s) | Peak GB cache / text |
|---|---|---|---|---|---|
| Qwen2.5 | 1000 | 0.026 | 0.146 | 0.16 | 14.4 / 14.6 |
| Qwen2.5 | 2000 | 0.029 | 0.369 | 0.38 | 14.5 / 15.5 |
| Qwen2.5 | 4000 | 0.032 | 28.3 | 1.14 | 14.9 / 18.6 |
| Qwen2.5 | 8000 | 0.039 | 249.1 | 188.7 | 15.6 / **30.6** |
| Mistral | 1000 | 0.029 | 0.160 | 0.16 | 13.9 / 14.0 |
| Mistral | 2000 | 0.030 | 0.425 | 0.43 | 14.3 / 15.1 |
| Mistral | 4000 | 0.035 | 19.7 | 1.36 | 15.0 / 18.8 |
| Mistral | 8000 | 0.047 | 289.4 | 255.1 | 16.6 / **32.8** |

- **Clean part (1k–2k):** the receiver is 5.5× (1k) and 12.8–14× (2k) faster with the cache. Same first token on 5/5 (Qwen2.5 4/5 at 2k).
- **Artifact (4k–8k):** text time jumps 0.37 → 28 s between 2k and 4k, and the sender prefill jumps 1.1 s → 189–255 s between 4k and 8k. Peak memory of the text path reaches 30.6–32.8 GB on a 24 GB card, so these runs almost certainly spilled into shared system memory (not checked directly). The 565× and 872× speed-ups at 4k are a measurement artifact, not a property of the method.
- **What can be said:** the cache receiver cost is flat in length, and the cache path stays within VRAM. A crossover claim needs a rerun with a memory-safe text path (e.g. sdpa/flash attention, or chunked prefill) and a check of GPU memory spill.
- **Not shown:** accuracy; fan-out numbers K=1..8 are in the summary files but derive from the same timings, so they carry the same artifact above 2k.

---

## R-046 trunc15 vs fill15+mask (Qwen3-8B, 2Wiki, n=100): equivalent; the loss is the missing tail, not the zeros (pre-registered in R-040)

**Run:** 2026-12-10, `run.py` as pre-registered (no `--greedy`), `results/acl_trunc15/`. **Gate: passed**, `A_nopass`, `fill15` and `fill15_maskzero` reproduce the `v13_s3` per-question outcomes (0 of 100 differ for each).

| Config | Correct | Accuracy |
|---|---|---|
| A_nopass (no cache content) | 54/100 | 54.0% |
| fill15 (tail zeroed) | 34/100 | 34.0% |
| fill15_maskzero (tail zeroed and masked) | 36/100 | 36.0% |
| trunc15 (tail cut off) | 34/100 | 34.0% |

- **Primary, trunc15 vs fill15_maskzero:** −2.0 pp, 95% CI [−8.0, +4.0], 4/6 discordant, exact McNemar p = 0.754. TOST ±10 pp: 90% CI [−7.0, +3.0] → **equivalent** (H-T1 supported).
- **Secondary:** trunc15 vs fill15 0.0 pp (4/4, p = 1.0). trunc15 vs A_nopass −20.0 pp [−29, −10] (4/24, p = 0.0002). fill15_maskzero vs A_nopass −18.0 pp [−28, −8] (6/24, p = 0.0014). Holm over the four tests: trunc15 − A_nopass 0.0007, fill15_maskzero − A_nopass 0.0043, the other two 1.0.
- **Reading:** removing the last 15% of the relayed cache costs as much as zeroing it, with or without masking. So on this model/dataset the cost is the lost tail content, and zero-filling adds nothing on top. (Here the "real" arm A_nopass is the no-cache-content chain; all three corrupted arms are 18–20 points below it.)
- **Limits:** n = 100, one model, one dataset. The equivalence was powered at only about 0.45 for 20% discordance; here discordance was 10%, which is inside the well-powered range (0.86). That is why the TOST passed, not a reason to widen the claim.

---

## R-045 N5a, `real_context` (sub-call's context without its answer) on three models, n=100 each (pre-registered in R-039)

**Run:** 2026-12-10, ACL queue step 8, delegation v2, HotpotQA. `none`, `real`, `real_prefix` come from the earlier paper2-fanin runs on the same 100 questions.

| Model | none | real | real_context | real_prefix | context out of turns |
|---|---|---|---|---|---|
| Qwen2.5 | 21.0 | 47.0 | 45.0 | 64.0 | 18% |
| Mistral | 17.0 | 34.0 | **12.0** | 43.0 | **61%** |
| Qwen3-8B | 19.0 | 64.0 | 65.0 | 69.0 | 13% |

- **Primary, `real_context` vs `none` (Holm over 3 models):** Qwen3-8B +46.0 pp (47/1 discordant) Holm p < 0.0001; Qwen2.5 +24.0 pp [+12, +36] (33/9) Holm p = 0.0005; **Mistral −5.0 pp [−15, +5] (10/15) p = 0.42, not supported.** H-N1 holds on 2 of 3 models.
- **vs `real` (answer only):** Qwen2.5 −2.0 pp (p = 0.86), Qwen3-8B +1.0 pp (p = 1.0): same accuracy as the answer-only splice at about 11× the relayed tokens (≈304–331 vs ≈25–27). Mistral −22.0 pp (1/23, p < 0.0001).
- **vs `real_prefix` (context + answer):** `real_prefix` beats `real_context` by +19.0 pp on Qwen2.5 (p = 0.0003) and +31.0 pp on Mistral (31/0, p < 0.0001); on Qwen3-8B +4.0 pp (p = 0.39). The answer tokens still carry what the context cannot.
- **Caveat that matters:** `real_context` makes the root run out of turns far more often (Mistral 61%, Qwen2.5 18%, Qwen3 13%, against 0–13% for the other arms) and issue more sub-calls. Part of the Mistral loss is the root failing to finish, not the cache misleading it. I have not separated the two; the accuracy-given-finished numbers are not computed.
- **Limits:** gold passages go to the sub-agent, so this tests the relay channel, not retrieval. n = 100 per model; a 5-point effect has about 0.22 power.

**Addendum 2026-12-10, accuracy among finished sessions (`scripts/analyze_delegation_context.py n5a_finished`, CPU).** A session "finishes" if the root did not run out of turns. Finishing depends on the arm, so these are selected subsets and descriptive, not causal estimates.

| Model | none | real | real_context | real_prefix | real_context finished |
|---|---|---|---|---|---|
| Qwen2.5 | 21/100 = 21.0% | 47/99 = 47.5% | 45/82 = 54.9% | 64/98 = 65.3% | 82/100 |
| Mistral | 17/71 = 23.9% | 34/88 = 38.6% | 12/39 = **30.8%** | 43/87 = 49.4% | **39/100** |
| Qwen3-8B | 19/100 = 19.0% | 64/100 = 64.0% | 65/87 = 74.7% | 69/100 = 69.0% | 87/100 |

- **Mistral:** `real_context` finishes only 39 of 100 sessions. Among those 39 it gets 30.8% right, above `none` among its finished sessions (23.9%) and a little below `real` (38.6%). On the 34 questions where both `real_context` and `none` finished: 29.4% vs 8.8%, +20.6 pp [+5.9, +35.3], 8/1 discordant, p = 0.039 (descriptive). On the 38 where both `real_context` and `real` finished: 31.6% vs 34.2%, 1/2 discordant, p = 1.0.
- **Reading:** the Mistral all-question loss (12.0% vs 17.0% `none`) is mostly the root failing to finish, not wrong answers: `real_context` ran out of turns on 61 questions, on which `real` answered 21 correctly (34%) and `none` 14. When it does finish, the context-only cache is not worse than answer-only by a measurable amount. But `none` also runs out of turns on 29% of Mistral questions, so "finished" is a different set of questions in each arm.
- **Qwen2.5 and Qwen3-8B:** among sessions where both finished `real_context` is 7–9 points above `real` (not significant, p = 0.19 and 0.11), so the context-only splice is at least as good as the answer-only splice on the questions where it finishes.
- **What this changes:** H-N1 on Mistral stays "not supported" as pre-registered (all questions); the finished-only table is the explanation, not a replacement for it.

---

## R-044 Experiment C, which part of the child cache carries delegation (Qwen2.5, n=100; pre-registered in R-038)

**Run:** 2026-12-10, ACL queue step 7, cell `deleg2_c_qwen25_hotpot`. Baselines on the same 100 questions.

| Arm | EM | F1 | Relayed tokens / question | Out of turns |
|---|---|---|---|---|
| none | 21.0 | 27.1 | 0 | 0% |
| real (answer only) | 47.0 | 59.2 | 27.2 | 1% |
| real_sinks_only (8 first tokens + answer) | 55.0 | 66.4 | 34.6 | 0% |
| real_top10_ctx (8 + top 10% attended + answer) | **68.0** | 78.3 | 62.6 | 0% |
| real_prefix (whole prompt + answer) | 64.0 | 75.0 | 301.9 | 2% |

- **Primary 1, `real_top10_ctx` vs `real`:** +21.0 pp [+13, +30], 22/1 discordant, Holm p < 0.0001. **H-C1 supported:** 35 more relayed tokens recover more than the whole-prompt arm.
- **Primary 2, `real_sinks_only` vs `real`:** +8.0 pp [+2, +14], 9/1 discordant, Holm p = 0.043. **H-C2 (sinks add nothing) refuted**, though the evidence is modest (Holm p just under 0.05, 10 discordant pairs).
- **Others:** top10_ctx − sinks_only +13.0 pp (14/1, Holm p = 0.0029). top10_ctx vs real_prefix −4.0 pp [−10, +2] in favour of top10 (7/3, p = 0.34): not different from the full prefix at 1/5 of the tokens, but not shown equivalent either.
- **Caveat on "sinks":** the first 8 prompt tokens of the sub-call are not content-free (they start the chat template and the instruction), so the sinks gain may be instruction text, not a pure attention-sink effect. Not separated.
- **Mechanism check:** the 7.8-minute runtime is consistent with these arms issuing one sub-call per question. Smoke and exact splice counts passed (`verify_acl_queue.py`).
- **Limits:** one model, one dataset, n = 100. Differences under about 9 points are not resolvable at this n (power 0.59 at +9). top10 selection uses the sub-call's own answer-to-context attention, i.e. information the sender has; the claim is about which part of the sender's cache matters, not a deployable selector.

---

## R-043 Experiment A, K = 3 and 4 children (Qwen2.5, n=100; pre-registered in R-037)

**Run:** 2026-12-10, ACL queue steps 5–6. K = 2 is the n=300 cell restricted to the same 100 questions.

| Arm | K=2 | K=3 | K=4 |
|---|---|---|---|
| real | 38.0 | 41.0 | 25.0 |
| merge_concat | 38.0 | 41.0 | 25.0 |
| merge_right_aligned | 53.0 | 40.0 | 37.0 |
| real@text | 53.0 | 48.0 | 51.0 |
| none | 22.0 | 22.0 | 22.0 |

- **Gates passed:** `merge_concat` = `real` on 100/100 at K=3 and K=4; `none` identical across K (100/100).
- **H-K1 (right_aligned > concat):** K=3 **not supported** (−1.0 pp [−10, +9], 11/12, p = 1.0). K=4 +12.0 pp [+2, +22], 19/7, p = 0.029, **Holm over the two K values 0.058, not significant**. At K=2 on these 100 questions it was +15.0 pp (19/4, p = 0.0026).
- **H-K2 (right_aligned within −8 pp of text):** **not established.** K=3 −8.0 pp [−17, +1] (7/15, p = 0.13); K=4 **−14.0 pp [−24, −4]** (7/21, p = 0.0125), i.e. worse than text. At K=2: 0.0 pp.
- **Observation (not pre-registered):** right_aligned falls with K (53 → 40 → 37) while same-content text stays at 48–53. The K=2 fan-in recovery of R-035 does not extend unchanged to more children. Gold in several children at K=4: right_aligned +13.3 pp over concat (15/4, p = 0.019, descriptive); gold in one child shows no difference (n = 17–25).
- **Limits:** one model, n = 100, round-robin passage split, K=3/4 from a single seed. Only the K=4 gap to text and the K=2 gaps are individually beyond noise.

---

## R-042 Experiment A, merge order swap, n=300 on three models: right_aligned is order-invariant; concat's order effect is real but cancels in total accuracy (pre-registered in R-037)

**Run:** 2026-12-10, ACL queue steps 2–4. Forward arms from the paper2-fanin n=300 cells, reversed arms from `p2_fanin_order_*`.

| Model | Arm | Forward | Reversed | Diff (pp) | Exact prediction agreement |
|---|---|---|---|---|---|
| Qwen2.5 | concat | 35.3 | 40.0 | −4.7 [−11.7, +2.3], p = 0.23 | 92/300 = 30.7% |
| Qwen2.5 | right_aligned | 48.7 | 49.0 | −0.3 [−1.0, 0.0], 0/1 discordant | 295/300 = 98.3% |
| Mistral | concat | 28.7 | 30.7 | −2.0 [−8.3, +4.7], p = 0.61 | 78/300 = 26.0% |
| Mistral | right_aligned | 34.0 | 34.0 | 0.0 [−1.0, +1.0], 1/1 | 290/300 = 96.7% |
| Qwen3-8B | concat | 46.3 | 48.0 | −1.7 [−8.3, +5.0], p = 0.69 | 145/300 = 48.3% |
| Qwen3-8B | right_aligned | 58.0 | 57.7 | +0.3 [0.0, +1.0], 1/0 | 298/300 = 99.3% |

- **H-A1 supported:** right_aligned reversed is TOST-equivalent within ±5 pp on all three models (90% CIs within [−1.0, +1.0]); agreement 96.7–99.3% (raw aggregator token ids identical 95.0–97.0%), the remainder being floating-point order.
- **H-A3 supported:** agreement is far lower for concat (26–48%) than right_aligned; paired one-sided agreements 203/0, 212/0, 154/1 (p < 0.0001 each).
- **H-A2 as pre-registered is NOT supported.** Concat accuracy does not differ significantly between orders on any model (p = 0.23, 0.61, 0.69). The pre-registered power figure assumed a one-directional difference; in fact the order effect flips sign with where the gold passage sits and cancels in the total.
- **What does show the order effect (descriptive, by gold-child, n = 70 / 65 / 165):** concat gets child0-only questions right 10.0 / 11.4 / 32.9% forward and 60.0 / 48.6 / 64.3% reversed (Qwen2.5 / Mistral / Qwen3), and child1-only questions 60.0 / 50.8 / 67.7% forward vs 12.3 / 12.3 / 26.2% reversed. Whichever child is merged first loses; right_aligned gives the same accuracy in both orders (e.g. Qwen2.5 child0-only 48.6/48.6, child1-only 55.4/55.4).
- **Reading:** concat's apparent accuracy depends on which child is first and on where the evidence is, and only coincidentally evens out over a balanced 300-question set. Right-aligned positions remove the dependence.
- **Limits:** per-gold-child subgroups are descriptive and not corrected. One run per order, same seed.

---

## R-040 Pre-registration: Qwen3-8B 2Wiki, truncating the cache (trunc15) vs zero-filling plus masking it (fill15+mask)

**Status: pre-registered 2026-12-09, before any run. Worktree `LAKV_wt/acl-main-upgrades`, script `scripts/analyze_trunc_vs_fill.py`.**

- **Question:** the fill15 result on Qwen3-8B 2Wiki (54 none / 34 fill15 / 36 masked) leaves open whether the loss comes from the zeroed span itself or from the cache being shorter or differently positioned. `trunc15` removes the 15% span instead of filling it.
- **Run:** `A_nopass A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero A_nopass_audit_real_trunc15`, n=100 (first 100 of the v13_s3 questions), same flags as v13_s3 (no `--greedy`).
- **Gate (must pass before reading anything else):** `A_nopass`, `fill15`, `fill15_maskzero` per-question flags reproduce `matrix-runner/results/v13_s3/run_20261119_180233/experiment_results.json`. If not, stop and report; do not analyse trunc15.
- **Primary:** `trunc15` vs `fill15_maskzero`, paired. Exact two-sided McNemar; paired bootstrap CI (10,000, seed 0); TOST equivalence via 90% CI, margin ±10 points.
- **Hypothesis H-T1:** trunc15 ≈ fill15+mask (equivalent within ±10 points), i.e. what hurts is the missing content, not the zeroing.
- **Secondary (descriptive):** trunc15 vs `none` and vs fill15 (zeroed). No Holm family: only the primary is confirmatory.
- **Power (Monte Carlo, `scripts/power_acl.py`):** TOST ±10 points at n=100 has power 0.86 / 0.45 / 0.17 at 10% / 20% / 30% discordance; McNemar 0.54 at 15/5 discordant, 0.18 at 10/5. A non-equivalent or inconclusive result at 20%+ discordance is therefore expected and will not be read as evidence of a difference.
- **Not shown / limits:** one model, one dataset, n=100.

---

## R-039 Pre-registration: N5a, `real_context` delegation arm on three models (steps 70–72)

**Status: pre-registered 2026-12-09, before any run. Script `scripts/analyze_delegation_context.py n5a`.**

- **Question:** in delegation v2 the spliced child KV covers only the answer tokens (about 27 relayed tokens per question on Qwen2.5). `real_context` splices the child's prompt-context positions instead. Does the context carry the signal?
- **Runs:** `deleg2_n5a_{qwen25,mistral,qwen3_8b}_hotpot`, n=100 each, arm `real_context`, compared with `none`, `real`, `real_prefix` already on the same questions.
- **Primary:** `real_context` vs `none`, per model, exact McNemar, Holm over the 3 models. Secondary: vs `real` and vs `real_prefix`.
- **Hypothesis H-N1:** `real_context` > `none` on every model (the context positions carry usable content). No directional claim vs `real_prefix`.
- **Reference (Qwen2.5, first 100 questions):** none 21%, real 47%, real_prefix 64%.
- **Limits:** gold passages go to the sub-agent in this setup, so this is a relay-channel test, not a retrieval test. n=100 per model; a 5-point effect has about 0.22 power.

---

## R-038 Pre-registration: Experiment C, which part of the child cache carries delegation (`real_sinks_only`, `real_top10_ctx`)

**Status: pre-registered 2026-12-09, before any run. Cell `deleg2_c_qwen25_hotpot`, n=100, Qwen2.5, delegation v2, HotpotQA. Script `scripts/analyze_delegation_context.py c`.**

- **Arms:** `real_sinks_only` splices only the first 8 prompt positions (attention sinks) plus the answer tokens; `real_top10_ctx` splices the answer tokens plus the 10% of prompt positions (at or after position 8) with the highest mean answer-to-context attention (computed in eager attention, layers and heads averaged; ties go to the earlier position). Kept subsets are re-based contiguously at the root cache length with per-token RoPE shifts.
- **Comparators:** `real`, `real_prefix`, `none` already on the same first 100 questions.
- **Primary (two tests, Holm over 2):** `real_sinks_only` vs `real`, and `real_top10_ctx` vs `real`, exact McNemar plus paired bootstrap CI.
- **Hypotheses:** H-C1 `real_top10_ctx` > `real` (a small attention-selected slice of the context recovers part of the `real_prefix` gain of +17 points). H-C2 `real_sinks_only` ≈ `real` (sinks alone add nothing). Neither is assumed; both outcomes are reportable.
- **Power (n=100, McNemar vs real):** 0.96 at +17 points, 0.59 at +9, 0.22 at +5, 0.05 at +2. Differences under about 9 points are not resolvable.
- **Reported alongside:** relayed tokens per question per arm (logged splice counts).
- **Gate:** 10-question smoke: kept counts match `select_positions` (sinks = 8 + answer tokens; top10 = ceil(0.1·prompt_len) + answer tokens), no NaN, no silent truncation.

---

## R-037 Pre-registration: Experiment A, fan-in merge order and number of children

**Status: pre-registered 2026-12-09, before any run. Cells `p2_fanin_order_{qwen25,mistral,qwen3_8b}_n300`, `p2_fanin_k3_qwen25_n100`, `p2_fanin_k4_qwen25_n100`. Script `scripts/analyze_fanin_order_k.py`.**

- **Background:** at n=300 split by which child holds the gold passage, concat real is starved on child 0 (Qwen2.5 real 10.0 / 60.0 / 36.4 for child0-only / child1-only / both; right_aligned 48.6 / 55.4 / 46.1; Mistral 11.4 / 50.8 / 27.3 vs 30.0 / 36.9 / 34.5; Qwen3 32.9 / 67.7 / 43.6 vs 62.9 / 64.6 / 53.3).
- **Design (order swap):** replay the saved children with the child order reversed in `merge_concat_rev` and `merge_right_aligned_rev`. Right-aligned positions do not depend on slot order and attention is permutation-invariant over keys, so right-aligned is expected to match up to floating-point order. Concat is not.
- **Hypotheses:**
  - H-A1: `merge_right_aligned_rev` is equivalent to `merge_right_aligned` on paired accuracy within ±5 points (TOST via 90% CI) on all three models, and exact prediction agreement is at least 99%.
  - H-A2: `merge_concat_rev` differs from `merge_concat` (McNemar, Holm over 3 models), with the accuracy by gold child flipping.
  - H-A3: prediction agreement is lower for concat than for right_aligned (paired).
- **K scaling (Qwen2.5, n=100, K=3 and K=4):** arms `real`, `merge_concat`, `merge_right_aligned`, `real@text`, `none`. H-K1: right_aligned > concat at K=3 and K=4 (McNemar, Holm over the 2 K values). H-K2: right_aligned is non-inferior to `real@text` with margin −8 points (underpowered, see below).
- **Gates:** `merge_concat` must equal `real` per question at K=2 (10/10 in smoke); `none` must be identical across K.
- **Power (`scripts/power_acl.py`):** order cells n=300: right_aligned TOST ±5 power at least 0.997 if discordance ≤3%, 0.73 at 10%, 0.24 at 20%; concat McNemar 0.999 (14/3% discordant), 0.76 (10/4%). K cells n=100: RA vs concat McNemar 0.82 (17/3.7%), 0.58 (12/3%), 0.22 (8/3%); RA vs text non-inferiority 0.71 at 13.3% discordance. K scaling is a one-model, n=100 check and is exploratory unless the effect is large.
- **Limits:** K=3 and K=4 use round-robin passage splits; K=2 logs are replayed from `paper2-fanin` (staged with `scripts/stage_fanin_logs.py`).
- **Harness:** no local paths in harness code, so cells can be wrapped for Modal (Llama-3.1-8B and a 14B scale-up are planned there, not locally).

---

## R-036 Mistral chain on 2WikiMultihopQA (n=300): real 39.3 vs none 18.0; wrong = none; zero-filled cache collapses to 0

**Run:** cell `chain_mistral_2wiki` (queue step 57, 9 Dec 08:42-15:38, 416 min), `LAKV_wt\matrix-runner`. Mistral-7B-Instruct-v0.3,
2WikiMultihopQA, chain, passages hidden from receivers, frozen settings (template b, 128 tokens), n = 300 per arm, arms: real, real@text
(here = the previous agent's **message** as text), none, wrong, zeroed, random. Rows in `results/matrix/chain_mistral_2wiki/<arm>.jsonl`.
Analysis: `scripts/paper_analyses.py` on a scratch root holding only this cell, plus my own paired exact McNemar and 10,000-resample
bootstrap (seed 0) on the saved rows.

| Arm | n | EM | F1 | Any-agent limit hit | EM, hits counted wrong |
|---|---|---|---|---|---|
| real (cache) | 300 | 39.3 | 49.3 | 160 | 13.0 |
| real@text (message) | 300 | 31.0 | 40.8 | 142 | 14.7 |
| none | 300 | 18.0 | 24.3 | 188 | 3.3 |
| wrong | 294 | 21.4 | 26.7 | 178 | 5.1 |
| zeroed | 300 | 0.0 | 0.3 | 300 | 0.0 |
| random | 300 | 0.0 | 0.6 | 300 | 0.0 |

**Paired statistics (as scored):**
- real vs none: 80 / 16, p = 2e-11, +21.3 [+15.3, +27.3].
- real vs wrong: 63 / 12, p = 2e-09, +17.3 [+11.9, +22.8] (294 pairs).
- real vs message text: 44 / 19, p = 0.0022, +8.3 [+3.3, +13.3]. Holm over the five arm-vs-real comparisons: 0.0022 still holds.
- real vs zeroed and real vs random: 118 / 0 each, p = 6e-36, +39.3.
- **wrong vs none: 24 / 15, p = 0.20, +3.1 [-1.0, +7.1]. The wrong cache is not different from no cache.**
- Hits counted wrong: real vs none +9.7 (p = 1e-6), real vs wrong +7.1 (p = 5e-4); **real vs message text -1.7 [-5.7, +2.0], p = 0.5
  (not significant under this view).**

**Integrity:**
- 6 questions have no length-matched donor (qids 72, 80, 129, 131, 162, 257); wrong scores the other 294. Real EM is 66.7 on those 6
  and 38.8 on the rest.
- Limit hits (real arm): Reasoner 131, Verifier 113, Finalizer 0 of 300. The real arm EM (39.3) equals the real arm in R-033: same
  rows, as expected under greedy decoding.
- Zeroed and random: every question has at least one agent at the cap (Verifier 287/294, Finalizer 284/287 of 300). Final answers are
  junk: zeroed mean 473 chars, 83% over 150 chars, text such as "the question the question What is a question ..."; random 122
  chars, 31% over 150, mixed tokens and replacement characters. I read the first three answers of each, not all.
- Other arms: no junk; abstentions 16.0% real, 18.3% message text, 22.1% wrong, 9.3% none.

**Interpretation:**
- Same pattern as Qwen3-8B and Qwen2.5 on HotpotQA: content matters, a wrong cache gives about the no-cache level, and the receiver
  is not pushed below none.
- **Zero-fill collapses Mistral here too** (0.0 vs 39.3 real), consistent with the zero-fill result for Mistral. In this chain cell
  the zeroed arm is a whole zeroed cache, not a dose.
- The message-text gap (-8.3) replicates the HotpotQA direction (R-009), but it is not significant when limit hits are counted wrong.
  Report both views.

**Not shown:** no masked arm in this cell, so zero-fill damage vs information loss is not separated here (that is the dose curve).
No same-content text arm here (it is `b1_mistral_2wiki`, R-033).

**Paper status:** no `\pending` filled by this cell alone; the 2Wiki Mistral chain numbers can be used where the Mistral 2Wiki
real vs none is cited.

---

## R-035 Fan-in merge on Qwen3-8B (n=300): the fan-in loss is real here too, and right-aligned positions fix it (58.0 vs 46.3, p=2e-6)

**Run:** cell `p2_fanin_merge_qwen3_8b_n300` (queue step 56, 9 Dec 04:27-08:42, 255 min), worktree `LAKV_wt\paper2-fanin`, commit
`285880b`. Qwen3-8B (thinking off), HotpotQA 0-299, frozen settings (template b, 128 tokens). Arms as in R-016: real, merge_concat,
merge_right_aligned, merge_reencode, real@text. Paired exact McNemar; 10,000 paired bootstrap resamples, seed 0 (my own script on the
saved rows; Holm not applied, see below).

| Arm | n | EM | EM, hits counted wrong | vs real (arm-only / real-only) | Diff, 95% CI | p |
|---|---|---|---|---|---|---|
| real (concat) | 300 | 46.3 | 31.3 | | | |
| merge_concat | 300 | 46.3 | | identical to real | | |
| **merge_right_aligned** | 300 | **58.0** | 40.3 | 45 / 10 | **+11.7 [+7.0, +16.3]** | 2.1e-06 |
| merge_reencode | 300 | 57.3 | 40.0 | 42 / 9 | | 3.4e-06 |
| real@text | 300 | 56.3 | 38.3 | | | |

**Other paired comparisons:**
- right_aligned vs text: +1.7 [-2.7, +6.0], 26 / 21, p = 0.56.
- reencode vs right_aligned: -0.7 [-4.0, +2.7], 13 / 15, p = 0.85.
- reencode vs text: +1.0 [-3.7, +5.7], p = 0.77.
- real vs text: -10.0 [-15.0, -5.0], 15 / 45, p = 0.00013 (the original fan-in loss).
- Holm over {right_aligned, reencode} (as pre-registered in R-013): both p are below 1e-5, so the adjustment does not change either.

**Integrity:**
- merge_concat equals real on 300 of 300 questions, as on the other models (the replay is exact).
- Limit hits at 128 tokens: Reasoner-side agent 0 hit 61 of 300, agent 1 hit 63, Finalizer 0 (identical in every arm, because the
  children are shared). The conclusion holds with hits counted wrong (31.3 vs 40.3 vs 38.3).
- Raw final answers (per-question log): 0 of 300 with repeated characters, CJK or code in any arm; none over 150 chars for
  right_aligned or text, 4 of 300 for real (concat); mean length 19 chars (real), 14 (right_aligned), 13 (text). Abstentions
  ("None", "Not ..."): 18 real, 4 right_aligned, 6 text. The excess abstention under concatenation matches R-019 (the loss is abstention).

**Interpretation:**
- **The fan-in loss is not a Qwen2.5 quirk.** It appears on all three models: Qwen2.5 35.3 vs 48.7, Mistral (R-016), and now Qwen3-8B 46.3 vs 58.0.
- **Qwen3's QK-norm does not protect here.** In the dose curves QK-norm made zero-fill harmless; this loss comes from positions (the
  earlier block is under-read), so it is a different mechanism and the architecture does not remove it.
- Right-aligned positions and re-encoding both recover the loss and land at text level; the cheap fix equals the expensive one.
- Qwen3 limit hits are frequent (about 20% for each early agent), so I report both scorings.

**Not shown:** the attention probe and the X3 geometry tests (start-aligned, gaps) were run on Qwen2.5 only; nothing here tests
why Qwen3 loses, only that it does.

**Paper status:** `\pending{Qwen3-8B fan-in.}` in `docs/latex/v2/sections/06_fanin.tex` replaced with the numbers above.

---

## R-034 Content-matched cell on Qwen3-8B 2WikiMultihopQA (pre-registered): cache = same-content text, equivalent within 1.3 points

**Run:** cell `b1_qwen3_8b_2wiki` (queue step 55, 8 Dec 21:28 - 9 Dec 04:27, 419 min). Qwen3-8B (thinking off), 2WikiMultihopQA, chain,
passages hidden from the receivers, frozen settings (template b, 128 tokens), n = 300 per arm. Results:
`results/matrix/b1_qwen3_8b_2wiki/{real,real_text,wrong,wrong_text}.jsonl`. Analysis: `scripts/paper_analyses.py` on a scratch root
holding only this cell; paired exact McNemar; 10,000 paired bootstrap resamples, seed 0.

| Arm | n | EM | F1 | Any-agent limit hit | EM, hits counted wrong |
|---|---|---|---|---|---|
| real (cache) | 300 | 57.7 | 65.7 | 169 | 23.7 |
| real@text (same-content text) | 300 | 57.0 | 64.7 | 169 | 23.3 |
| wrong (cache) | 296 | 24.7 | 27.9 | 160 | 10.8 |
| wrong@text | 296 | 24.3 | 27.2 | 160 | 10.5 |

**Paired statistics:**
- real vs real@text: 2 / 0 discordant (p = 0.50, 300 pairs).
- **TOST** (margin +/-5 points, fixed 7 Dec before the cell ran), real - real@text, 90% CI: EM +0.7 [+0.0, +1.3]; EM with hits counted
  wrong +0.3 [+0.0, +0.7]; F1 +1.0 [+0.3, +1.7]. **Equivalent on all three; every CI lies inside +/-2.**
- wrong vs wrong@text: 1 / 0 (p = 1.0, 296 pairs).
- real vs wrong: 104 / 6, p < 1e-15 (296 pairs), EM -33.1 [-38.9, -27.4]; real@text vs wrong@text: 103 / 6.
- Receiver prefill: 189 tokens (cache) vs 2,854 (same-content text), 15.1x less.

**Integrity:**
- 4 questions have no length-matched donor (qids 80, 131, 162, 248); the wrong arms score the other 296. Real EM is 50.0% on those 4
  and 57.8% on the rest.
- Limit hits (real arm): Reasoner 162, Verifier 59, Finalizer 0 of 300. In the wrong arms the per-agent log shows hits only for
  agent 0 (160, 0, 0); I did not investigate why agents 1 and 2 log none there.
- Raw answers (A6): mean length 16 chars cache, 15 text; none over 150 chars; empty 0%. Abstentions 10.0% real, 9.7% real@text,
  18.2% wrong, 19.3% wrong@text. I did not read individual generations beyond these format statistics.

**Interpretation:**
- **The pre-registered equivalence passes on the sixth and last content-matched cell.** All six cells (3 models on HotpotQA, 3 on
  2Wiki) are now equivalent within the margin.
- Wrong content scores the same through either channel; wrong is about 33 points below real on this cell. No `none` arm in this cell
  (it is in `chain_qwen3_8b_2wiki`, later in the queue).

**Not shown:** anything beyond n = 300, these two datasets and three models; latency (prefill tokens only).

**Paper status:** Qwen3-8B 2Wiki row filled in `tab:equiv` in `docs/latex/v2/sections/04_relay_vs_text.tex`.

---

## R-033 Content-matched cell on Mistral 2WikiMultihopQA (pre-registered): cache = same-content text, equivalent within 1 point

**Run:** cell `b1_mistral_2wiki` (queue step 54, 8 Dec 15:43–21:28, 345 min). Mistral-7B-Instruct-v0.3, 2WikiMultihopQA, chain,
passages hidden from the receivers, frozen settings (template b, 128 tokens), n = 300 per arm. Results:
`results/matrix/b1_mistral_2wiki/{real,real_text,wrong,wrong_text}.jsonl`; per-question logs:
`logs/run_condition/Mistral-7B-Instruct-v0.3/2wikimultihopqa_A_nopass*_b1_tok128_b1_seed0.jsonl`. Analysis:
`scripts/paper_analyses.py` on a scratch root that holds only this cell (the full run crashes while step 55's cell is half
finished, because it expects a `real` arm in every cell). Paired exact McNemar; 10,000 paired bootstrap resamples, seed 0.

| Arm | n | EM | F1 | Any-agent limit hit | EM, hits counted wrong |
|---|---|---|---|---|---|
| real (cache) | 300 | 39.3 | 49.3 | 160 | 13.0 |
| real@text (same-content text) | 300 | 39.7 | 49.4 | 156 | 13.3 |
| wrong (cache) | 291 | 18.9 | 24.0 | 179 | 3.8 |
| wrong@text | 291 | 18.6 | 23.6 | 175 | 4.1 |

**Paired statistics:**
- real vs real@text: 1 / 2 discordant (p = 1.0, 300 pairs). The final answer is identical on 286 of 300 questions.
- **TOST** (margin ±5 points, fixed on 7 Dec before this cell ran), real − real@text, 90% CI: EM −0.3 [−1.0, +0.3]; EM with
  hits counted wrong −0.3 [−0.7, 0.0]; F1 −0.2 [−0.8, +0.5]. **Equivalent on all three; every CI lies inside ±1.**
- wrong vs wrong@text: 1 / 0 (p = 1.0, 291 pairs). The same wrong content scores the same through either channel.
- real vs wrong: 68 / 11, p = 3.5e-11 (291 pairs), EM −19.6 [−25.1, −14.1]. real@text vs wrong@text: 70 / 11, p = 1.2e-11.
- Receiver prefill: 166 tokens (cache) vs 3,021 (same-content text), 18.2× less.

**Integrity:**
- 9 questions have no length-matched donor within 5% (qids 48, 72, 80, 129, 131, 162, 223, 248, 257); both wrong arms score the
  other 291. Real EM is 66.7% on those 9 and 38.5% on the rest.
- Limit hits: the Reasoner and Verifier hit the 128-token cap on 131 and 113 of 300 questions (real arm); the Finalizer on 0 of
  300 in every arm. Same pattern as the Mistral HotpotQA cell. The equivalence also holds with hits counted wrong.
- Raw answers: no junk in any arm (0 of 300 final answers with repeated characters, CJK or code; mean length 18 chars cache, 17
  text; none over 150 chars, 3 of 291 in the wrong arm). Abstentions ("None", "Not specified…"): 16.0% real, 16.0% real@text,
  23.0% wrong, 22.7% wrong@text. Wrong-arm answers are fluent but wrong entities, e.g. gold "The Mask Of Fu Manchu" → "Blind
  Shaft", gold "Galați" → "Romania".

**Interpretation:**
- **The pre-registered equivalence passes on a second dataset for Mistral.** With R-019, five of the six content-matched cells
  are done; only Qwen3-8B on 2Wiki (step 55, running) remains.
- Wrong content costs the same through either channel, so the channel adds nothing in either direction.
- Wrong is about 20 points below real. Whether wrong is below the no-cache floor on this cell cannot be said: this cell has no
  `none` arm (it is in `chain_mistral_2wiki`, step 57).

**Does not show:** Qwen3-8B on 2Wiki; wrong vs none on Mistral 2Wiki; latency; a 512-token control on 2Wiki (the 128-token cap
cuts the Reasoner/Verifier text in about 40% of questions).

**Paper status:** fills the "Mistral 2Wiki" row of Table `tab:equiv` in `04_relay_vs_text.tex` (39.3, 39.7, −0.3 [−1.0, +0.3]).
The Qwen3-8B 2Wiki row stays `\pending`.

---

## R-032 C1 dose curve (Qwen3-8B, QK-norm): zeroed = masked at every dose, as predicted

**Run:** grid `c1_dose_qwen3_8b` (queue step 53, 8 Dec 12:07–15:43, 216 min), same design as R-030 and R-031, Qwen3-8B
(thinking off), frozen settings, n = 100 per cell, 100/100 scored. Results: `results/grids/c1_dose_qwen3_8b.jsonl`. Paired
exact McNemar; 5,000 paired bootstrap resamples, seed 0.

| Damaged | 0 | 5% | 10% | 20% | 40% |
|---|---|---|---|---|---|
| Zeroed | 67 | 61 | 58 | 53 | 43 |
| Masked | 67 | 61 | 57 | 53 | 43 |
| Masked − zeroed (b / c, p) | — | 0 / 0, 1.0 | 0 / 1, 1.0 | 1 / 1, 1.0 | 1 / 1, 1.0 |
| Identical predictions | — | 96/100 | 96/100 | 93/100 | 88/100 |
| Masked vs intact (b / c, p) | — | 3 / 9, 0.15 | 5 / 15, 0.041 | 7 / 21, 0.013 | 7 / 31, 0.0001 |

**Integrity:**
- Zeroed and masked answers are word-for-word the same on 88–96 of 100 questions.
- F1 zeroed vs masked: 0.746 / 0.739 (5%), 0.720 / 0.703, 0.655 / 0.660, 0.534 / 0.535.
- There is no garbage: 3/100 non-ASCII answers in every cell, no long rambling answers.

**Interpretation:**
- **The pre-stated prediction holds.** On a QK-norm model, where zeros win 0% of heads (R-023, predicted zero capture
  0.014), zero-filling is indistinguishable from masking at every dose.
- Together with R-030 and R-031, the three models line up in the order the probe predicted:

  | Model | Heads where zeros win | Masked − zeroed at 10% |
  |---|---|---|
  | Mistral | 73% | 44 points |
  | Qwen2.5 | 53% | 38 points |
  | Qwen3 | 0% | −1 point |

- Qwen3's decline with dose (67 → 43, significant from 10%) is the same in both arms. It is the cost of removing the
  content, not damping.
- This is the accuracy-level confirmation that the zero-fill damage is architecture-dependent and predictable.

**Does not show:** more than 3 models at the accuracy level (N6b); damage away from the end of the cache (N7).

---

## R-031 C1 dose curve (Mistral): steeper than Qwen2.5, as the zero-capture ranking predicts

**Run:** grid `c1_dose_mistral` (queue step 52, 8 Dec 06:22–09:08; all 10 cells written, 100/100 each), same design as
R-030, Mistral-7B, frozen settings (v2_neutral_b, 128 tokens). Results: `results/grids/c1_dose_mistral.jsonl`.

| Damaged | 0 | 5% | 10% | 20% | 40% |
|---|---|---|---|---|---|
| Zeroed | 52 | 37 | **5** | **0** | 0 |
| Masked | 52 | 50 | 49 | 38 | 36 |
| Masked vs zeroed (b / c, p) | — | 17 / 4, 0.007 | 45 / 1, 1e-12 | 38 / 0, 7e-12 | 36 / 0, 3e-11 |

**Interpretation:** the same shape as Qwen2.5, but steeper. At 10% Mistral is at 5 against Qwen2.5's 17, and at 20% at 0
against 11. That is the order the zero-capture probe predicts: zeros win 73% of heads on Mistral and 53% on Qwen2.5
(R-023). Masked damage stays small to 10% (−3) and grows at 20–40% (−14 to −16).

**Integrity (raw outputs read 8 Dec):**
- Masked answers are short and fluent.
- Zeroed answers at 10–40% ramble and repeat: 55–66/100 are over 100 characters, for example "The Hork-Bajir Hork-Bajir
  the Hork-Bajir". Mistral does not produce the non-ASCII junk Qwen2.5 does.
- **EM overstates the 10% collapse.** EM is 5, but the gold answer is contained in 30/100 answers (masked: EM 49,
  contained 60; F1 0.14 vs 0.62).
- At 20%, EM is 0, contained 10, F1 0.03 (masked F1 0.48).
- The gap is large on every metric. Report contained / F1 next to EM.

The queue hung after this step: the console pipeline stalled, so no END line was written. The results are complete
regardless.

**Does not show:** Qwen3 (step 53, the QK-norm test).

---

## R-030 C1 dose curve (Qwen2.5): zero-filling 5% of the cache costs 23 points, masking the same 5% costs nothing; 10% zeroed = no cache

**Run:** grid `c1_dose_qwen25` (queue step 51, 8 Dec 02:12–06:22, 250.5 min), `LAKV_wt\matrix-runner`, Qwen2.5-7B,
HotpotQA chain, cache relay, real arm, test qids 0–99, greedy. The damaged slots are the last `frac` of the relayed cache
at every hop; "zeroed" fills them with zeros (K = V = 0), "masked" removes them from attention. Results:
`results/grids/c1_dose_qwen25.jsonl`; per-question logs `logs/run_condition/Qwen2.5-7B-Instruct_0311af/hotpotqa_A_nopass_audit_real_fill*`.
Paired exact McNemar; 5,000 paired bootstrap resamples, seed 0.

| Damaged fraction | Zeroed | Masked | Masked − zeroed | Masked vs intact (57) |
|---|---|---|---|---|
| 0 | 57 | 57 | — | — |
| 5% | **34** | 62 | +28 [+18, +39], 32 / 4, p = 2e-6 | +5, p = 0.23 |
| 10% | **17** | 55 | +38 [+28, +48], 39 / 1, p = 8e-11 | −2, p = 0.82 |
| 20% | 11 | 50 | +39 [+30, +49], 39 / 0, p = 4e-12 | −7, p = 0.23 |
| 40% | 5 | 36 | +31 [+21, +41], 32 / 1, p = 8e-9 | −21 [−32, −10], p = 0.0005 |

For reference, no cache at all is 18.3 (R-009, n = 300).

**Integrity:** 100/100 scored in every cell; the two frac-0 cells read the same log (identical, as they must be).
Raw predictions:
- Zeroed 40%: 39/100 predictions contain non-ASCII junk (for example `"tleby B. 寡转移C. …"`).
- Masked 40%: 4/100, and the answers stay fluent ("No. The context does not mention …").
- At 5%, both arms are clean text; the zeroed arm's errors are wrong answers ("not provided"), not garbage.

**Interpretation:**
- **The zero-fill penalty is not proportional to the information removed.** Masking shows what is lost by removing the
  content: nothing up to 20% (within noise), −21 at 40%.
- Zero-filling the same slots costs 23 points at 5% and reaches the no-cache level at 10%.
- The difference (masked − zeroed, 28–39 points) is the cost of the zeros themselves: an allocation error, exactly as
  Eq. damping predicts for a model where zeros win 53% of heads (R-023).
- This is the accuracy link the attention probe lacked, on one model: a little zero mass does a lot of harm on a
  no-QK-norm model.

**Does not show:**
- Mistral and Qwen3 (steps 52–53; Qwen3, with QK-norm, is the prediction test: zeroed ≈ masked).
- Damage placed anywhere other than the end of the cache.
- n = 100, one seed (greedy).

---

## R-029 R2: Qwen3-8B delegation: the cache is read (+45 over none), the context splice equals text (69 = 69), and the [stdout] text arm is invalid on Qwen3

**Run:** cell `deleg2_qwen3_8b_hotpot` (queue step 50, 7 Dec 22:35 – 8 Dec 02:12, 216.8 min), `LAKV_wt\paper2-fanin`,
Qwen3-8B (thinking off), n = 100, 7 arms, 100/100 rows each. Checker:
`python scripts\check_deleg2.py --cell deleg2_qwen3_8b_hotpot --results_root results\matrix --log_root logs\run_condition --model_dir "Qwen3-8B*"`;
other pairs from the `correct` fields (exact McNemar, 5,000 paired bootstrap resamples, seed 0).

| Arm | Accuracy | Turn limit | Paired comparison |
|---|---|---|---|
| real (cache, answer only) | **64.0** | 0 | vs none +45 [+35, +55], 46 / 1, p < 1e-12 |
| real_prefix (cache + context) | **69.0** | 0 | vs real +5 [−1, +11], p = 0.23; vs bare text 0 [−4, +4], 2 / 2, p = 1.0 |
| real_bare@text (answer as text + turn marker) | **69.0** | 0 | vs real +5 [−1, +12], 8 / 3, p = 0.23 |
| real@text (`[stdout]` format) | 2.0 | **98** | **invalid, see below** |
| none | 19.0 | 0 | |
| wrong | 15.6 (96 scored) | 0 | real vs wrong +49, 47 / 0, p < 1e-12 |
| zeroed | 18.0 | 0 | real vs zeroed +46, 46 / 0; zeroed vs none −1, 0 / 1, p = 1.0 |

**The `[stdout]` text arm is a format failure on Qwen3, not a result.** Raw turns (qid 0):
- The root writes ```` ```python\nllm_query(...)\n ```` and stops.
- The harness appends `[stdout]\n…'Yes, both … were American.'\n` with no turn marker.
- Qwen3 then emits ```` ```\n``` ````, closing the fence with an empty code block. That block prints `[stdout]\n`, and the
  cycle repeats until the turn limit.

98/100 rows hit the turn limit this way, although the sub-agent's answer was correct. On Qwen2.5 and Mistral the same arm
worked (64, 42). Do not cite 2%. The valid text comparison on Qwen3 is `real_bare@text`, which reads the same answer
string followed by a turn marker (child answers identical across arms, 100/100).

**Integrity:**
- Every arm delegated on 100/100 questions (no "no llm_query" rows, no nudges), unlike Qwen2.5 and Mistral (10 each).
- The answer-only arm's errors include the known misread: qid 0, where the child says "Yes, … American" and the root
  answers "no".
- real_prefix and real_bare@text agree on 96/100 scores (88/100 identical strings). That is two different channels, not
  a copy.

**Interpretation:**
- **Delegation now holds on 3 models.** The relayed answer cache is read: +45 over none, and wrong and zeroed are at the
  none level.
- The answer-only gap to text is −5 (ns) on Qwen3, against −8 (ns) on Mistral and −17 (significant) on Qwen2.5.
- With its context the cache equals text on all three: 64 = 64, 43 ≈ 42, 69 = 69.
- **Zeroed = none (18 vs 19, 0 / 1 discordant) on a QK-norm model**, as the zero-fill account predicts. It is also
  equal on Mistral, so in delegation the small zeroed region weakens this as a test. Cite it as consistent, not as
  confirmation.

**Does not show:** why the `[stdout]` continuation breaks Qwen3 specifically, beyond the observed fence loop.

---

## R-028 R1: the context splice closes Mistral's delegation gap too (43 vs text 42)

**Run:** cell `deleg2_x4_mistral_hotpot` (queue step 49, 7 Dec 21:53–22:35, 42.1 min), `LAKV_wt\paper2-fanin`,
Mistral-7B-v0.3, n = 100, both arms 100/100. Paired against R-027 (same qids). Exact McNemar; 5,000 paired bootstrap
resamples, seed 0.

| Arm | Accuracy | vs real (answer only, 34.0) | vs real@text (42.0) |
|---|---|---|---|
| real_prefix (whole sub-agent cache) | **43.0** | +9.0 [+3, +15], 10 / 1, p = 0.012 | +1.0 [−7, +9], 8 / 7, p = 1.0 |
| real_bare@text | 42.0 | +8.0 [−1, +17], 14 / 6, p = 0.12 | 0.0 [−7, +7], 6 / 6, p = 1.0 |

**Interpretation:** the same as Qwen (R-026). Sending the context makes the cache equal to text, and dropping the
`[stdout]` label changes nothing. The value-error account now holds on 2 models. Same caveat: `real_prefix` also sends the
gold passages.

**Integrity:** row counts checked; raw generations not yet read.

---

## R-027 X4b: Mistral delegation v2 replicates the Qwen pattern (cache used, below text, not significantly)

**Run:** cell `deleg2_mistral_hotpot` (queue 2 step 48, 7 Dec 18:59–21:52, 173.5 min), `LAKV_wt\paper2-fanin`,
Mistral-7B-v0.3, n = 100, all 5 arms 100/100 rows. Summary:
`python scripts\check_deleg2.py --cell deleg2_mistral_hotpot --results_root results\matrix --log_root logs\run_condition --model_dir "Mistral-7B-Instruct-v0.3*"`;
wrong/zeroed pairs computed from the `correct` fields (exact McNemar, 5,000 paired bootstrap resamples, seed 0).

| Arm | Accuracy | Turn limit | No llm_query |
|---|---|---|---|
| real (cache, answer only) | 34.0 | 12 | 10 |
| real@text | 42.0 | 17 | 10 |
| none | 17.0 | 29 | 10 |
| wrong | 14.1 (99 scored) | 10 | 10 |
| zeroed | 20.0 | 14 | 10 |

- real vs none: +17.0 [+6, +28], 25 / 8, p = 0.0046.
- real vs wrong: +20.2 [+11, +30], 25 / 5, p = 0.0003.
- real vs zeroed: +14.0 [+4, +25], 23 / 9, p = 0.020.
- real vs real@text: −8.0 [−17, +1], 7 / 15, p = 0.13 (Qwen: −17, p significant).
- zeroed vs none: +3.0 [−2, +8], p = 0.45. wrong vs none: −3.0, p = 0.58.

**Interpretation:** the root uses the relayed answer cache (beats none, wrong and zeroed), and the answer-only splice
trails text by 8 points on Mistral, the same direction as Qwen's 17 but not significant at n = 100. Zeroed ≈ none here:
in delegation only the short answer region is replaced, so there is little zero mass to damp attention with.

**Integrity:** row counts and the turn-limit / no-llm_query counts checked; raw generations **not yet read** (the
matrix rows carry no text; read the run logs before citing).

**Does not show:** whether the context splice closes the Mistral gap (R1, `deleg2_x4_mistral_hotpot`, running since
21:53).

---

## R-026 X4 (pre-registered): delegation's loss is a value error; splicing the sub-agent's context closes the whole 17-point gap

**Run:** cell `deleg2_x4_qwen25_hotpot` (queue 2 step 47, finished 7 Dec 18:59, 10.5 min), `LAKV_wt\paper2-fanin`,
Qwen2.5, n = 100. Paired against `deleg2_qwen25_hotpot` (R-020). Summary:
`python scripts\check_deleg2.py --results_root results\matrix --log_root logs\run_condition --also_cells deleg2_x4_qwen25_hotpot`.
That script's log matching was fixed the same day: it now uses `_b1` after the stem plus a model folder, so `cache_real`
no longer also matches `cache_real_prefix` or the Mistral logs.

| Arm | Accuracy | vs real (cache, answer only, 47.0) | vs real@text (64.0) |
|---|---|---|---|
| **real_prefix** (sub-agent's whole cache: prompt, gold passages, answer) | **64.0** | +17.0 [+8, +26], 20 / 3, p = 0.0005 | 0.0 [−8, +8], 8 / 8, p = 1.0 |
| **real_bare@text** (answer as bare tokens + turn marker, no `[stdout]`) | 61.0 | +14.0 [+5, +23], 19 / 5, p = 0.0066 | −3.0 [−10, +4], 5 / 8, p = 0.58 |

**Pre-registered verdict (R-022): both predictions confirmed.**
- `real_prefix` ≥ text − 5 and ≥ real + 8: it is 64.0, equal to text and +17 over real.
- `real_bare@text` is within 5 points of `real@text`: −3, not significant. The `[stdout]` label is not the cause.

**Integrity:**
- The sub-agent's first output is identical to the cache-real arm on 100/100 questions.
- real_prefix: 2 empty answers, 2 turn-limit hits; answers are short (median 11 characters).
- The questions it fixes are the earlier misreads: qid 0 "no" → "yes", qid 9 "no" → "yes", qid 12 "1993" → "1999",
  qid 11 "David Leslie Johnson" → "David Weissman", qid 10 "KU斗歌" → "Kansas Song".

**Interpretation:**
- The answer-only splice fails because its keys and values were computed against context the root does not have (a value
  error).
- Restoring that context in the cache gives the root the same accuracy as text. Removing the text label costs nothing
  significant, so framing is not the issue.

**Caveat (must be in the paper):**
- `real_prefix` also hands the root the gold passages, inside the cache. It fixes the value error by sending more
  content, not for free.
- The honest design rule: send a span with its context, or send it as text. For short answers text is cheaper (the
  sub-agent's answer is about 20 tokens; its context is about 1,000).

**Does not show:** other models (Mistral delegation, X4b, is running), or which part of the context matters (the passages
vs the sub-agent's prompt).

---

## R-025 X3 (pre-registered): fan-in loss is relative recency between the children, not distance to the aggregator; shared-start alignment loses 8 points to shared-end

**Run:** cell `p2_fanin_x3_qwen25_n300` (queue 2 step 45, 7 Dec, finished before 18:49) and
`scripts/fanin_attention.py` (step 46, n = 50), `LAKV_wt\paper2-fanin`, Qwen2.5, n = 300. Paired against
`p2_fanin_merge_qwen25_n300` (R-016). The merge arms replay the same children (exact), so only positions differ.

| Arm | Accuracy | vs right_aligned (48.7) | Child-0-only (n = 92) | Child-1-only (n = 75) | Both (55) |
|---|---|---|---|---|---|
| real (concat) | 35.3 | | 10.9 | 50.7 | 76.4 |
| right_aligned (shared end) | 48.7 | | 55.4 | 49.3 | 74.5 |
| text | 48.7 | | 55.4 | 50.7 | 80.0 |
| **left_aligned** (shared start, Parallel-Synthesis geometry) | **40.7** | −8.0 [−11.7, −4.3], 5 / 29, p = 4e-5 | 44.6 | 37.3 | 67.3 |
| right_gap500 (both ends 500 positions back) | 47.7 | −1.0 [−3.7, +1.3], p = 0.61 | 53.3 | 46.7 | 76.4 |
| right_gap1000 (both ends 1,000 back) | 49.3 | +0.7 [−2.3, +3.7], p = 0.83 | 57.6 | 46.7 | 76.4 |

- right_gap1000 vs concat: +14.0 [+9, +19], 54 / 12, p = 1.7e-7.
- left_aligned vs text: −8.0, p = 0.0012.

**Pre-registered verdict (R-022): both predictions refuted, and the alternative is supported.**
- Predicted left ≈ right within 3: refuted (−8).
- Predicted gap1000 < right_aligned, spread over both children: refuted (+0.7, ns; both child groups unchanged).
- The pre-registered alternative, "competition only: the nearer block wins and absolute distance does not matter",
  predicted both gap arms ≈ right_aligned. That is what happened.

**Why shared-start loses: the length gap between the children.**
- Under left alignment the shorter child ends |L1 − L0| positions before the other: mean 204, median 145, max 2,472, over
  child caches of about 990 tokens.
- Split by that gap into terciles:

  | Length gap (tokens) | left_aligned | right_aligned |
  |---|---|---|
  | 2–91 | 55.0 | 56.0 |
  | 91–223 | 36.0 | 43.0 |
  | 227–2,472 | 31.0 | 47.0 |

- With aligned ends (right, gap500, gap1000) nothing is lost, even 1,000 positions away from the aggregator.
- Refusals: left 17, right 9.

**Attention probe (n = 50, mean over layers and heads at the aggregator's last prompt token):**

| Merge | Mass on child 0 | Mass on child 1 |
|---|---|---|
| concat | 0.223 | 0.314 |
| right_aligned | 0.287 | 0.284 |
| right_gap500 | 0.272 | 0.270 |
| right_gap1000 | 0.262 | 0.263 |
| left_aligned | 0.276 | 0.279 |
| block_bias +2 | 0.509 | 0.128 |

- Concat skews attention toward the later block, and aligned ends equalise it.
- Caveat: left_aligned's *mean* mass is balanced even though accuracy drops. The mean over all heads does not capture the
  length-gap effect; the accuracy split by gap does. Do not use the probe to explain left_aligned.

**Interpretation:**
- The aggregator under-reads whichever child's block ends *earlier relative to the other*: relative recency between
  sources, not absolute distance to the query. That is an allocation effect.
- Aligning the ends fixes it with no training.
- Aligning the starts, as Parallel-Synthesis does before its learned mapper, leaves a loss proportional to the length gap.
  That is a candidate explanation of why shared-start alignment alone is insufficient there; their setting differs, so
  frame it as a hypothesis.

**Does not show:** more than two children, other models (Qwen3-8B fan-in is queued, step 58), or the head-level mechanism
of relative recency.

---

## R-024 X2 (pre-registered): the fixed QK-norm thresholds failed on 2 of 8 models, but QK-norm separates the two groups perfectly and the logit-based prediction holds on all 15 models

**Run:** queue 2 steps 21–44 (7 Dec 2026, 15:18–16:47), all OK. 8 models never measured before, each run intact with
`--logits` and zeroed, n = 20, then deleted from the HF cache (101 GB downloaded in total; 46.9 GB free afterwards).
**Analysis:** `scripts/analyze_zero_capture.py`, written to `results/attention_mass/zero_capture_analysis.json`.

| Model (new = pre-registered) | QK-norm | Intact | Zeroed | Zeroed ÷ intact | Heads where zeros win | Predicted (intact logits) | Layer-0 max \|pred − meas\| | Pre-registered side? |
|---|---|---|---|---|---|---|---|---|
| Phi-4-mini (new) | no | 0.065 | 0.671 | 10.29x | 77% | 0.682 | 5.5e-4 | yes (> 1.5) |
| Granite-3.3-8B (new) | no | 0.114 | 0.642 | 5.65x | 76% | 0.722 | 3.2e-4 | yes |
| SmolLM3-3B (new) | no | 0.149 | 0.658 | 4.41x | 77% | 0.672 | 2.4e-4 | yes |
| **Falcon3-7B (new)** | no | 0.175 | 0.251 | **1.43x** | 23% | 0.297 | 5.4e-4 | **no** (needed > 1.5) |
| **OLMoE-1B-7B (new)** | yes | 0.153 | 0.203 | **1.33x** | 11% | 0.202 | 5.3e-4 | **no** (needed < 1.0) |
| OLMo-2-1B (new) | yes | 0.189 | 0.150 | 0.79x | 7% | 0.149 | 5.1e-4 | yes |
| Apertus-8B (new) | yes | 0.121 | 0.011 | 0.09x | 0% | 0.010 | 6.5e-4 | yes |
| EXAONE-4.0-1.2B (new) | yes | 0.242 | 0.013 | 0.05x | 0% | 0.012 | 9.8e-5 | yes |

The earlier 7 models are in R-023.

**Pre-registered verdict (R-022): REFUTED as stated.**
- 6 of 8 landed on the predicted side. The rule said 2 or more misses means refuted.
- Falcon3-7B (no QK-norm) gave zero slots 1.43x their intact attention, under the 1.5x threshold.
- OLMoE-1B-7B (QK-norm) gave 1.33x, above the 1.0x threshold.
- Report this as is. Do not re-draw the thresholds and call it a pass.

**What did hold, all on 15 models (the 7 from R-023 plus these 8):**
- **The layer-0 identity is exact on every model** (≤ 6.5e-4). The mechanism, Eq. damping, is confirmed on 15/15,
  including 8 architectures never seen before (Phi3, Granite, SmolLM3, Llama/Falcon, OLMoE, OLMo-2, Apertus, EXAONE-4).
- **The logit-based prediction from the intact run tracks the measured zero attention across models.**
  - Spearman 0.989 over 15 models; 0.929 over the 8 new ones alone. Largest absolute gap 0.081 (Granite).
  - The share of heads where zeros win correlates 0.993 (Spearman) with the measured ratio.
- **QK-norm separates the two groups perfectly, but the boundary sits at about 1.4x, not at the pre-registered 1.0 / 1.5.**
  - Every model without QK-norm: 1.43–10.3x. Every model with QK-norm: 0.05–1.33x.
  - Exact Mann–Whitney U = 56/56, two-sided p = 0.0003. This test is **post hoc**; say so.

**Interpretation:**
- **The binary claim "QK-norm models ignore zeros" is too strong.** OLMoE (QK-norm) gives zeros somewhat more attention
  than real content (1.33x), and Falcon3 (no QK-norm) only 1.43x.
- **What is general:** zero-fill acts through Eq. damping on every model tested, and how much attention zeros will take
  is predictable from the intact model's own logits before anything is zeroed.
- **What is a tendency:** QK-norm is strongly associated with low zero capture.
- **Paper wording:**
  - "predictable from the intact model's logits (15/15)";
  - "QK-norm models capture less, with no overlap between the groups";
  - "our pre-registered fixed thresholds failed on 2 of 8".
  - Not: "QK-norm models ignore zeros".

**Does not show:**
- Accuracy for the 8 new models. Whether 1.3–1.4x attention on zeros measurably hurts answers is untested.
- n = 20 questions per model; one damage level (20%).

---

## R-023 X1: the zero-capture formula predicts the zeroed run from the intact run's logits (exact at layer 0, 7/7 models); the share of heads where zeros win ranks the models

**Run:** queue 2 steps 14–20 (7 Dec 2026, 15:06–15:20), `scripts/attention_mass.py --condition intact --logits`, n = 20
HotpotQA questions, last 20% of the sender cache, `LAKV_wt\matrix-runner` (uncommitted).
**Analysis:** `scripts/analyze_zero_capture.py`, written to `results/attention_mass/zero_capture_analysis.json`. It pairs
each model's intact-logit run with its earlier zeroed run (R-017, M2).

| Model | QK-norm | Layer-0 max \|pred − meas\| | Predicted (all layers) | Measured zeroed | Intact | Zeroed ÷ intact | Mean log Z_kept − log m | Heads where zeros win | ρ over layers |
|---|---|---|---|---|---|---|---|---|---|
| Mistral-7B-v0.3 | no | 1.4e-4 | 0.647 | 0.587 | 0.135 | 4.35x | −0.77 | 73% | 0.50 |
| Qwen2.5-7B | no | 2.0e-4 | 0.501 | 0.479 | 0.132 | 3.63x | −2.07 | 53% | 0.99 |
| Qwen2.5-3B | no | 4.6e-5 | 0.332 | 0.332 | 0.146 | 2.27x | **+7.32** | 34% | 0.99 |
| OLMo-2-7B | yes | 5.8e-4 | 0.149 | 0.153 | 0.182 | 0.84x | +2.18 | 6% | 0.98 |
| Qwen3-1.7B | yes | 6.7e-5 | 0.032 | 0.035 | 0.140 | 0.25x | +7.63 | 1% | 0.99 |
| Qwen3-4B | yes | 3.6e-4 | 0.021 | 0.022 | 0.140 | 0.16x | +7.73 | 1% | 0.99 |
| Qwen3-8B | yes | 7.7e-5 | 0.014 | 0.016 | 0.141 | 0.11x | +7.92 | 0% | 0.99 |

**Pre-registered checks (R-022, X1):**
- **Layer-0 identity: passed.** The largest gap over all heads is ≤ 5.8e-4 on all 7 models. That is bf16 rounding; the
  rule said a gap above 0.01 would mean a bug.
- **Class at all layers: passed.** The predicted mean sits on the same side of the intact share as the measured one on
  all 7 models.

**Other findings:**
- **The predicted capture, or the share of heads where zeros win, ranks the 7 models exactly in the order of their
  measured ratios.**
  - Shares: Mistral 73%, Qwen2.5-7B 53%, Qwen2.5-3B 34%, OLMo-2 6%, Qwen3 1/1/0%.
  - Predicted means: 0.647, 0.501, 0.332, 0.149, 0.032, 0.021, 0.014.
  - So what zeroing will do is predictable from the intact run alone.
- **Correction, made the same afternoon:** an earlier version of this entry said the *mean* margin log Z_kept − log m
  ranks the models. Qwen2.5-3B breaks that: mean margin +7.32 (as high as Qwen3) but ratio 2.27x, with 34% of heads lost
  to zeros. The mean is dominated by a minority of heads with very large margins. Use the share of heads, or the
  predicted capture; report the mean margin only as a descriptive column.
- **The prediction is close at every layer but slightly high on the most-damaged models** (Mistral 0.647 vs 0.587;
  Qwen2.5 0.501 vs 0.479). Damping in early layers changes later queries and partly offsets the damage. On Mistral the
  layer-wise correlation drops to 0.50.
- **Not supported: zero slots acting as replacement attention sinks per head.** Spearman correlation over heads between
  intact slot-0 (sink) mass and zero capture is −0.13 to 0.42, with no consistent sign. Do not claim it.

**Does not show:**
- Accuracy. This is attention at the receiver's last prompt token, n = 20.
- Anything about unseen models (X2, running next).

**Paper status:** §5's "the prediction holds exactly where it should" and the margin column of Table `tab:zero`
(`docs/latex/v2/sections/05_zero_fill.tex`).

---

## R-022 PRE-REGISTRATION (written 7 Dec 2026, 14:40, before any of these runs): X1–X4 predictions

Design: `docs/plans/THESIS_DECISION_DEC7.md` §6. The queue steps were added to `run_queue2.ps1` on 7 Dec. No result of
X1–X4 existed when this entry was written. Do not edit this entry after results arrive; report against it.

**X1 (logit probe, 7 models already measured, n = 20, intact run with `--logits`):**
- At layer 0, the attention on zeroed slots predicted from the intact run's logits, m / (m + Z_kept), equals the
  measured zeroed-run value. Exact up to float error (the CPU test checks the identity). A mismatch above 0.01 means a
  bug, not a finding.
- Averaged over all layers, the predicted value is in the same class as the measured one: above the intact share on
  Qwen2.5-7B, Qwen2.5-3B and Mistral; below it on Qwen3-8B/4B/1.7B and OLMo-2-7B.

**X2 (prospective architecture test).** For each new model: zeroed and intact runs, n = 20, 20% of the sender cache.
QK-norm status was read from the installed transformers source (`self.q_norm`/`k_norm` defined).

| Model | QK-norm | Prediction: zeroed ÷ intact mass on the damaged slots |
|---|---|---|
| microsoft/Phi-4-mini-instruct (Phi3) | no | > 1.5 |
| HuggingFaceTB/SmolLM3-3B | no | > 1.5 |
| tiiuae/Falcon3-7B-Instruct (Llama arch) | no | > 1.5 |
| ibm-granite/granite-3.3-8b-instruct | no | > 1.5 |
| LGAI-EXAONE/EXAONE-4.0-1.2B | yes | < 1.0 |
| allenai/OLMo-2-0425-1B-Instruct | yes | < 1.0 |
| allenai/OLMoE-1B-7B-0125-Instruct | yes | < 1.0 |
| swiss-ai/Apertus-8B-Instruct-2509 | yes | < 1.0 |

- **Supported** if at least 7 of the 8 models land on the predicted side.
- **Refuted** if 2 or more land on the wrong side.
- A model whose run fails (download, template, attention implementation) is reported as not run, not as a miss.

**X3 (fan-in, Qwen2.5, n = 300, paired against `p2_fanin_merge_qwen25_n300`).**
- The allocation-by-distance account predicts:
  - `merge_left_aligned` ≈ `merge_right_aligned` (the children are close in length, so their geometry is similar):
    within 3 points.
  - `merge_right_gap1000` < `merge_right_aligned`, with the loss spread over **both** children's gold groups, not
    concentrated on one.
  - `merge_right_gap500` lies between the two.
- The alternative, "competition only" (the nearer block wins; absolute distance does not matter), predicts both gap
  arms ≈ right_aligned.
- Attention probe (n = 50): under concat, the far block (child 0) gets less mass than child 1, and right_aligned
  equalises them.

**X4 (delegation, Qwen2.5, n = 100, paired against `deleg2_qwen25_hotpot`).**
- The value-error account predicts:
  - `real_prefix` closes most of the cache-text gap: at least text − 5 and above `real` by 8 or more points.
  - `real_bare@text` is within 5 points of `real@text`: the label is not the cause.
- If `real_bare@text` falls to about `real`, framing is the cause and the value-error account is wrong for delegation.

---

## R-021 Thinking mode (Qwen3-8B, n=100): the relay effect is the same with thinking on as off

**Run:** `scripts/run_matrix.py --cell think_lite_qwen3_8b_hotpot` (queue 1 step 15, 7 Dec 2026 08:25-12:28, 244 min),
`LAKV_wt\matrix-runner`, code `73ccb16`. Qwen3-8B, chain, HotpotQA qids 0-99, template v2_neutral_b, `thinking: true`,
`max_new_tokens: 2048`. Arms real and none. Rows: `results/matrix/think_lite_qwen3_8b_hotpot/`. Logs:
`logs/run_condition/Qwen3-8B_a82fd5/hotpotqa_A_nopass[_audit_dropped]_b1_tok2048_think_seed0.jsonl`.

| Arm | EM | F1 | Limit hits (agent 0/1/2) | Non-thinking cell, same 100 qids (EM) |
|---|---|---|---|---|
| real | 67.0 | 80.8 | 1 / 0 / 0 | 67.0 |
| none | 28.0 | 35.3 | 1 / 3 / 0 | 23.0 |

**Paired statistics (exact McNemar, paired bootstrap 95% CI):**
- real vs none, thinking: +39.0 [+29, +49], 40 / 1 discordant, p < 1e-10.
- real vs none, non-thinking (`chain_qwen3_8b_hotpot`, same qids): +44.0 [+34, +55].
- Thinking minus non-thinking, real arm: 0.0 [-7, +7], 7 / 7, p = 1.0.
- Thinking minus non-thinking, none arm: +5.0 [-1, +12], 8 / 3, p = 0.23.
- Difference of the two relay gaps (thinking minus non-thinking): -5.0 [-14, +4].

**Integrity checks:**
- Every agent output has a closed `</think>` block. No predicted answer contains a think tag. No empty answers.
- Answers are short (median 12 characters, max 67).
- Limit hits are rare at 2048 tokens (1 and 4 rows). With hits counted wrong, real drops from 67 to 66 and none from 28 to 27.

**Interpretation:**
- Thinking mode does not change the main result. The real cache adds 39 points over no cache with thinking on and 44 with
  thinking off; the gaps are not distinguishable.
- Real-arm accuracy is identical with and without thinking (67 vs 67), even though thinking used a 16x larger token budget.

**Does not show:**
- Anything about wrong, zeroed or text arms under thinking (only real and none were run).
- The two cells differ in token budget (2048 vs 128) as well as thinking, so "thinking" and "budget" are confounded here.
- That the relayed cache's thinking tokens matter: whether the relay includes the `<think>` span was not isolated.

**Paper status:** answers the reviewer point "Qwen3 only in non-thinking mode". One sentence plus a footnote row in the
robustness table: "With thinking enabled (n=100), the relay gap is +39 points (vs +44 without thinking, same questions)."
Replaces the "non-thinking mode only" limitation in `acl_latex.tex`.

---

## R-020 Delegation v2 (Qwen2.5, n=100): the relayed answer is used (+26 over none), but the cache arm loses 17 points to text

**Run:** `scripts/run_matrix.py --cell deleg2_qwen25_hotpot` (queue 1 step 16, 7 Dec 2026 12:28-13:06, 38 min),
`LAKV_wt\paper2-fanin`, code `bce5ce3` (dirty). Qwen2.5-7B-Instruct, layout delegation_v2, template v2_neutral_c,
448 tokens, wording b1_explicit. The sub-agent reads the gold passages; the root sees only the question and must call
`llm_query`. Rows: `paper2-fanin/results/matrix/deleg2_qwen25_hotpot/`. Logs:
`paper2-fanin/logs/run_condition/Qwen2.5-7B-Instruct_0311af/hotpotqa_delegation_v2_*_b1_explicit_tok448_seed0.jsonl`.
Summary: `python scripts/check_deleg2.py --results_root results\matrix --log_root logs\run_condition` (paper2-fanin).

| Arm | Scored | EM | F1 | Turn-limit hits | Empty answers | Mean root turns |
|---|---|---|---|---|---|---|
| real (cache) | 100 | 47.0 | 59.2 | 1 | 1 | 2.6 |
| real@text | 100 | 64.0 | 73.8 | 5 | 5 | 3.4 |
| none | 100 | 21.0 | — | 0 | 0 | 2.3 |
| wrong | 90 | 15.6 | — | 0 | 10 | 2.4 |
| zeroed | 100 | 17.0 | — | 3 | 3 | 4.5 |

Wrong: 10 questions had no length-matched donor and are unscored. Every scored session called `llm_query` at least once;
none needed the nudge.

**Paired statistics (exact McNemar, paired bootstrap 95% CI, Holm over the six comparisons):**

| Comparison | n | b / c | Diff | 95% CI | p | Holm |
|---|---|---|---|---|---|---|
| real vs none | 100 | 31 / 5 | +26.0 | [+15, +37] | 1.3e-5 | 5e-5 |
| real vs real@text | 100 | 2 / 19 | -17.0 | [-25, -9] | 2.2e-4 | 6.6e-4 |
| real vs wrong | 90 | 31 / 2 | +32.2 | [+22, +43] | 1.3e-7 | < 1e-5 |
| real vs zeroed | 100 | 34 / 4 | +30.0 | [+20, +40] | 6.0e-7 | < 1e-5 |
| none vs wrong | 90 | 6 / 1 | +5.6 | [0, +11] | 0.125 | 0.25 |
| none vs zeroed | 100 | 9 / 5 | +4.0 | [-3, +11] | 0.42 | 0.42 |

**Integrity checks (raw logs read):**
- The child's output is identical in the cache and text arms on all 100 questions, and so is the root's first turn. The two
  arms differ only in how the child's answer reaches the root.
- The child's answer contains the gold answer on 79 / 100. On those 79 the root is right 47 times with the cache and
  63 times with text (none: 20). On the 21 where the child is wrong, every arm scores 0-1.
- So the 17-point gap is the root failing to read out an answer the child got right. Of the 19 cache-only errors:
  - **9 are shortened spans** of the child's answer ("Canberra" for "English Electric Canberra", "Greenwich Village" for
    "Greenwich Village, New York City"; qid 54 differs from gold only in a missing "and"). These are EM-format losses.
  - **8 contradict the child outright**: child "Yes, both … American" → root `final_answer("no")` (qids 0, 9); child "1999"
    → root "1993" (qid 12); child "1962" → root "1986" (qid 42); child "Letters to Cleo" → root "Screaming Trees" (qid 34).
  - **2 are other wrong answers** (qid 11 "David Leslie Johnson" for "David Weissman"; qid 69 "EFL Cup" for "Carabao Cup").
- F1 gap is 14.6 points (59.2 vs 73.8), so the gap is not only EM strictness.

**The two arms are not content-matched (important for the claim):**
- Cache arm: the child's **answer region only** is spliced (the child's prompt and gold passages are dropped), RoPE-shifted
  to start at the root's current length, followed by a bare turn marker (`<|im_end|>\n<|im_start|>assistant\n`). The
  answer's K/V were computed while attending to passages the root never sees.
- Text arm: the decoded answer is appended as `"[stdout]\n<answer>"`, inside the root's own context.
- So the arms differ in framing (a `[stdout]` label vs none) and in non-prefix reuse (answer K/V detached from its prefix),
  not only in "cache vs text". This is unlike the chain's B1 cells, where the receiver gets the sender's full cache and the
  text arm re-reads the same tokens (R-019 A2: equivalent within ±2).

**Interpretation:**
- **Decision rule (plan row 7):** keep delegation only if real clearly beats none. It does: +26 [+15, +37], and real also
  beats wrong and zeroed by 30-32 points. The causal-audit ladder holds on the third topology under protocol v2.
- **But the cache is clearly worse than text here.** The likely cause is the answer-only, non-prefix splice. The failures
  look like a reader that gets the gist but not the exact tokens (shortened spans, near-miss years, flipped yes/no). This
  matches the non-prefix-reuse literature (CacheBlend-style deviation; Peng et al. 2611.06397) and our fan-in finding (R-013,
  R-016: a block's position and context decide how well it is read).
- none ≈ wrong ≈ zeroed (15.6-21.0, no comparison significant). Unlike the chain on Qwen2.5, zeroed is not below none here.

**Does not show:**
- Whether the gap comes from the missing prefix, the missing `[stdout]` framing, or the turn marker. A content-matched text
  arm (root re-reads the child's answer tokens with the same framing as the splice), or a splice that keeps the child's
  prompt, would separate them. Not built.
- Anything beyond Qwen2.5, HotpotQA, n=100.

**Paper status:**
- Report delegation as a third topology where the relayed content is causally used (real vs none/wrong/zeroed).
- Report honestly that answer-only splicing loses 17 EM / 15 F1 points to text, and give the error breakdown. Do not
  claim cache ≥ text for delegation. It fits contribution 3: where the cache sits relative to its own context decides how
  well it is read.

---

## R-019 CPU analyses of every finished cell: equivalence holds on all 4 content-matched cells; the cache dominates message text on accuracy and cost; three new observations

**Run:** `scripts/paper_analyses.py --roots . ../paper2-fanin` (7 Dec 2026, `LAKV_wt\matrix-runner`, uncommitted). CPU only,
from saved rows. Every matrix row was joined to its per-question log row on (params, qid): 25,000 of 25,000 rows joined.
Full tables (A1 EM and F1 per arm with paired CIs, A4 limit hits, A6 answer format) are in
`results/analysis/paper_analyses.md` and `.json`.

**A2 Equivalence, cache vs content-matched text (TOST, margin ±5 points, 90% paired bootstrap CI):**

| Cell | EM diff, 90% CI | EM hits as wrong, 90% CI | F1 diff, 90% CI | Equivalent |
|---|---|---|---|---|
| b1_qwen25 | +0.3 [-0.7, +1.3] | +0.3 [-0.7, +1.3] | +0.7 [+0.1, +1.4] | yes |
| b1_qwen25_2wiki | -0.3 [-0.7, 0.0] | -0.3 [-0.7, 0.0] | -0.3 [-0.7, 0.0] | yes |
| b1_mistral | 0.0 [-0.7, +1.0] | -0.3 [-1.3, +0.7] | -0.3 [-0.7, +0.1] | yes |
| b1_qwen3_8b | +0.7 [0.0, +1.7] | +1.0 [+0.3, +1.7] | +0.4 [0.0, +0.8] | yes |

- Every CI is inside ±2 points, so the result would hold at a ±2 margin too.
- **Honest note:** the ±5 margin was set on 7 Dec, after these four cells' point estimates were known (R-011, R-015). It is
  pre-registered only for the cells still to run (D4: `b1_mistral_2wiki`, `b1_qwen3_8b_2wiki`). Say this in the paper.

**A3 Accuracy vs receiver prefill (chain, n=300):**

| Model / dataset | Cache EM / F1, prefill | Message text EM / F1, prefill | Content-matched text EM / F1, prefill |
|---|---|---|---|
| Qwen2.5 / HotpotQA | 56.7 / 70.3, 228 | 52.7 / 65.6, 461 | 56.3 / 69.6, 3,827 |
| Qwen2.5 / 2Wiki | 45.0 / 52.7, 218 | 42.7 / 49.1, 482 | 45.3 / 53.1, 3,043 |
| Mistral / HotpotQA | 49.3 / 62.4, 177 | 41.7 / 54.9, 376 | 49.3 / 62.7, 3,963 |
| Qwen3-8B / HotpotQA | 60.7 / 76.1, 199 | 54.0 / 68.2, 411 | 60.0 / 75.7, 3,695 |

- The cache matches content-matched text in accuracy with 13-22x less receiver prefill.
- It beats message text by 2.3-7.6 EM points with about half its receiver prefill.
- No text arm is both as accurate and as cheap, so the cache is on the Pareto front in every setting.
- This answers "message text is the realistic baseline" (R-018: message text is about 0.7 s faster in wall time, because
  decode dominates).

**New observation 1 – on Qwen3-8B a zeroed cache behaves like no cache:**
- In `chain_qwen3_8b_hotpot`, zeroed and none have the same EM (20.3 vs 20.3, 4 / 4 discordant, p=1.0).
- They give the identical predicted answer on 200 of 300 questions.
- On Qwen2.5 and Mistral, zeroed and none never give the same answer (0 / 300). Zeroed scores 0.0 there, with long garbage
  answers (mean 57-610 characters vs 11-19).
- This matches R-017 (Qwen3 puts 1.6% of attention on zero keys): Qwen3 ignores zero keys, so a zeroed cache is in effect an
  absent cache.
- This is behavioural evidence for the mechanism on the full n=300 cells, independent of the attention probe.

**New observation 2 – the fan-in loss shows up as abstention:**
- Answers like "Not provided in the given passages" or "Unknown" make up:

  | Model | Concat (real) | Right-aligned | Text |
  |---|---|---|---|
  | Qwen2.5 | 47 / 300 | 15 / 300 | 19 / 300 |
  | Mistral | 78 / 300 | 48 / 300 | 68 / 300 |

- On Qwen2.5, 17 of the 51 questions the fix recovers were abstentions under concat. On Mistral it is 19 of 32.
- So the concat aggregator often reports that the information is missing when it is in the far child's block. This supports
  "the far child is under-read" over "the aggregator reads it and gets confused". It is not yet a measurement of attention
  (F1 in the experiment list).

**New observation 3 – correction: the wrong arm's missing donors are enriched for long caches, not all long:**
- On Qwen2.5 HotpotQA, 7 of the 16 no-donor questions are among the 16 longest relayed caches (about 0.9 expected by
  chance).
- Their mean length is only slightly above the rest (1,989 vs 1,899 tokens).
- On Mistral it is 5 of 13 and on Qwen3-8B 5 of 13.
- Real EM on these questions is a little higher than on the rest (53-67 vs 49-60 on HotpotQA).
- The earlier statement "always the longest questions" (RESEARCH_LOG, 7 Dec late morning) was too strong. The sender
  prompts of these questions are not longer (1,458-1,688 vs 1,536-1,710 tokens).

**Other numbers worth keeping:**
- **Truncation (A4):** Mistral and Qwen3-8B hit the 128-token limit on 122 and 139 of 300 real-arm questions. With hits
  counted wrong, real drops to 29.3 / 33.7, but real and text drop together (content-matched: 29.3 vs 29.7; 33.7 vs 32.7).
  Qwen2.5 at 448 tokens has 0 hits.
- **2Wiki (A6):** the real arm abstains on 23% of Qwen2.5 2Wiki questions (HotpotQA 3%), the same in text (24%). This is a
  dataset property, not a relay effect, but it caps 2Wiki accuracy.
- **Delegation (A6):** 26% of real-arm answers are empty (none 17%, zeroed 42%). This explains part of the low power and
  must be looked at before deleg2 is read.

**Does not show:** anything about the cells not yet run. F1 is from the log rows' `f1` field (SQuAD-style, no aliases on
HotpotQA and 2Wiki).

**Paper status:**
- A2 and A3 replace the efficiency paragraph: "on the accuracy-cost front in every setting".
- Observation 1 goes with R-017 in contribution 2. Observation 2 goes with R-016 in contribution 3.

---

## R-018 Controlled timing: the cache is about 1 s faster than re-reading the same content as text, and about 0.7-1 s slower than message-style text (Qwen2.5, Mistral, n=50)

**Run:** `scripts/timing_control.py` (queue steps 13-14, 7 Dec 2026 07:16-08:25), `LAKV_wt\matrix-runner`, code `73ccb16`
(dirty), RTX 4090, deterministic mode on, as in the matrix. Arms run one question at a time, interleaved, order rotated each
question, CUDA-synchronised, 2 warm-up questions. HotpotQA test 0-49.
```
python scripts\timing_control.py --model Qwen/Qwen2.5-7B-Instruct --n 50
python scripts\timing_control.py --model mistralai/Mistral-7B-Instruct-v0.3 --n 50
```
Arms: `real` (cache relay, cache settings), `b1_text` (the same token stream re-read as text, cache settings),
`message_text` (sender's reasoning only, text settings).

| Model | Arm | Acc | Wall median (s) | Wall mean (s) | Receiver prefill tokens (mean) | Peak mem (MB) |
|---|---|---|---|---|---|---|
| Qwen2.5 | real | 54 | 8.54 | 9.46 | 225 | 15,807 |
| Qwen2.5 | b1_text | 54 | 9.12 | 15.70 | 4,037 | 16,242 |
| Qwen2.5 | message_text | 54 | 7.39 | 8.49 | 460 | 15,512 |
| Mistral | real | 54 | 8.21 | 10.96 | 174 | 15,694 |
| Mistral | b1_text | 54 | 9.19 | 23.85 | 4,178 | 16,224 |
| Mistral | message_text | 46 | 6.96 | 10.35 | 375 | 15,267 |

| Pair (first minus second) | Model | Mean diff, 95% CI (s) | Median diff (s) | First faster | Same answer |
|---|---|---|---|---|---|
| real - b1_text | Qwen2.5 | -6.24 [-11.70, -1.85] | -0.87 | 43/50 | 48/50 |
| real - b1_text | Mistral | -12.89 [-20.99, -6.17] | -0.97 | 44/50 | 50/50 |
| real - message_text | Qwen2.5 | +0.98 [+0.51, +1.43] | +0.73 | 12/50 | 32/50 |
| real - message_text | Mistral | +0.61 [+0.10, +1.11] | +0.66 | 15/50 | 33/50 |

**Integrity:**
- The timed `real` arm gives the matrix's own answers (as tested in `c5e2c08`).
- No order effect: per-arm median wall time by position in the rotation differs by under 1 s and is not monotone.
- `summary.json` has a bug: `summary.update(arms=...)` overwrites the per-arm block with the arm list. The per-arm numbers
  above were recomputed from the `.jsonl`. Fix the script before reusing it.

**The mean is driven by a slow path in `b1_text` on long inputs (unexplained):**
- On Qwen2.5, the b1 final hop takes 0.3-0.8 s for every question up to a verifier cache of about 2,300 tokens.
- On the two longest questions (caches 3,397 and 3,521) it takes 44 s and 43 s.
- On Mistral it jumps at 2,448 (13 s) and reaches 49-60 s at 3,300-3,600.
- Prefilling about 3,600 tokens on a 4090 should take well under a second, so this is not ordinary prefill cost.
- Four to six such questions make up most of the mean gap. The trimmed mean (5 dropped from each end) is -1.1 s (Qwen2.5)
  and -5.6 s (Mistral).
- **Until this is diagnosed, the mean gaps are not citable;** the medians are.

**Interpretation:**
1. Against the content-matched text arm (same answers on 48-50 of 50 questions), the cache saves about 1 s per question
   (median) and about 18-24x receiver prefill.
2. **Against message-style text the cache is slower**, by 0.7 s (median) on both models. Message-style text prefills about
   2x more tokens than the cache, not 20x, and its generation settings differ (text vs cache frozen settings, so the
   number of generated tokens differs). Accuracy: equal on Qwen2.5 (54 vs 54); on Mistral, cache 54 vs message 46 at n=50
   (not tested; the n=300 cells are the reference).
3. Decode dominates wall time (Reasoner hop 4-50 s). Prefill savings show up only where the re-read context is long.

**Does not show:**
- Why `b1_text` slows down on long inputs (kernel fallback, deterministic mode, or a code path that re-runs the prompt). It
  must be profiled on one long question (Qwen2.5 qid 13) before any latency claim uses b1 means.
- Generated-token counts per hop. They are not logged, so the real-vs-message gap cannot be split into prefill and decode.
- Qwen3-8B, other datasets, batch serving, or non-deterministic mode.

**Paper status:** write contribution 1 as a token result plus a median latency result against content-matched text
("same answers, about 20x less receiver prefill, about 1 s faster per question"). Do not claim the cache is faster than
message-style text: it is not.

---

## R-017 Zero-key attention mass: the receiver puts 48-59% of its attention on zeroed slots on Qwen2.5 and Mistral, and 1.6% on Qwen3-8B; masking makes it 0 (n=20)

**Run:** `scripts/attention_mass.py` (queue steps 7-12, 7 Dec 2026 07:05-07:16), `LAKV_wt\matrix-runner`, code `73ccb16`
(dirty), eager attention. HotpotQA, n=20, damage = last 20% of the sender cache, template `v2_neutral_b`, sender 64 tokens.
Reads the attention of the receiver's (Verifier's) last prompt token, all layers and heads.
```
python scripts\attention_mass.py --model <model> --dataset hotpotqa --condition zeroed|masked --pct 20 --n 20
```

| Model | Damaged share of keys | Mass on zeroed slots (zeroed) | Mass on damaged slots (masked) | Heads with mass > 0.5 (zeroed) | Zero-fill accuracy cost (R-007, C) |
|---|---|---|---|---|---|
| Mistral-7B-v0.3 | 0.191 | **0.587** | 0.000 | 694 / 1,024 | **+27** |
| Qwen2.5-7B | 0.190 | **0.479** | 0.000 | 394 / 784 | **+19** |
| Qwen3-8B | 0.189 | **0.016** | 0.000 | 5 / 1,152 | **-2** (n.s.) |

**Integrity:**
- Attention rows sum to 1 within 0.0035 (`max_total_mass_error`).
- Masked mass is exactly 0 on all three models, as designed.
- Damaged key share is the same across models (0.19), so the mass differences are not a geometry difference.

**Per layer:**
- **Qwen2.5:** layers 0-3 are near 0 (0.00-0.05). Layers 4-5 are at 0.99, and most of layers 6-11 and 21-27 are at
  0.6-0.9. In layers 4 and 5 the receiver's own prompt gets 0.00-0.01, so a zero key takes all the attention there.
- **Mistral:** at least 0.22 in every layer. It is 0.5-0.9 in most layers, and 0.90 in layer 1.
- **Qwen3-8B:** at most 0.13 in any layer, and 0.00 from layer 22 up. The receiver's own-prompt mass is nearly the same in
  the zeroed and masked runs (layer 0: 0.68 vs 0.72), so zero keys barely change where Qwen3 attends.

**Interpretation:**
1. The model order of attention captured by zero keys (Mistral > Qwen2.5 >> Qwen3) is the same as the order of the
   accuracy cost of zero-filling (+27 > +19 > -2, R-007).
2. This gives "mask, don't zero" a mechanism. A zero key has logit 0, and on Qwen2.5 and Mistral a logit of 0 is above
   most real logits, so the zeros take attention away from the content. On Qwen3 the real logits stay above 0. This is
   consistent with QK-norm, but QK-norm is not tested here.
3. It also explains the architecture split in Cheng et al.'s zero arm (Nemo and phi-4 at 0/500, Qwen3 not), which they
   leave unexplained.

**Update 7 Dec 13:12 – intact baseline, all three models (queue 2 steps 1-3, `--condition intact`, same 20 questions and
slots; `results/attention_mass/<model>_hotpotqa_intact20.summary.json`):**

| Model | Intact (real content) | Zeroed | Zeroed / intact |
|---|---|---|---|
| Mistral-7B-v0.3 | 0.135 | 0.587 | **4.4x** |
| Qwen2.5-7B | 0.132 | 0.479 | **3.6x** |
| Qwen3-8B | 0.141 | 0.016 | **0.11x** |

- With their real content, these slots get 0.13-0.14 of the attention on every model, slightly below their 19% share of keys.
- Zeroing them takes 3.6-4.4x their normal attention on Qwen2.5 and Mistral. On Qwen3-8B it cuts their attention to a
  ninth, so Qwen3 effectively ignores zero keys. That fits R-019 observation 1: on Qwen3, zeroed behaves like none.
- **QK-norm test (M2, queue 2 steps 4-11, 7 Dec 13:12-13:50; Llama-3.1-8B steps 12-13 pending):** zeroed / intact =
  Qwen3-4B 0.022 / 0.140 (0.16x), Qwen3-1.7B 0.035 / 0.140 (0.25x), OLMo-2-7B 0.153 / 0.183 (0.84x), all with QK-norm;
  Qwen2.5-3B 0.332 / 0.146 (2.27x), no QK-norm. So far every QK-norm model is below 1x and every non-QK-norm model is above
  2x. OLMo-2 is the weakest case: it does not over-attend to zeros, but it doesn't suppress them like Qwen3 either.
  Interim; do not quote as final until Llama lands. Used on the poster (`docs/poster/`).
- **This closes the "no baseline" gap below.** "Zero keys capture attention" can now be quoted for Qwen2.5 and Mistral
  with the baseline next to it.

**Does not show:**
- **No baseline:** the mass these same slots get when they hold the real content was not measured. "0.48 on 19% of keys"
  could partly be the slots' normal share. Add a `real` (undamaged) condition with the same slots before quoting "zero keys
  capture attention".
- The geometry differs from C/D, where whole layers are zero-filled at every position, not the last 20% of positions in every
  layer.
- Only the last prompt token of one receiver; n=20; three models (rank agreement on 3 points is suggestive, not a test).
- That QK-norm is the cause. Testable predictions: Qwen3-4B (QK-norm) low mass; Llama-3.1-8B (no QK-norm) high mass.

**Paper status:** mechanism for contribution 2 ("mask, don't zero"). Report with the baseline condition once it is run.

---

## R-016 Fan-in confirmation at n=300: right-aligned positions fix the fan-in loss on Qwen2.5 (48.7 vs 35.3, p<1e-6); on Mistral it does no harm (+5.3, Holm 0.059)

**Run:** cells `p2_fanin_merge_qwen25_n300` (7 Dec 2026, 02:18-05:10, 172 min) and `p2_fanin_merge_mistral_n300` (05:10-07:05,
all five arms finished), worktree `LAKV_wt\paper2-fanin`, branch `paper2/fanin-merge`, code
`bce5ce3`, run by the queue (`run_queue.ps1` steps 5 and 6). Protocol v2, frozen settings (Qwen2.5 c/448, Mistral b/128).
```
python scripts\run_matrix.py --cell p2_fanin_merge_qwen25_n300
python scripts\run_matrix.py --cell p2_fanin_merge_mistral_n300
```
Arms: real, merge_concat, merge_right_aligned, merge_reencode, real@text. Exact McNemar, paired bootstrap (10,000, seed 0),
Holm over {right_aligned, reencode} as pre-registered in R-013. The question set is HotpotQA 0-299.

**Integrity:** `merge_concat` equals `real` on 300/300 questions, on both models. The replay is exact. Rows: 300 per arm,
none unscored. Qwen2.5 limit hits at 448 tokens: 1 of 300 in every arm (the same question), so as-scored and
hits-as-wrong give identical numbers.

**Qwen2.5, n=300:**

| Arm | Accuracy | vs real (arm-only / real-only) | Exact p | Holm p | Diff, 95% CI |
|---|---|---|---|---|---|
| real | 35.3 | | | | |
| merge_concat | 35.3 | identical | | | |
| **merge_right_aligned** | **48.7** | 51 / 11 | 2.8e-07 | **2.8e-07** | **+13.3 [+8.3, +18.0]** |
| merge_reencode | 49.0 | 48 / 7 | 1.3e-08 | 2.6e-08 | +13.7 [+9.0, +18.3] |
| real@text | 48.7 | | | | |

- Right-aligned vs text: 48.7 vs 48.7, 20 / 20, p=1.0, diff 0.0 [-4.3, +4.0].
- Re-encode vs text: 49.0 vs 48.7, 17 / 16, p=1.0.
- Right-aligned vs re-encode: 48.7 vs 49.0, 19 / 20, p=1.0. The cheap fix does as well as the expensive one.
- Real vs text: 35.3 vs 48.7, 12 / 52, p=4.6e-07 (the original fan-in loss, reproduced).

**Mistral, n=300 (final):**

| Arm | Accuracy | vs real (arm-only / real-only) | Exact p | Holm p | Diff, 95% CI |
|---|---|---|---|---|---|
| real | 28.7 | | | | |
| merge_concat | 28.7 | identical | | | |
| merge_right_aligned | 34.0 | 32 / 16 | 0.029 | 0.059 | +5.3 [+1.0, +9.7] |
| merge_reencode | 31.3 | 19 / 11 | 0.20 | 0.20 | +2.7 [-1.0, +6.3] |
| real@text | 30.7 | | | | |

- Right-aligned vs text: 34.0 vs 30.7, 34 / 24, p=0.24, +3.3 [-1.7, +8.3].
- Re-encode vs text: 31.3 vs 30.7, 21 / 19, p=0.87.
- Real vs text: 28.7 vs 30.7, 20 / 26, p=0.46. There is no fan-in gap on Mistral to fix, as at the earlier cell.
- Hits as wrong: right_aligned 32.0 vs real 27.0, p=0.040, Holm 0.080. Same picture.
- Pre-registered rule for Mistral (right-aligned no worse than real by more than 3 points): **met.**
- The bootstrap CI excludes 0, but Holm p=0.059, so the Mistral gain is suggestive, not confirmed.
- Limit hits at 128: 22 of 300 in every arm, all in the children (14 in child 0, 10 in child 1, 0 in the aggregator).
  They are shared across arms because the children are replayed.
- Mistral fan-in accuracy is low overall (28.7 real vs 52-54 for the Mistral chain). Fan-in with 128-token children is a
  hard setting for this model.

**Interpretation:**
1. The n=100 screen (R-013: 38 -> 53) holds at n=300 with the same size: 35.3 -> 48.7, and the n=100 and n=300 real
   numbers agree (35.3 is also the earlier `fanin_qwen25_hotpot` real).
2. The fix needs no recompute and reaches the text arm's accuracy. Re-encoding the children together buys nothing more,
   so the loss was not from the children having been built independently.
3. On Mistral, where fan-in had no cache-vs-text gap, the fix does no harm and may help.

**Does not show:**
- Why the far block is under-read (RoPE long-range decay is a candidate; not measured).
- More than two children, or any layout except fan-in with two children.
- A Qwen2.5 child-0-only / child-1-only breakdown at n=300 (done at n=100 in R-013; not redone).
- Latency, or Qwen3-8B / Llama.
- A dataset other than HotpotQA (fan-in has only a HotpotQA loader).

**Paper status:** go for contribution 3 (fan-in diagnosis plus fix). Confirmed on Qwen2.5. On Mistral it does no harm
(the pre-registered rule) and gives a gain that does not survive Holm.

---

## R-015 Content-matched relay on Qwen3-8B: the cache-over-text gap disappears when text re-reads the same content (n=300)

**Run:** cell `b1_qwen3_8b` (6-7 Dec 2026), `LAKV_wt\matrix-runner`, code `73ccb16`, protocol v2, frozen b/128, content-matched
text arm (the text receiver re-reads exactly the token stream the cache holds).
```
python scripts\run_matrix.py --cell b1_qwen3_8b
```
Rows: 300 per arm. `wrong` and `wrong@text` have 288 scored (12 with no valid donor).

| Arm | Accuracy (as scored) | Any-agent hits as wrong | Limit hits (any agent) |
|---|---|---|---|
| real | 60.7 | 33.7 | 139 |
| real@text (content-matched) | 60.0 | 32.7 | 142 |
| wrong | 16.0 | 11.5 | 132 |
| wrong@text (content-matched) | 15.3 | 10.8 | 132 |

| Comparison | n | Result | Exact p | Diff, bootstrap CI |
|---|---|---|---|---|
| real vs real@text, as scored | 300 | 60.7 vs 60.0, 3 / 1 | 0.63 | +0.7 |
| real vs real@text, hits as wrong | 300 | 33.7 vs 32.7, 3 / 0 | 0.25 | +1.0 [0.0, +2.3] |
| real vs real@text, hits excluded | 157 | 63.7 vs 62.4, 2 / 0 | 0.50 | +1.3 [0.0, +3.2] |
| wrong vs wrong@text, as scored | 288 | 16.0 vs 15.3, 2 / 0 | 0.50 | +0.7 |
| real vs wrong, as scored | 288 | 60.4 vs 16.0, 134 / 6 | <0.0001 | +44.4 |
| real@text vs wrong@text, as scored | 288 | 59.7 vs 15.3, 134 / 6 | <0.0001 | +44.4 |

**Link to R-010** (message-style text, `chain_qwen3_8b_hotpot`, same 300 questions): that text arm got 54.0, and real beat
it by +6.7 (32 / 12, p=0.0037). The content-matched text arm gets 60.0, so the gap falls from +6.7 to +0.7.
Content-matched text vs message-style text: 60.0 vs 54.0, 31 / 13, p=0.0096.

**Integrity:** the `real` arm matches `chain_qwen3_8b_hotpot` real on all 300 questions (0 different correct flags), so
the pipeline is deterministic across cells. `wrong` differs from the chain cell's `wrong` on 11 questions, which is
expected: the donor is drawn from a length-matched pool built for this cell.

**Interpretation:** on Qwen3-8B, as on Qwen2.5 and Mistral (R-011), the cache beats text only when the text arm gets
less information than the cache holds. With the same content re-read as text, the two are within one point, and a wrong
payload hurts both equally (about 44 points). The earlier +6.7 reflects format and missing passages, not a channel effect.

**Does not show:**
- Prefill cost on Qwen3-8B (R-011 measured it for Qwen2.5 and Mistral from older logs; not recomputed here).
- A formal equivalence test: the CI on the hits-as-wrong view is [0.0, +2.3], but no TOST margin was set.
- Anything about a thinking mode (see row 10, `think_lite`).

**Paper status:** contribution 1 now rests on three models (Qwen2.5, Mistral, Qwen3-8B). Update the claims table.

---

## R-014 The 512-token control: the 128-token limit did not create the cache-vs-text gap (Mistral, Qwen3-8B, n=100); Mistral wrong = none at 512

**Runs** (6 Dec 2026, `LAKV_wt\matrix-runner`, code `c5e2c08`, protocol v2, `max_new_tokens=512` for all arms):
```
python scripts\run_matrix.py --cell ctrl512_mistral_hotpot
python scripts\run_matrix.py --cell ctrl512_qwen3_8b_hotpot
python scripts\run_matrix.py --cell ctrl512_mistral_hotpot_audit      # none and wrong, both 100/100
```
Compared with the same questions 0-99 of `chain_mistral_hotpot` and `chain_qwen3_8b_hotpot` (frozen b/128). Computed
from the raw rows (`correct`, `hit_limit_agent0..2`); exact McNemar.

| Model | Budget | Limit hits (any agent) | Real | Text | Real-only / text-only | Exact p |
|---|---|---|---|---|---|---|
| Mistral | 128 (as scored) | 35 / 37 | 52.0 | 44.0 | 11 / 3 | 0.057 |
| Mistral | 128 (hits as wrong) | | 32.0 | 27.0 | 8 / 3 | 0.23 |
| Mistral | **512** | **0 / 0** | **53.0** | **49.0** | 9 / 5 | 0.42 |
| Qwen3-8B | 128 (as scored) | 47 / 51 | 67.0 | 60.0 | 11 / 4 | 0.12 |
| Qwen3-8B | 128 (hits as wrong) | | 36.0 | 34.0 | 6 / 4 | 0.75 |
| Qwen3-8B | **512** | **0 / 0** | **66.0** | **62.0** | 8 / 4 | 0.39 |

- **Truncation was heavy at 128 and is gone at 512.** At 128, 35-51% of questions hit the limit in some agent
  (mostly the Reasoner). At 512 no agent on either model hit it (0/200 questions per arm).
- **Real stays put when the budget grows:** Mistral 52 -> 53, Qwen3-8B 67 -> 66 (as scored; p=1.0 each).
- **Text gains:** Mistral 44 -> 49 (5 / 0, p=0.0625), Qwen3-8B 60 -> 62 (p=0.63). The real-minus-text gap shrinks from
  +8 to +4 (Mistral) and from +7 to +4 (Qwen3-8B). Neither gap is significant at n=100, at either budget (as scored).
- **Direction is the same at 512:** real >= text on both models. The cache arm is not worse than text when truncation
  is removed.

**Mistral wrong vs none at 512 tokens, final (the R-012 question).** Both arms complete (100/100). 5 wrong rows have
no valid donor, so 95 are paired (as in R-012).

| Budget | Paired n | Wrong | None | Wrong-only / none-only | Exact p |
|---|---|---|---|---|---|
| **512** | 95 | **22.1** | **22.1** | 4 / 4 | 1.0 |
| 128 (R-012, v2) | 95 | 22.1 | 22.1 | 3 / 3 | 1.0 |

The two budgets give the same answer, and no wrong or none question hit the limit at 512. The older-protocol result in
R-012 (14.6 vs 23.6, 4/12, at 512 tokens) is **not reproduced** under protocol v2 at 512 tokens either. So the token
budget is not the cause of the difference; the protocol change is. "Wrong ≈ none in the Mistral chain" holds at both
budgets under v2.

**Integrity:** zero limit hits at 512 means no truncation artefacts in these cells. Row counts are 100 per arm for
the real, text and none files. Questions are paired by `qid`.

**What this does not show:** it does not say the 128 budget is irrelevant for text, since text rose 5 points on
Mistral (p=0.0625). It does not rule out a small real-vs-text gap: the 512 CIs were not computed and n=100 is small.
It says nothing about Qwen2.5, which has no 512 control cell. The wrong-vs-none result is one model, one dataset.

**Paper status:** supports saying the cache relay is not an artefact of a short generation limit on these two
models. Report the 512 numbers as the control. Do not call the real-minus-text gap significant at either budget.
Decision pending: `chain_qwen3_8b_2wiki` and the other tier-1 cells at 128 or 512.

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
