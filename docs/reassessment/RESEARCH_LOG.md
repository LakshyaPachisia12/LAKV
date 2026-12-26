# Research log

What we discussed and decided, and why. Newest first. Results with numbers
live in `RESULTS_LOG.md` (referenced as R-xxx). Designs live in
`DELIVERABLE_1_AUDIT_AND_ROADMAP.md`, `PHASE1_PILOT_SPEC.md` and
`NEW_DIRECTIONS.md`.

---

## 2026-12-26: the last two runs (R-127, R-128) finished and analysed (R-129, R-130); experiments are frozen

- Both finished: R-128 on the 4090 (200 rows, gate PASS) and R-127 on Modal L40S (200 rows per cell). Pulled read-only from `lakv-vol`; the Modal app list was empty. The first gate run on the Llama cells said "0 rows" because the per-question logs were not pulled yet; after pulling them (2210 lines, new 420 appended, old part byte-identical) both cells PASS.
- **R-130 (MuSiQue, no cache): the cache helps.** none 5.5% against real 23.5% (+18.0 [+11.5, +24.5], 42 vs 6, p = 1e-7) and real@text 19.5% (+14.0, p = 1.5e-5). All three predictions met. The last `\pending` in section 4 is filled. The no-cache accuracy is 5.5, well under my guess of 12.
- **R-129 (Llama mask arm): a half result, and it changes a sentence in the paper.** The masked sender is identical to R-123's on 200/200 questions. Marker: leak 13.6% to 0.0% (direct token leakage, Holm over four p = 0.023). Caps: 19.8% to 9.9% on the 101 clean questions, still 9.9 points above text (p = 0.008). M - C is -9.9 where the rule asks for -10 or more, and its Holm p over the four pre-registered tests is 0.062 (the script's per-suffix Holm gives 0.031; I report the pre-registered one). The reading rule says **partial** for caps. P1, P2 and P4 fail on caps (P1 by 0.1 point), all pass on marker, P3 passes on both.
- **Consequence:** "the instruction tokens are the channel" is true on Qwen2.5 and for the Llama marker, and only half true for Llama caps. Rule 4 in section 8 now says "removed the leak in three of four settings and halved it in the fourth, or relay text" (text leaves at most 1.5% in all four). Where the other half sits is not known and we did not run anything to find out (Qwen3-8B mask arm and layer sub-bands were skipped by decision, so this goes in Limitations).
- Paper: §4 (MuSiQue sentence, role paragraph), §8 (Rule 4, `tab:rules` Llama cells), §9, Fig 4 caption and panel b (Llama masked bars; PDF regenerated, not viewed because there is no PDF renderer here). No `\pending` remains except the header comment in `main.tex`. Not compiled (no LaTeX here).
- Everything frozen: no further Modal or 4090 runs are planned. Spend on this wave stays under the $100 cap (R-127 was about $3-4).

---

## 2026-12-23: Modal R-111/R-112 and the local follow-up queue (R-118 to R-120) finished and analysed (R-122 to R-126)

- Everything finished overnight: the queue stopped after step Q2, the Modal app list is empty, all 10 Llama cells are on `lakv-vol` and were pulled read-only (cells and the Llama log folder).
- **A check was wrong, not the runs.** `verify_exp3to6.py` did not match the model, so Qwen2.5 band rows replaced Mistral and Llama rows of the same question ids and every 32-layer band cell "failed" (the queue log shows two smoke FAILs on Mistral; the queue went on to the full cells anyway). Fixed in the script (model in the row match); all 8 local and 10 Llama cells PASS. Matrix result files were never affected. A regression test for the model match is still to add.
- **R-124 (Qwen2.5 mask arm): direct token leakage.** Hiding the 30-32 suffix tokens takes the Verifier from 17.1% (caps) and 13.0% (marker) to 0.0%, back to the text level. Accuracy unchanged. P4 failed: the voice-following (echo) also drops to the text level, so it is read off the suffix tokens too, not off the rest of the cache.
- **R-125 / R-123: the leak replicates.** Qwen3-8B (gate passed, clean caps n = 41: 19.5% vs 0.0%, +19.5) and Llama-3.1-8B (caps +19.8, marker +13.6, clean n = 101 and 59). Qwen3's sender obeys 79.5% / 100%, so its clean subset is small or empty and the all-200 numbers (82.5%, 99.5%) mostly measure voice-following.
- **R-122 / R-126: the zero-key location is model-specific, and this is the one claim that needs softening.** Qwen2.5: top third (R-115). Mistral and Llama: **bottom third** (+42.0 of +47.0; +52.0 of +53.0). The registered "Qwen2.5 replicates on Mistral" rule fails. Inside Qwen2.5's top third, no slice of three layers costs more than 5 points (sum 3.0 against 20.0).
- Mistral's real (52.0) and whole-cache zero10 (5.0) reproduce the dose grid exactly.
- Fig 4 regenerated: panel a now has three models (Qwen2.5, Mistral, Llama), panel b has Llama and the masked Qwen2.5 bars; zero pending panels. Qwen3 is not drawn in panel b (its all-200 bars are near 100% and would need a broken axis).
- Paper: §4 and §5 slots filled, role and location sentences rewritten, REVISION_NOTE updated. Not compiled (no LaTeX here).
- Open: `\pending{n=300}` (MuSiQue vs no cache; the none arm was skipped), `fig:overview` / `fig:pareto` undefined.

---

## 2026-12-22 (evening): R-110 finished and analysed (R-121); Fig 2 complete

- OLMo-2 and Llama Exp 2A finished on Modal after the gate fix; pulled read-only with Qwen2.5-14B. Six-model table: P1, P2 and P3 met, **P4 not met** (the damping formula overestimates Llama by 0.079; it was 0.050 on Mistral), and the within-OLMo-2 layer correlation is negative (-0.39) although the pooled six-model value is +0.89. Both are stated in the paper instead of the pooled number alone.
- `make_figures.py` rerun: Fig 2 has no pending panel. §5 slot filled, REVISION_NOTE updated. R-111 and R-112 still running on Modal; their slots stay.

## 2026-12-22 (afternoon): local 4090 queue for three Experiment 4/5 follow-ups designed, tested and pre-registered (R-118, R-119, R-120)

- Modal R-110 smoke stopped on my own gate (zeroed < intact on OLMo-2, which is the predicted direction for a QK-norm model); gate fixed for OLMo-2 only, test added, rerun launched by the user; Qwen2.5-14B Exp 2A finished (0.1437 -> 0.3844). Logged under R-110.
- New work, CPU only, nothing run: `scripts/run_exp4_5_followup.ps1` on `exp/novelty-wave`, four steps in cost order: M (Qwen2.5 role leak with the sender's suffix tokens hidden from attention, 2 cells, about 1.1 h), S (Qwen2.5 top third in three sub-bands under zero10, 3 cells, about 0.9 h), B (Mistral-7B zero-key bands, 5 cells, about 1.5 h), Q (Qwen3-8B role leak, 2 cells, about 2.6 h, behind an uptake gate). About 6.5 GPU hours with model loads.
- Design decisions worth remembering: (1) the mask hides the 30-32 whole tokens of the suffix only, not the whole system prompt, because position 0 is the attention sink and hiding it would wreck generation and confound the result; the cost is that later sender tokens that already absorbed the suffix are untouched, which is exactly the "downstream entanglement" arm of the reading rule. (2) The Qwen3 gate asks that the suffix take effect at the sender OR the Verifier on at least 1 of 10 questions, not that the sender obey: on Qwen2.5 caps the sender obeys on 3.5% and the Verifier on 17.1%, so the request's "sender obeys" gate would have rejected the one positive result. (3) Mistral Exp 5 skips evidence patching (R-115: chimeric caches). (4) The Mistral reference real/zero10 numbers are already known (52.0 / 5.0 at n = 100, `c1_dose_mistral`), so the new reference cells double as a determinism check.
- Verifier bug found and fixed: `rows_for` accepted rows with a novelty setting the cell does not have (plain `A_nopass` rows are shared by lb_, rc_, bp_ and sd_ cells), so a plain arm could be checked against band or role rows and a new masked cell would have contaminated the plain rc cells' rows (and `analyze_exp4.pick`). Rows with extra novelty keys are now excluded in both; all 23 earlier local cells re-PASS; R-116 reproduces to the digit (17.1 / 1.0, +16.1, p = 7.9e-9). Band checks now compare the logged layers with `band_layers(n_layers, band)`.
- The echo (voice-opening) definition in R-116's raw read is whitespace-normalised; the script now uses the same definition and reproduces 11.0 / 26.5 / 7.0.
- Tests: 28 new (`tests/test_followup_exp4_5.py`), full suite 2,496 passed, 5 skipped, 3 xfailed (the earlier 2,467 plus these), including the whole pipeline on CPU with the real Qwen2.5 and Qwen3 chat templates and tokenizers and a tiny random model, and a direct test that masked cache positions cannot affect the logits. Not tested: the GPU run itself; the smoke steps in the queue are the check.

## 2026-12-22 (midday): raw read for R-116, four paper figures, manuscript integration to R-117

- Modal R-110, R-111, R-112 launched by the user; nothing on Modal touched from here.
- R-116 raw read done (five random questions per suffix, plus echo counts). Finding that changes the reading: through the cache the Verifier tends to carry on in the sender's voice (first 60 characters equal the sender's on 11.0% of standard questions via cache against 2.0% via text; 26.5% under caps, 7.0% under marker, and 14 of 26 obeying marker Verifiers are echoes). The caps result is mostly not an echo (6 of 38). The paper says "rides on a copying tendency", not "obeys the system prompt".
- Figures: `docs/latex/v2/figures/make_figures.py` writes four vector PDFs from the logs (Fig 1 latent bandwidth, Fig 2 zero-key, Fig 3 fan-in decomposition, Fig 4 layer bands and role bleed-through). It asserts the key values against RESULTS_LOG and stops on a mismatch. Fig 2 and Fig 4 draw dashed placeholders for R-110/R-111/R-112 and fill in on the next run once the files are in `results/attention_mass` and `logs/run_condition`/`results/matrix` of the data root (pull from `lakv-vol`, `exp2a_out` for the attention summaries; `--attn_dir`).
- Paper (`docs/latex/v2`): section 4 gets Llama GSM8K and MMLU-Pro in the content x channel table (eleven settings), a latent-bandwidth paragraph with Fig 1 framed as "cache equals the text of the passages, beats message-only text", and the role paragraph; section 5 gets OLMo-2 accuracy, the 10% logit audit, the layer-band paragraph (with the inconsistent-cache caveat) and Figs 2 and 4; section 6 gets the exploratory K >= 3 decomposition with the failed gate and the fp32 check, and Fig 3; limitations and an appendix section for MuSiQue depth.
- Verification of section 5 against the logs: all 15 attention-table rows match the saved summaries; rho 0.99 (all) and 0.93 (unseen), 6.5e-4 layer-0 gap, Mann-Whitney p = 3e-4, 0.05-10.3x and 1.43-10.3x ranges reproduce. Corrected in the text: "6e-4" to 6.5e-4; Qwen3-8B zero-vs-mask "at most one discordant" to two (cells 20% and 40% are 1/1); "63 vs 63" to 63 vs 61 (R-007); "p < 2e-6" to <= 2e-6; the three `\pending` numbers filled from the logs. The R-102 values at 10% were not in the paper and are now.
- Not done and said so: the paper was not compiled (no LaTeX here), so figure layout is untested; `fig:overview` and `fig:pareto` were already undefined and still are.

## 2026-12-22 (morning): local 4090 family and Modal Llama GSM8K/MMLU-Pro read and logged (R-113 to R-117)

- Modal app list was empty. Both Llama cells (`b1_gsm8k_llama31_n300`, `b1_mmlupro_llama31_n300`) are complete (300 rows per arm), `verify_wave_c.py` passes: real equals real@text within +-5 on both (R-113). Nothing to resume.
- The 4090 queue had finished everything (Exp 3 full-text Qwen2.5, Exp 5, 4, 6). `verify_exp3to6.py` passes on all 20 cells after one verifier fix: `rows_for` did not match on dataset, so `bp_ref_qwen25_n100` real was checked against MuSiQue rows and reported 20 false problems (fixed, regression test; result files were never affected).
- R-114: Qwen2.5 full text matches the cache at cap 0 and in the distractor arm; all four R-106 predictions met across two models.
- R-115: zero-key harm sits in the top third only (+20.0 of +40.0). Evidence patching: top band worst (5.4%, below no relay), the rule says "distributed", but the band patch makes a chimeric cache, so d_b is not a clean location measure. P2 and P3 failed.
- R-116: unexpected. The Qwen2.5 Verifier obeys the sender's uppercase instruction 17.1% through the cache against 1.0% through text (+16.1, p 8e-9), and the marker 13.0% against 1.5% (unregistered, because the sender obeys the marker itself on all 200 questions and the registered clean subset is empty). Mistral shows nothing, but its sender ignores the instruction, so that null says nothing about its cache. The obedience script `scripts/analyze_exp4.py` is new. Five-random-question raw read not done (three obeying questions read).
- R-117: KIVI cost 4.0-6.5 points at every depth, does not grow; depth flat; rule outcome inconclusive. MuSiQue accuracy near the floor, no `none` arm.
- Not launched, by the user's rule: Modal R-110 (Exp 2A), R-111 (Exp 5 Llama), R-112 (Exp 4 Llama).

## 2026-12-21 (morning): Modal cross-family runs prepared (R-110, R-111, R-112), not launched

- Fixed R-108's count (76 disagreements, not 86). R-109: verifier passes on both Llama full-text cells; 90% CIs of cache minus full text are inside +-5 (cap 0 -0.5 [-2.5, +1.5], distractor +1.5 [-0.5, +4.0]).
- Built and CPU-tested (full suite 2,463 passed): `scripts/modal_exp2a.py` (OLMo-2 and Llama on L40S, Qwen2.5-14B on A100-80GB), `analyze_exp2a.py` for six models, ten new matrix cells (`bp_*_llama31_n100`, `rc_llama31_{caps,marker}_n200`, all dry-run clean), and a Modal smoke gate that now runs `verify_exp3to6.py` on lb_/rc_/bp_ cells.
- Bp and rc Llama cells log to one shared file (config `A_nopass`), so they go in one sequential L40S call, not two parallel ones.
- Pre-registered before any run. Launch commands handed over; nothing started.

## 2026-12-21 (early): fp32 check and Llama full-text cells came back (R-108, R-109)

- R-108: all 76 (question, pair) disagreements from Exp 1 (Qwen2.5 49 pairs, Qwen3-8B 27) agree in fp32 -> "bf16 near-ties". The R-104 gate failure was rounding. Only the previously disagreeing questions were rerun.
- R-109: Llama full text vs cache: cap 0 58.5 vs 58.0, distractor 62.0 vs 63.5, both within about 2 points; message-only text is 38-42 points lower. So the large gaps of R-103/R-105 were the missing passages. This changes how the bandwidth result is worded in the paper. The distractor bump shows in full text too (62.0 vs 58.5).
- Modal GSM8K/MMLU-Pro job still running (GSM8K `wrong` arm at 25/300 when pulled; no MMLU-Pro folder yet). Qwen2.5 full-text script still waiting on the 4090 queue.

## 2026-12-20 (night): Experiment 3 on Qwen2.5 finished and logged (R-105)

- `lb_qwen25_cap32_n200` finished; all seven Qwen2.5 cells pass the verifier. R-105: the cache is flat at 56.5-58.5 for every sender, message-only text climbs from 19.0 (cap 0) to 53.5 (uncapped); gap +39.5 at cap 0, +40.5 distractor, +3.0 uncapped (p = 0.35). Same shape as Llama (R-103). Distractor-leakage check still not done.
- Corrected R-103's wording: the "sender cap-hit" counts were the log's token-limit flags against the cell budget, not against the cap.
- The 4090 queue moves on to family 5 (band patching). Google Doc not yet updated with R-105 to R-107.

## 2026-12-20 (late evening): paper v2 R-101 row; Exp 1 fp32 check built; Exp 3 full-text arm and the Llama distractor anomaly

- User relaunched the Modal Llama GSM8K/MMLU-Pro run with the relaxed smoke gate; the 4090 queue was not touched (CPU only).
- Paper v2 (commit 2977198): Mistral-7B GSM8K row added to the content x channel table (nine settings now; no none arm), counts in abstract, section 4, setup and limitations updated; `REVISION_NOTE.md` line 5 fixed (R-089 finished, R-101).
- Exp 1 breakdown printed from `results/exp1_summary.json` (all six cells). `scripts/exp1_fp32_check.py` built and CPU-tested; R-107 pre-registers it. **It cannot run on the 4090**: fp32 weights are about 30-32 GiB. The script refuses instead of running out of memory; the realistic place is a Modal L40S/A100, which needs a wrapper and the saved children logs on the volume (not built).
- Exp 3: a full-text arm already exists at the uncapped sender (B1 `real@text`, same questions), and it matches the cache (Qwen2.5 +0.5, Llama +1.5 cache minus full text). It does not exist at cap 0 or in the distractor arm. Four cells added and pre-registered (R-106), dry-run clean, CPU-tested; not queued.
- Llama distractor 63.5 vs uncapped 57.0 (22/9, p = 0.029, Holm 0.064, post hoc) is not a Qwen2.5 effect (15/13) and not explained by sender trace length. No mechanism claimed.
- Built the Modal L40S wrapper for the fp32 check (R-107) and staged its K=4 bundle on `lakv-vol`; built `scripts/run_exp3_fulltext_qwen25.ps1` (waits for `run_exp3to6.ps1`, then the two Qwen2.5 full-text cells). User decided to skip the Llama counting-prompt distractor test (post hoc, Holm p = 0.064, no Qwen2.5 replication).

## 2026-12-20 (evening): why the Modal b1 launch never ran; Exp 1 gate diagnosis; R-083 and full-text checks

- **Modal Llama GSM8K/MMLU-Pro (`b1_*_llama31_n300`) never started because the smoke gate rejected it, not because Modal failed.** The smoke ran and wrote all arms (10 rows each, in `lakv-vol:results/matrix_smoke`). GSM8K passed (10 scored in every arm). MMLU-Pro's `wrong` and `wrong@text` arms had 8 scored of 10 (two questions without a length-matched donor, by design; R-101 had 6 of 300 on Mistral). `check_smoke` demanded 10 scored rows in every arm, so it returned a problem, `modal_runner.py` exited 1 and the launcher printed "SMOKE FAILED, full run NOT started" for both cells (they share one call). Fix in the novelty-wave worktree: wrong arms need all 10 rows and at least 7 scored; other arms unchanged; 4 new CPU tests (`tests/test_modal_smoke_check.py`). Not committed or relaunched yet.
- R-083 (`none_qwen25_14b_hotpot`) finished and is logged as R-091; the Llama and 14B none cells in `docs/latex/v2/sections/04_relay_vs_text.tex` are filled (18.5 and 20.4). The remaining `\pending{}` marks in v2 are other items (queue 2 / R-022, R-089 text). `REVISION_NOTE.md` line 5 still says R-089 is pending and running; it finished (R-101) and is not in the paper yet.
- Exp 1 gate failure diagnosed on saved logs (see the R-104 "Gate diagnosis"): short answers diverging a few tokens in, outcome differences 0-4 questions per pair, accuracy differences at most 1.5 points; reads as bf16 numerics, unproven; fp32 rerun of the disagreeing questions would settle it.
- Exp 3 has no full-text (passages plus sender output) baseline on either model; R-103 now says so.

## 2026-12-20 (afternoon): Experiment 1 finished (R-104, gates failed); Experiment 3 Llama part analysed (R-103); Experiment 3-6 queue started

- Experiment 1 finished 16:29. Every cell failed the 97% token-agreement gate (92-98.5%, none under 90%), so R-104 is exploratory by the pre-registered rule; no rerun. Result: gap reproduced at K = 4 (+8.0, +12.0), classifier says mixed, not sink-bound; the "context" step is large only on the path where positions are still contiguous.
- Modal: the five Llama Experiment 3 cells had finished. Pulled them and the run logs into the worktree; verifier passes (200 rows per arm, 0 problems). R-103: a 0-token sender's cache gives 58.0 vs 20.0 for text (none 19.0); distractor sender 63.5. Distractor-leakage check not done (rows do not carry the message text).
- Gap in my reporting: I could not verify the Modal GSM8K/MMLU-Pro (`b1_*_llama31_n300`) cells; the volume has no output folder for them. Unknown whether the smoke failed or never ran; the user's launcher window has the answer.
- The 4090 queue (`run_exp3to6.ps1`) started at 16:29 with `lb_qwen25_cap0_n200`.
- Google Doc "Causal Audit Results" not yet updated with R-103/R-104.

## 2026-12-19 (night): results logged: R-089 (R-101), Experiment 2A (R-102), OLMo-2 (R-100); Experiment 1 still running

- R-089 finished at 19:52: real 56.3 vs real@text 56.0 on Mistral GSM8K (90% CI [0.0, +1.0]), wrong 8.5 on both channels. Logged as R-101.
- Experiment 2A finished: P1 and P2 met (Spearman +0.86), P3 at the limit for Mistral (0.050). Logged as R-102.
- OLMo-2 zero-key (Modal): masked10 54 vs zeroed10 56 vs intact 57 vs none 19; equivalence at +-5 not shown (90% CI [-8, +4]); logged as R-100.
- The timing rerun the user pasted is the one already logged as R-093 (same numbers); nothing new to add.
- Experiment 1 is on its first cell (`x1_qwen25_k2_n200`, 11 arms) after 1.5 h at 22:16, slower than the 6 h estimate for the whole experiment; the queue for Experiments 3-6 waits for `results\exp1_summary.json`. At my last check it had not been submitted in the user's window.

## 2026-12-19 (evening): novelty wave Experiments 3-6 built and pre-registered (R-096 to R-099)

- User launched Experiment 2A -> 1 (queued behind R-089, PID 33144 still running at my last check) and the OLMo-2 Modal smoke (Experiment 2B). Two older `launch_modal_smoke_then_full.ps1` windows from the `acl-next` folder (`zk_zeroed1...` cells) were also still open; not mine, I did not touch them.
- Built on `exp/novelty-wave` (commit 3c4e73e): sender cap, sender task and sender system suffix on both pipelines; cap 0 relays the sender's prompt cache only; band patching (`wrong` from the length-matched donor, `zero10`) per third of the layers; chain depth 2-4 with `B_int4_kivi_nopass`. 30 new cells, all pass the strict dry run; full suite 2419 passed.
- Choices I made and stated in the entries: the uncapped reference for Experiment 3 is the standard chain cell with the frozen budget (448 on Qwen2.5, not 512); no `none` arm at depths 3 and 4; no new MuSiQue loader, because `load_musique` already exists; band-wrong donors are cut or zero-padded to the real length (sensitivity analysis fixed in advance); Experiment 4 counts obedience only on questions where the sender itself did not follow the instruction.
- Largest cost item: Experiment 6 part A, about 10 GPU hours on the 4090. The cells are independent, so H = 3 can be dropped.
- Not yet run on any GPU: all of the above. First GPU contact is the Modal smoke for Llama GSM8K and MMLU-Pro and the 4090 smoke of each new cell.

## 2026-12-19 (afternoon): "Mechanistic & Novelty Expansion" wave started; Experiments 1 and 2 built and pre-registered (R-094, R-095)

**This supersedes the 12:35 decision** ("R-089 is the last experiment; after it, all GPU and Modal work freezes"). The user launched the wave explicitly, with about $130 of Modal credit under a $200 cap and a limit of $100 new spend. The manuscript freeze date in the paper plan is separate and still stands; whatever lands after it needs a decision from the user.

**Setup.** Branch `exp/novelty-wave` (worktree `LAKV_wt\novelty-wave`), cut from `acl-next` as asked. `acl-next` alone lacked the R-081 / KIVI / Wave C code, so I merged `exp/acl-wave-c` and `exp/acl-main-upgrades` into it (6 conflict hunks, all "both sides added", resolved as unions; 2,332 tests passed before my changes, 2,391 after). R-089 and the Modal 14B job were not touched; nothing was launched.

**Built and tested (CPU only):**
- **Exp 1:** `lakv/fanin_joint.py` (block-diagonal / shared-sink / hidden-sink / full-context masks and positions), 7 joint arms and 2 sink-stripped cache merges, importer for the saved children, verify and analysis scripts, queue `run_exp1.ps1`. Cells `x1_*`.
- **Exp 2A:** logit-distribution capture in `attention_mass.py`, `analyze_exp2a.py`, queue `run_exp2a.ps1`.
- **Exp 2B:** OLMo-2-7B-Instruct registered (matrix model, frozen settings, Modal L40S), three cells; span-mask hooks tested on OLMo-2's own attention class.

**Three things I got wrong first and fixed (so the next reader knows what the checks are for):**
1. **A gate with no power.** My first gate compared logits at 1e-3, but on the tiny test model cross-child attention moves the last logit by only 5e-5, so the gate would have passed with the wrong mask. I scaled the Q/K weights so attention is peaky (9e-4 gap against 2e-6 for the gates) and tightened the tolerance to 1e-4. A test now asserts that full causal attention fails the gate.
2. **A vacuous dry run.** My first batch of Experiment 1 cells landed after `grids:` in the YAML, so `run_matrix --cell` said "no cells match" and my `grep -c "NOT IMPLEMENTED"` counted 0 as success. Moved them into `cells:`; the dry run now fails loudly if a cell is missing.
3. **A path-dependent decomposition.** The first decomposition went through `merge_concat`, which is 13 points worse than right-aligned at K = 2, so the "positions" step would have been strongly negative and the "context" share inflated. Added a second path (positions first) and the rule that context must dominate on both.

**Open items for the user:** none block the launch. R-089 is the only thing the 4090 is doing (real 300/300, real@text 50/300, wrong and wrong@text still to run at my last check), so Experiment 1 and 2A wait for it.

**Not built yet (designs only):** Experiments 3 to 6. Each gets its own pre-registration when its code is built and tested.

---

## 2026-12-19 (12:35): 14B none arm done; paper and revision note updated; freeze after R-089

- **R-091 final:** Qwen2.5-14B wrong − none is +0.3 [−2.4, +3.1], so the prediction is met there. Six of eight settings are null; Llama (−7.7) and Qwen3-8B HotpotQA (−2.8) show a harm that text shows equally.
- **Paper:** §4 now frames wrong vs none as channel parity. It separates this shared content harm from the KV-specific failures: zero-fill, which scores below no relay, and K≥3 fan-in, which falls behind same-content text but is not below no relay. §5 adds the Llama/14B zero-key result. The appendix adds the timing medians, the spill note and the payload table. `tab:equiv` and the revision note have no placeholders left.
- **Google Doc run table:** 16 rows added (R-074 to R-093, plus R-089 as running).
- **Decision (user):** R-089 is the last experiment. After it, all GPU and Modal work freezes, and the focus is the manuscript.

---

## 2026-12-19 (11:50): Modal R-083/R-088 and the timing rerun landed (R-091 to R-093)

- **R-092:** zero-key replicates on Llama and 14B (masked = intact, zeroed far below none).
- **R-091:** on Llama a wrong relay is 7–8 points below none, in cache and text alike. My |wrong−none| < 4 prediction failed there. The paper must not say wrong content is harmless; it can say the cache does not amplify it. 14B is still running (175/300).
- **R-093:** the timing rerun fails its own validity criteria. The two slow Mistral text hops coincide with reserved memory above 24 GB, which points to a spill. So I do not cite it as clean; medians plus the payload table are the honest systems claim.
- **Local:** the R-089 Mistral GSM8K job started 10:22; real arm 250/300 at 11:52.

---

## 2026-12-19 (late): §6 K-scaling and compression paragraphs; three final runs before the 22 Dec freeze (R-088 to R-090)

**Paper.**
- §6 now says where separately built caches stop combining: right-align up to two children; beyond that, re-encode or relay text (R-087, R-085, R-080).
- It also covers compressing the merged caches: KIVI's value fix removes the Qwen3 cost (R-086).
- The revision note gets one R-081 line. The Llama/14B `none` placeholders stay until R-083 lands.

**Three final runs, all prepared and dry-run:**
- **R-088:** zero-key on Llama and 14B (Modal, two separate processes, after or alongside R-083).
- **R-089:** Mistral GSM8K content-matched 2×2 (local 4090, about 11–14 h).
  - Chosen over Llama on Modal because it is free, the GPU is idle, and the code path exists locally.
- **R-090:** systems.
  - The payload table is computed from saved records (cache 13,552×–46,356× larger than the same content as text).
  - The timing rerun is optional.
  - An old isolated profile already shows the slow text hops are not caused by deterministic kernels. So the rerun drops the planned `--no_deterministic` test and adds `--free_between` (empty the allocator between questions, log peak reserved).

---

## 2026-12-19 (night): the 17 Dec queue had already run everything; R-077 to R-081 analysed (R-084 to R-087)

**Correction.** I told the user three times today that the R-077 to R-081 queue had "not been launched".
- That was wrong. The 17 Dec 20:14 run (`followups2_20261217_2014.log`) completed steps 1-6 and 9-12, all OK, by 18 Dec 02:37.
- I had read only the log names and an earlier summary, not the step results.
- Today's relaunch found every cell complete and passed the step-9 gate again.

**Results:**
- **R-084:** the loader fix changes nothing.
- **R-085:** reencode replicates on Qwen2.5 (+17.3) but is not shown equivalent to text.
- **R-086:** KIVI's value fix works on Qwen3-8B (k4v8 and kivi_full both equivalent to bf16).
- **R-087:** at K = 4 the content-matched text beats right_aligned on Qwen2.5 and Qwen3-8B. The pre-registered reading is KV-specific, and my prediction ("shared") was wrong.

**What this means for the paper:**
- §6 needs a K-scaling paragraph. Right alignment fixes fan-in at K = 2, where it equals the content-matched text on all three models. At K ≥ 3 separately built caches stop combining, and only joint encoding or re-encoding recovers the loss.
- This is a real limit of KV relay, found with the reviewers' own control. It should be stated plainly in the paper and the revision note, not softened.

**Running now:** two Modal jobs, R-083 `none` arms for Llama and 14B (started 09:23). Nothing local.

---

## 2026-12-19 (evening): paper revised for the AC's two revisions; donor drift claim corrected; R-083 pre-registered

**Correction.** I had told the user that wrong-arm donors "drift up to ±27% at hop 2". That was wrong.
- The logged `len_ratio` compares the donor with the cache it replaces *in the wrong run*, which holds the Verifier's own reply.
- Against the real arm's length, every donor at every hop is within 0.950–1.050, in all eight b1 cells and all five models (`checks/donor_vs_real_length_hop2.py`).
- The R-082 entry is corrected. The paper says this precisely: what drifts is the replaced stream, not the donor.

**Paper (`docs/latex/v2`).** Edits made in this pass:
- §3: a new "Donor handling" paragraph; Llama-3.1-8B and Qwen2.5-14B added as untuned models.
- §4: `tab:equiv` is now a table\* with content × channel and wrong−none for eight settings. The text is rewritten.
- §6: a new fan-in table (`tab:fanin`) for five models.
- Limitations: models and donors.
- Abstract: one sentence.
- Bib: Llama 3.
- `REVISION_NOTE.md`: drafted. Its two placeholders wait for R-083.

**Wrong vs none, unified (R-083 part 1).** b1 wrong vs chain none on the six local settings agrees with the chain-cell wrong. Llama and 14B have no none arm, so two cells were added (acl-next 0b488f1) and pre-registered as R-083 part 2. They run on Modal.

**Queue (`run_followups2.ps1`).** It is still not launched. Nothing in it is needed for the AC's two revisions. It is fan-in robustness (R-077 to R-081) and the KIVI value fix (R-078).

---

## 2026-12-19 (later): Modal cells found finished but unanalysed (R-082)

The four R-056 cells finished on Modal on 13–14 Dec, but no one had pulled them. I downloaded the results and logs, read-only, into `LAKV_backup\modal_20261213`, and analysed them as R-082.
- **Both pre-registered primaries hold:**
  - cache = same-content text on Llama-3.1-8B and Qwen2.5-14B;
  - right_aligned beats real in fan-in on both models.
- **They answer the "only 7–8B / mostly Qwen" point directly.**
- **One finding for the paper's donor description:** at hop 2 the cache stream includes the receiver's own generation, so its length is not within 5% of the target, even though nothing is padded.

Status:
- Nothing is running locally or on Modal.
- The R-077 to R-081 queue has still not been launched.

---

## 2026-12-19: ARR meta-review for submission 6698 (overall 2, resubmit next cycle)

The AC (JYkG) recommends 2, "resubmit next cycle". The meta-review was last modified 18 Dec. It concedes the topic is interesting.
- **Reasons to publish:** the no-cache control, and the passage-access interventions in both directions.
- **Revision 1:** rerun wrong-cache vs no-cache with unmodified, length-matched donors, and describe the donor handling.
- **Revision 2:** compare real and wrong content through cache and through text, with the same donors.
- **The AC's main complaint:** those controls were only promised in the rebuttal.

**Checked against what has run.** Both revisions already exist under protocol v2, at n=300:
- **Revision 1.** Donors are held out (questions 300-399) and length-matched within 5%. They are injected unmodified, with no padding or cutting (`causal_audit.select_length_matched`, and `fanin_arms.py` "wrong" = length_matched). Results are in R-009, R-010, R-036 and R-041:
  - In the chain, wrong ≈ none on all three models and both datasets.
  - In fan-in, wrong < none.
- **Revision 2.** In the B1 cells (R-009, R-015, R-033, R-034, R-069), wrong vs wrong@text has 0-2 discordant pairs in every cell, and real vs real@text is TOST-equivalent.
- **Draft status.** The v2 draft (`docs/latex/v2`) already reports revision 1 (03_setup, 04_relay_vs_text). It does not yet have:
  - a 2x2 table (channel x content);
  - the fan-in donor description;
  - the count of unscored questions (no donor within 5%).

**Decision proposed to the user:**
- Don't file a meta-review issue report; the meta-review is fair.
- Resubmit to the next cycle with the v2 draft, plus a revision note that maps each point to its table.

Status of the R-081 queue: not launched yet. The last queue log is followups2_20261217_2014, the R-080 run.

---

## 2026-12-17 (night): R-081 built and pre-registered (content-matched fan-in control at K = 2/3/4)

Chosen after reviewing every open reviewer point against what has run:
- The K-scaling table is the paper's most exposed weakness.
- Its only comparison is with conclusions-only text, so the reviewers' own confound applies to it.
- `fanin_text_ids` replays saved children and costs about 1 GPU hour for all three models and K = 2/3/4.

**Built:**
- 11 cells.
- A token-for-token reproduction gate against audit_checks' K = 2 rows.
- Queue steps 9-12, appended to `run_followups2.ps1`. Steps 7-8 now skip themselves because R-080 is complete.
- Analysis `--part 81`.
- 22 tests. The CPU suite has 2217 passing; the dry run is clean.

Two Wave A two-child questions (239, 276) are rerun with the fixed loader so the Qwen2.5 K = 4 references are clean.

Not chosen for now:
- 14B: needs disk space or cloud keys.
- Cross-weight agents: about 1.5 days of code.
- More K = 4 fixes: Wave A pruning failed, and reencode costs what text costs.

---

## 2026-12-17 (evening): round 2 ran; only R-080 completed, steps 1-6 failed on a Windows memory error

The queue ran 10:41-16:28.
- **Steps 1-6 failed** within about 3 minutes, all with `OSError: The paging file is too small (os error 1455)` while memory-mapping model weights. Only the two Qwen2.5 question-27 cells finished.
  - The machine has no paging file: the commit limit equals its 128 GB of RAM, and automatic management is off. A short spike in committed memory while one model unloaded and the next loaded is the likely cause.
  - From 10:45 on, loads worked, so steps 7-8 (R-080) ran normally.
- **R-080 result** (see RESULTS_LOG): reencode beats right_aligned on Qwen3-8B K = 4 (+9.0, p = 0.0001) and is equivalent to text (+0.7, 90% CI [-2.7, +4.0]). Outputs checked, replay gate held.
- **Still to run:** R-077, R-078 and R-079 (steps 1-6, about 6.6 h). The cross-model Holm in R-080 waits for R-077.
- **Cause found (Windows event log, Resource-Exhaustion-Detector 2004):** at 10:42 `Dell.TechHub.Diagnostics.SubAgent.exe` (Dell SupportAssist) held 72-81 GB of virtual memory; our python held 20-30 GB. One-off; the 3-5 Dec events were our own jobs.
- **Fix (no admin needed; worktree commit 9f990a3):** `run_followups2.ps1` waits for at least 40 GB of free commit before each job and retries a job that dies on os error 1455 (up to 5 times, 5 min apart; run_matrix resumes per question). A paging file would be the better fix but the user has no admin rights. Rerun with `-StopAfter 6`.
- **Next-experiment review (same evening):** the content-matched fan-in control (`fanin_text_ids`) has only run at K = 2 (Qwen2.5, n = 100). Whether the K = 3/4 loss is specific to KV relay or shared by the same tokens as text is untested; proposed as the next cell. Fan-in "fixes" are deprioritised: Wave A's keep-10/20/30% pruning did not help, and reencode equals the text arm's cost.

---

## 2026-12-17 (later): round 2 pre-registered (R-077 to R-079), a loader bug found, queue built

Three findings while designing the next experiments. (1) From the logs: merge_reencode encodes exactly the text arm's fresh tokens plus the caches, so its K = 4 "fix" is the text route with caches attached; R-075 updated. (2) A real bug: for questions with fewer children than K (question 27 at K = 3/4; 239, 276, 466 in Wave A), every replaying merge arm took the real aggregator's record as an extra child. Fixed in `saved_child_records`; the affected rows are rerun (R-079). (3) Saved children can be imported across worktrees, which makes the n = 300 reencode replication (questions 100-399, Wave A's children) and Mistral K = 3/4 reencode cheap replay cells. Queued in `run_followups2.ps1` (about 6.5 h): question-27 reruns first, then R-077 (reencode replication; primaries: beats right_aligned, equivalent to text), then R-078 (KIVI value fixes: V per token, and 4-bit K + int8 V; primary: k4v8 equivalent to bf16 on Qwen3-8B). `qid_range` ported from acl-next. CPU suite 2193 passed; queue dry run clean. Not launched. Not built: a Qwen3-8B K = 4 n = 300 cell (needs new children, about 5 h) and the Modal 14B/Llama runs (need model keys and money).

---

## 2026-12-17: follow-up queue finished (R-074 to R-076); Wave A step 7 finished

All 8 follow-up steps ran and passed verification (started 15 Dec 07:52, ended 14:29). Results: R-074 the K=4 shortfall against text persists with the child cap at 512 (not a cap artefact); R-075 `merge_reencode` beats right_aligned at K=4 on Qwen2.5 (+12 pp, p=0.017, the pre-registered primary, which I had put at 40%) and is near text on all four cells, but it is not free (extra tokens, not measured here); R-076 int8 is free and the 4-bit KIVI cost on Qwen3-8B is in the values, not the keys (I predicted keys; wrong). Wave A step 7 attention entropy is logged as descriptive only. Nothing is running on the GPU now. Next candidates: reencode at n=300 plus token cost and Mistral; a better V quantizer for KIVI; Modal 14B and Llama (not yet set up); MMLU-Pro status not checked.

---

## 2026-12-14 (late): three follow-up experiments pre-registered (R-071 to R-073) and queued

Motivated by R-070 and by a gap found while reading R-058: the K = 3/4 children are capped at 128 tokens on Qwen3-8B and Mistral, and `merge_reencode` was never run beyond K = 2. R-071: K = 4 with a 512-token cap (Qwen3-8B, Mistral). R-072: `merge_reencode` at K = 3/4 (Qwen2.5, Qwen3-8B). R-073: int8 and keys-only / values-only 4-bit ablation of the KIVI cost on Qwen3-8B. Code on `exp/acl-main-upgrades` (new arms, cells, `run_followups.ps1`, `analyze_followups.py`, `verify_followups.py`, `tests/test_followup_arms.py`); CPU suite 2169 passed, queue dry run clean. About 11 GPU hours; the replay cells run first and the smoke gate guards only the two 512-token cells. Not launched yet. Qwen3-14B on Modal was left out (needs a model key, frozen settings and a pre-registration first).

## 2026-12-14: KIVI x fan-in finished and logged (R-070); MMLU-Pro Qwen3-8B running

KIVI result: Qwen2.5 preserved (+1.0 pp, equivalent), Qwen3-8B costs 5.0 pp (p = 0.0237, Holm 0.0474, marginal). Order invariance commutes on both. The right_aligned gain over concat survives quantization on both models (+14.0 and +6.7 pp). Wording for the paper: report the split, not "KIVI is free". The Qwen3-8B hit-limit rate of 107/300 is shared by all arms (same saved children) and was not examined further. MMLU-Pro Qwen3-8B chain (`b1_mmlupro_qwen3_8b_n300`) is on the GPU now; nothing from it has been read.

## 2026-12-13: Wave C GSM8K half finished and logged (R-069); KIVI running; MMLU-Pro queued behind it

- **Held (pre-registered):** real vs real@text equivalent within ±5 on GSM8K, both models (Qwen2.5 91.3 vs 91.3, 298/300 identical outcomes; Qwen3-8B 93.0 vs 93.0, 300/300). Ceiling caveat applies (both above 90%). Masked10 beats zeroed10 on Qwen2.5 (+33 pp, p = 1e-07); Qwen3-8B zeroed10 about masked10 (82 vs 81).
- **Wrong cache:** 25.4% (Qwen2.5) and 32.4% (Qwen3-8B), about the no-cache level (`none` 31 / 29 in the zero-key cells). Donor-copy check: 2.0-3.2% of incorrect answers equal a donor's gold against 1.0% chance, so the floor is the receiver answering from the question, not copying. Donor match 295/300 and 299/300.
- **Wording decision (mine, flagged to the user):** the user's summary said masking "eliminates" zero-key damage and that the remaining 13-18 pp gap is "genuine content loss from dropping 10% of math tokens". The log says masking restores 33 of the 51 points lost on Qwen2.5, and that the content-loss reading is plausible but untested (no arm separates it from other mask effects; the zeroed slots are the last 10% of the cache at each hop, not specifically math tokens).
- **Queue state:** KIVI (R-067) running since 11:38 on 13 Dec (PID 14900); MMLU-Pro half of Wave C queued behind it with `-StartAt 6 -WaitForPid 14900` (PID 35744). Partial KIVI arms not read.
- **Not logged to a Doc yet for MMLU-Pro or KIVI:** nothing to log until those finish.

---

## 2026-12-12: Wave A closed out (R-068); KIVI x fan-in committed (R-067); GSM8K half of Wave C running

- **Wave A result:** the primary hypothesis failed. Pruning each child's cache by 20% (p chosen by stage 1: 20%, a 33/33 tie broken to the smaller p) moves right_aligned at K = 4 by +1.0 pp [-2.3, +4.3], p = 0.69 (Qwen2.5, n = 300). Specificity vs random pruning was +4.0, p = 0.058. Pruned concat beat full concat (+5.3, Holm 0.0074) but is still about 22 points below text. All KV merges stay about 19 points under text at K = 4.
- **Reading (mine):** this argues against context dilution as the cause of right_aligned's K = 4 drop. It does not "rule it out": one p, one selector, one model, power 0.46 for +5 pp. Pruning does help concat, so dilution may matter for that merge. RoPE position collision is still untested.
- **Decided (user):** cancel Wave A steps 5-6 (Qwen3-8B K = 4, K = 3). The entropy step (7) also not run. No further Wave A GPU work.
- **Wave C:** `b1_gsm8k_qwen25_n300` is writing (real and real@text done, 300 rows each; `wrong` at 50 rows at 07:32). GSM8K donor-pool match rate to be checked before the MMLU-Pro half is queued.
- **KIVI (R-067):** code committed on `exp/acl-main-upgrades`, pre-registration on `feat/mask-relay`; queue command uses `-WaitForPid 25236`. Not launched by me.

---

## 2026-12-11: duplicate R-057 to R-063 removed; backups checked; Wave A pre-registered (R-064)

- Two sessions logged batches 2 and 3 at the same time. The second set (commit 295a966) is removed; the first (18f0920) is the record. The numbers agreed.
- Backups checked by hash: batch 3, 52 of 52 files match; batch 2, the one unmatched file was being written by the running confirm run.
- Wave A (prune children before the fan-in merge, K = 4) pre-registered as R-064; built on `exp/acl-next` (commit 4887a13, CPU suite 2205 passed, queue dry run clean). Not yet run on GPU.

---

## 2026-12-11: batches 2 and 3 finished and logged (R-057 to R-063); confirmatory run started

- **Held:** the drop of right_aligned from K=2 to K=4 is on all three models (R-058, R-061); relay timings are now valid, 4.5x to 26x per receiver from 1k to 8k tokens (R-059); meankey takes about 1% of attention (R-063).
- **Did not hold, pre-registered:** top-10% context over answer-only on Mistral, Qwen3-8B (R-057) and 2Wiki (R-062); right_aligned over concat on 2Wiki fan-in (R-060), where a post-hoc split shows the gain sits in questions whose evidence is only in the first child.
- **Decided (user):** test top-10% again as a clean confirmatory run on fresh questions 100-299 rather than topping up n (R-055); running on the 4090 since 08:54. Llama-3.1-8B and Qwen2.5-14B go to Modal with untuned, fixed settings (R-056).
- **Code:** exp/acl-batch3 merged into exp/acl-main-upgrades; fan-in now shifts llama3-RoPE keys with the model's own frequencies.

---

## 2026-12-10: ACL queue finished (10/10 OK); results logged as R-042 to R-047

- **Queue:** `run_acl_queue.ps1`, smoke gate passed, steps 2-10 all OK; GPU idle afterwards.
- **Held:** right_aligned is order-invariant (R-042); trunc15 equals fill15+mask (R-046); top-10% attended context beats the whole prefix at 1/5 of the tokens (R-044).
- **Did not hold, pre-registered:** concat order effect is not significant in total accuracy (it cancels across gold-child subgroups); right_aligned > concat at K=3; sinks-only equals real; `real_context` > none on Mistral (61% of its sessions ran out of turns).
- **Found:** right_aligned falls with K (53, 40, 37) while text stays about 50, so the K=2 fan-in fix does not extend unchanged (R-043).
- **Do not cite:** relay_scaling 4k/8k text times (R-047): the text path exceeded 24 GB of VRAM, so those are spill artifacts. Needs a memory-safe rerun.

---

## 2026-12-09: ACL-main upgrades scaffolded and pre-registered (R-037 to R-040) while Step 58 runs

- **User:** build Experiments A and C, keep N5a, skip B locally; pre-register; stop with smoke-gate commands.
- **Built (worktree `LAKV_wt/acl-main-upgrades`, branch `exp/acl-main-upgrades`, CPU and unit tests only):**
  - A: order-swap arms (`merge_concat_rev`, `merge_right_aligned_rev`) on 3 models at n=300; K=3 and K=4 fan-in on Qwen2.5 at n=100.
  - C: `real_sinks_only`, `real_top10_ctx` on the delegation cell.
  - Shared paired statistics (`lakv/acl_stats.py`) and a power script.
- **Decisions:** Llama-3.1-8B and a 14B scale-up go to Modal.com, not downloaded onto C:. Harness kept free of local paths. Queue after Step 58 is not started until the user confirms.
- **Pre-registered:** R-037 (A), R-038 (C), R-039 (N5a), R-040 (trunc15 vs fill15+mask). Several comparisons are underpowered at n=100; the entries say which.

---

## 2026-12-07 (21:00): RLM block added for the 9 Dec presentation; queue reordered

- **User:** "add some tests on rlm … before the presentation on wednesday".
- **New cells (paper2-fanin):**
  - `deleg2_x4_mistral_hotpot` (real_prefix, real_bare@text; about 40 min).
  - `deleg2_qwen3_8b_hotpot` (all 7 arms; about 2.5 h). It is the QK-norm model, so the zero-fill account predicts
    zeroed ≈ none there.
  - Both dry-run clean. Qwen3 thinking is off in the root, the child and the turn marker.
- **Queue 2 new order after step 48 (Mistral delegation):**
  - R1, R2;
  - then the paper-critical runs: dose grids (3), b1 2Wiki (2, the pre-registered equivalence), Qwen3 fan-in;
  - then breadth.
  - Takes effect through `handover_queue.ps1 -WaitStep 'END 48. deleg2_mistral_hotpot'`.
- Expected: RLM results by about 01:30 on 8 Dec; paper-critical runs by about the evening of 8 Dec.

---

## 2026-12-07 (20:50): X3 (R-025) and X4 (R-026) analysed; draft updated; Mistral delegation half done

- **X3, fan-in:** both distance predictions refuted, and the pre-registered alternative ("competition") supported.
  - Both children 1,000 positions further from the aggregator: no loss (49.3 vs 48.7).
  - Shared start: −8 (p = 4e-5), growing with the children's length gap (55 vs 56 for small gaps, 31 vs 47 for large).
  - The loss is relative recency between sources. Fix rule changed to "align the ends".
  - Shared start is Parallel-Synthesis's geometry, so this is a possible explanation of why they needed training
    (hypothesis only).
- **X4, delegation:** both predictions confirmed.
  - Splicing the sub-agent's context gives 64 = text (+17 over answer-only, p = 0.0005).
  - Bare text without `[stdout]`: 61 (vs 64, ns).
  - Value error confirmed. Caveat: the fix sends about 1,000 tokens of context for a 20-token answer.
- **Mistral delegation (interim, wrong/zeroed still running):** real 34, text 42, none 17. Real vs none p = 0.005; real vs
  text −8, p = 0.13. Same direction as Qwen2.5.
- **Draft updated:** §6, §7, §8 rule 2 ("align the ends"), abstract, intro.
- Possible follow-up: X4 on Mistral (real_prefix, about 30 min), so the value-error fix is on 2 models.

---

## 2026-12-07 (16:50): X2 analysed (R-024): pre-registered thresholds refuted (6/8), mechanism and logit predictor hold on 15/15

- **Misses:** Falcon3-7B (no QK-norm) at 1.43x (needed > 1.5); OLMoE-1B-7B (QK-norm) at 1.33x (needed < 1.0).
- **What held:**
  - The layer-0 identity is exact on all 15 models.
  - The intact-logit prediction tracks the measured zero attention: ρ = 0.989 (15 models), 0.929 (8 new).
  - The groups separate perfectly at about 1.4x (post hoc, p = 0.0003).
- **Decision for the paper:**
  - Drop "QK-norm models ignore zeros".
  - Claim "zero-fill damage is predictable from the intact model's logits; QK-norm is strongly associated with low
    capture".
  - State the pre-registered failure in §5 (done in the draft, the abstract and the intro).
- All 8 models were deleted from the HF cache as planned; 46.9 GB free.
- **Next in the queue:** X3 (fan-in, step 45) started at 16:47.

---

## 2026-12-07 (15:20): X1 analysed (R-023); paper draft v2 started (`docs/latex/v2/`)

- **X1 passed both pre-registered checks.**
  - The layer-0 prediction from intact logits equals the zeroed-run measurement (≤ 6e-4) on 7/7 models.
  - The predicted capture, and the share of heads where zeros win, rank the models exactly by measured effect.
- **Corrected within the hour:** the mean margin log Z − log m is not a valid summary (Qwen2.5-3B: +7.3 mean, yet 34% of
  heads lost). Report the share of heads.
- **Dropped:** "zeros act as replacement sinks per head" (correlation −0.13 to 0.42, no consistent sign).
- **Draft v2:** a new folder with `main.tex`, ten section files and an extended bib (new entries marked UNVERIFIED where
  authors are unchecked).
  - Written: setup, related work, §4 relay vs text, §5 zero-fill (with X1), §6 fan-in, §7 delegation, §8 protocol,
    limitations, abstract and intro skeleton, appendix plan.
  - Pending numbers are marked `\pending{}`. No LaTeX on this machine; compile on Overleaf.
- X2 is running (steps 21–44, about 1.5–2 h).

---

## 2026-12-07 (15:10): handover done; KVComm code checked; Cheng et al. Table 1 (summary only)

- **Handover (`scripts/handover_queue.ps1`).**
  - The MuSiQue check finished at 15:03: real 11/50, real@text 8/50, none 3/50. Real vs none 10/2, p = 0.039; real vs
    text 3/0, p = 0.25.
  - The old queue had started `c1_dose_qwen25` (model loading, no rows written). It was stopped and runs later.
  - New watchdog `watchdog_20261207_1506.log`, queue `queue2_20261207_1506`, 50 steps left, starting with X1.
- **KVComm (2510.03346, github.com/Zephyroam/KVComm, read not run): it does NOT zero-fill.**
  - `models.py::prepare_key_cache` keeps the full cache for shared layers and only the first token (the attention sink)
    for the others.
  - `forward_shift_back_llama` gives the short layers their own causal mask and positions.
  - So there is no KVComm intervention for "mask, don't zero".
  - Framing consequence: zero-filling is common as an audit **control** (Cheng et al., 2605.30574, our own first paper,
    interpretability), not inside careful relay methods. Sell the result as a correction to how KV sharing is audited.
- **Cheng et al. Table 1 (calibrated regime; read through a model summary, PDF not parsed).**
  - Zero arm (correct of 500, three seeds): Qwen3-4B 20/17/18, 8B 8/11/8, 14B 47/43/50; Mistral-Nemo-12B 0/0/0;
    phi-4 0/0/0.
  - Natural regime: Qwen3 zero ≈ no-relay (e.g. 4B GSM8K 92.0 vs 92.4); Nemo zero 0–2%.
  - Consistent with our account: QK-norm zeroed ≈ absent; no QK-norm collapses.
  - **Verify against the PDF before citing.**

---

## 2026-12-07 (15:00): MuSiQue check (n=50, Qwen2.5), raw answers read (none arm added at 15:10 above)

- **The pipeline is correct:**
  - The gold answer string is in the Reasoner's passages on 50/50 questions.
  - Aliases score correctly (qid 0 "18th century", qid 9 "MediaNews Group").
  - 1 limit hit, no garbage, no empty answers.
- **The task is hard for a 7B model:** real 22% EM / 25.6 F1; text 16% / 25.2.
  - The bottleneck is the Reasoner: it states the gold answer on only 16/50 questions (Verifier 14, final 11).
  - 40% of real-arm answers are refusals ("Not specified").
  - Of the 5 questions lost after the Reasoner, about 3 are format: "3rd" for "third-largest", "theoretical physics" for
    "physic", "early 1980s" for "1981".
- **Consequence for the full cell (`chain_qwen25_musique`, n=300):** fine for real vs none if none is near floor; real vs
  text will be underpowered at this accuracy. Keep it as a harder-dataset robustness check, report F1 alongside EM, and do
  not expect a cache-text difference.

---

## 2026-12-07 (night, later): X1–X4 built and queued (user: "make the additions of these experiments in the queue")

- **X1:** `attention_mass.py --logits` captures pre-softmax logits (wraps `F.softmax` during the eager forward) and
  records per head log Z, log Z_kept, the predicted zero capture and slot-0 (sink) mass. A CPU test confirms that the
  layer-0 prediction from the intact run equals the zeroed run's measured mass.
- **X2:** 8 open models (4 without QK-norm, 4 with, status read from the transformers source). Each is deleted from the
  HF cache after its runs (`scripts/hf_cache_delete.py`, allowlist only), because disk is 43 GB free.
- **X3:** merge strategies `left_aligned` (shared start, Parallel-Synthesis geometry) and `right_gap` (500 / 1000), cell
  `p2_fanin_x3_qwen25_n300`. Fan-in attention probe `scripts/fanin_attention.py` (paper2-fanin).
- **X4:** delegation arms `real_prefix` and `real_bare@text`, cell `deleg2_x4_qwen25_hotpot`; plus `deleg2_mistral_hotpot`.
- Predictions pre-registered in RESULTS_LOG R-022 before any run.
- The queue needs one restart to pick up the new steps (the running pass keeps its old list).

---

## 2026-12-07 (night): thesis test, `docs/plans/THESIS_DECISION_DEC7.md`

- **Prefix consistency is refuted by our own data.** Right-aligned (duplicate positions) and logit bias +1/+2 both fix
  the fan-in loss while making the cache less like any computable prefix (R-013). Do not use it as the thesis.
- **Recommended instead:** an allocation vs value decomposition of relay error.
  - Zero-fill and fan-in are allocation errors, fixable at the softmax.
  - Delegation is probably a value error, which needs context or recomputation (untested; X4).
- **Zero-fill closed form.** `zero_kv` zeroes K and V, so a zeroed head's output = masked output × Z/(Z+m).
  - The algebra is known (softmax-off-by-one, `add_zero_attn`).
  - New: the per-head log Z measurement, the QK-norm split, and the reconciliation of 2605.30574 (zeroing collapses
    Qwen3: information loss, not damping) and of Cheng et al.'s Nemo / phi-4 split.
- **Literature read today:**
  - Parallel-Synthesis uses a shared *start* position and needs training. Shared-end vs shared-start (X3) is our
    opportunity.
  - When Latent Agents Lie's text arm carries commitments only (our message arm); its gap is not significant
    (p = 0.14).
- Llama-3.1 attention steps failed (gated). The prospective test (X2) needs open models, pre-registered.
- **Pending the user's decision:** thesis B (decomposition) vs C (absent ≠ zero); runs X1-X5, about 9 GPU-h.

---

## 2026-12-07 (evening): critical review of the whole project (`docs/plans/CRITICAL_REVIEW_DEC7.md`)

- **Literature risks found today (snippets only, to read):**
  - Parallel-Synthesis (2606.14672) seems to already re-encode parallel caches to a shared start position, i.e. our
    fan-in fix.
  - When Latent Agents Lie (2606.28958) reports latent > text "with the same content", which conflicts with our tie
    unless their text arm drops evidence.
  - ValueDiff (2609.23314): QK-norm models have weak attention sinks, which supports our QK-norm split.
- **Proposed thesis (not yet decided by the user):** a relayed cache works when it is prefix-consistent, i.e. states the
  receiver could have computed itself. Chain = consistent = ties text. Zeros, the concatenated fan-in and the
  answer-only delegation splice are each a violation, and each fix restores consistency.
- **Proposed new experiments:**
  - E1 consistency diagnostic;
  - E2 zero keys as surrogate sinks, plus a mean-fill arm;
  - E3 delegation prefix-kept and bare-text arms;
  - E4 timing crossover with context length;
  - E6 14B AWQ.
- The current LaTeX draft is obsolete (its headline claim is withdrawn); recommended to start the rewrite this week.
- **Decisions pending:** thesis, queue insertion of E2/E3, rewrite start date.

---

## 2026-12-07 (13:00): queue 1 finished; delegation v2 (R-020) and thinking mode (R-021) logged; queue 2 started

- **Delegation v2 (row 7):** the keep rule is met. Real beats none by +26 [+15, +37], and wrong and zeroed by 30-32 points,
  so delegation stays in the paper as a third topology.
  - **New problem:** text beats the cache by 17 EM points (64 vs 47, p = 2e-4) and 15 F1 points. The child's output is
    identical in both arms, so the root reads the same answer worse from the cache.
  - Half the cache-only errors are shortened spans; 8 contradict the child (yes→no, 1999→1993).
  - The arms are not content-matched: the cache is an answer-only splice whose K/V were computed against passages the root
    never sees, with no `[stdout]` label. Likely cause: non-prefix reuse, the same family as the fan-in finding.
  - **Open decision for the user:** report as is ("delegation's answer-only splice costs 17 points vs text"), or build
    a content-matched text arm / a full-prefix splice to say which factor causes it (about 1 h GPU each at n=100).
- **Thinking mode (row 5d):** the relay gap is +39 with thinking vs +44 without, on the same 100 questions. Real accuracy is
  67 in both. Closes the "non-thinking only" reviewer point; budget (2048 vs 128) is confounded with thinking.
- **Queue logs:** every queue 1 step had exit code 0. The "FAILED (exit code …)" labels came from console output captured
  into the exit-code value in the old `run_queue.ps1`. `run_queue2.ps1` already pipes through `Out-Host` and logs `OK`
  correctly (step 1 confirmed).
- **Queue 2:** the watchdog (started 11:36) saw queue 1 end at 13:06 and started pass 1 with 30 steps. M1 (steps 1-3)
  finished by 13:12. Real content in the damaged slots gets 0.13-0.14 attention on all three models. Zeroed gets 4.4x that
  on Mistral and 3.6x on Qwen2.5, but 0.11x on Qwen3-8B. The R-017 baseline gap is closed (R-017 update).

---

## 2026-12-07 (late morning): attention mass (R-017), controlled timing (R-018), Mistral fan-in final (R-016)

- **Attention mass:** zero keys take 0.59 (Mistral), 0.48 (Qwen2.5) and 0.016 (Qwen3-8B) of the receiver's attention while
  being 19% of the keys. Masking makes it 0. The order matches the zero-fill accuracy cost (+27 / +19 / -2, R-007).
  Contribution 2 now has a mechanism.
  - Gap: no undamaged baseline on the same slots yet.
  - QK-norm is still only a hypothesis. Qwen3-4B and Llama-3.1 would test it.
- **Timing:**
  - Cache vs content-matched text: about 1 s faster (median), about 20x less receiver prefill, the same answers on 48-50
    of 50 questions.
  - Cache vs message-style text: about 0.7 s *slower* (median).
  - The b1 arm has an unexplained slow path on long inputs (up to 44-60 s for one hop). It inflates the mean gap, so only
    medians are citable until it is profiled.
  - `timing_control.py` summary bug: the per-arm block is overwritten.
- **Mistral fan-in, final:**
  - Real 28.7, text 30.7: no gap.
  - Right-aligned 34.0 (+5.3, Holm 0.059).
  - No harm (rule met); the gain is suggestive.
- **Decision:** the paper claims the cache is cheaper than *the same content* as text, not cheaper than any text relay.
- Loophole review done. The full experiment list with priorities, reviewer mapping and GPU order is in
  `docs/plans/EXPERIMENT_LIST_DEC7.md` (P0 about 70 GPU-h, P1 about 25 GPU-h).
- Found while writing it: the C1 dose and C2 graded-need grids already exist (`configs/grids/`) but have never been run.
  MuSiQue is already in the HF cache. The wrong arm's missing donors are enriched for the longest caches (corrected in
  R-019: not "always the longest").

---

## 2026-12-07 (afternoon): CPU work for the experiment list done (R-019)

Built, all in `LAKV_wt\matrix-runner`, uncommitted, with tests:
- `attention_mass.py --condition intact`: the baseline for M1.
- `timing_control.py`:
  - logs generated tokens per agent (via a new `gen_tokens` field in `condition_runner.agent_entries`);
  - the summary bug is fixed (`arms_run`).
- `scripts/profile_slow_hop.py` for E1: forward-call counter, torch profiler, deterministic mode on/off.
- MuSiQue:
  - `run.py load_musique` and `musique_items`. The order is shuffled once with a fixed seed: the raw split is sorted by hop
    count, so the first 300 would be all 2-hop. The test split is 148 / 101 / 51 for 2 / 3 / 4 hops.
  - Scored with `answer_aliases`: `score_sample` takes aliases, and HotpotQA and 2Wiki are unchanged.
  - Wired into the prompts, `DATASET_NAMES`, `SPLITS` and `POOL_SIZE`.
- New cells:
  - `musique_check_qwen25`, `chain_qwen25_musique`, `chain_mistral_musique`;
  - `b1_mistral_2wiki`, `b1_qwen3_8b_2wiki`;
  - `tplb_qwen25_hotpot`, `tplc_mistral_hotpot`. Qwen2.5's frozen template is already c, so its robustness cell uses b;
  - `gsm8k_mistral` and `gsm8k_qwen3_8b` at 512 tokens;
  - grids `c1_dose_mistral` and `c1_dose_qwen3_8b`;
  - `p2_fanin_merge_qwen3_8b_n300` in paper2-fanin, with the Qwen3-8B frozen settings copied there.
- `scripts/paper_analyses.py` (A1-A6) → R-019.

**Decision (A2):** the equivalence margin is ±5 points on a 90% CI. It was set after the four existing content-matched cells
were known; it is pre-registered for the D4 cells.

**What R-019 changes:**
- The efficiency claim is now a Pareto claim.
- Qwen3 treats a zeroed cache as no cache (200 / 300 identical answers).
- The fan-in loss is partly abstention.

**Queue 2 and watchdog:**
- `scripts/run_queue2.ps1` has 30 steps (EXPERIMENT_LIST_DEC7 P0/P1, about 85 GPU-h).
- `scripts/queue_watchdog.ps1`:
  - waits for queue 1 to exit;
  - runs queue 2 up to 3 passes, rerunning failed or unfinished steps;
  - kills a step only when its console log has been silent for 180 min and the GPU was under 10% at 3 checks;
  - logs to `LAKV_backup\watchdog_<stamp>.log`.
- Both scripts pass their dry runs.

**Still CPU-blocked (needs a build first):**
- F1 (fan-in attention probe);
- F2 (3 children);
- F4 (fan-in 2Wiki loader);
- S2 (train-split donor pool);
- X2 (per-layer damage).

---

## 2026-12-07 (morning): queue results in: fan-in confirmed at n=300 (R-016), Qwen3-8B content-matched control (R-015)

- **Fan-in, Qwen2.5, n=300:** right-aligned 48.7 vs real 35.3 (Holm p=2.8e-07, +13.3 [+8.3, +18.0]). Equal to text (48.7).
  Re-encoding (49.0) adds nothing. The pre-registered primary passed. Contribution 3 stays in.
- **Fan-in, Mistral, n=300 (interim):** right-aligned 34.0 vs real 28.7 (+5.3, p=0.029 unadjusted, Holm 0.059). The no-harm
  rule is met. Text arm still running; redo the entry when it ends.
- **b1_qwen3_8b:** content-matched text 60.0 vs cache 60.7 (3 / 1, p=0.63). The +6.7 over message-style text (54.0) is
  gone, as on Qwen2.5 and Mistral. Contribution 1 now covers three models.
- **Queue bug (found, fixed):** the queue log printed `FAILED` for steps 4 and 5 although every arm had 300/300 rows and the
  exit code was 0. `Invoke-Step` returned the console lines together with the exit code, so the caller compared an array.
  Fixed with `Out-Host` and an int cast (matrix-runner, not committed). It only affects the label, not what runs; the
  running queue still has the old code in memory, so steps 6 onward will also say FAILED. Check the qid line instead.
- Next in the queue: Mistral fan-in text arm, then attention mass, timing, thinking mode, delegation v2.

---

## 2026-12-06 (late night): 512-token controls analysed (R-014)

- The budget control for Mistral and Qwen3-8B is done. With 512 tokens nobody hits the limit, and real and text land
  within 4 points of each other (53 vs 49, 66 vs 62; neither significant). The cache result does not depend on
  the 128-token cut.
- Text gains a little from the larger budget; real does not move.
- Mistral wrong-vs-none at 512 finished (wrong 100/100): 22.1 vs 22.1, 4/4, p=1.0 on 95 pairs, the same as at 128.
  The older protocol's gap does not come back, so the cause is the protocol, not the token budget (closes R-012).
- **Decision still open:** run the remaining tier-1 cells at 128 or 512.
- Note: the new `run_queue.ps1` has not started; the cells are being run by hand from the earlier list.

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

### 7 Dec 2026, 22:35 - Mistral delegation landed (R-027); poster updated

- Step 48 finished OK at 21:52; the handover started the new watchdog at 21:53 and R1 (`deleg2_x4_mistral_hotpot`) is running.
- R-027: Mistral delegation v2 matches Qwen's shape: cache 34 > none 17 / wrong 14 / zeroed 20 (all p <= 0.02), text 42 (-8, p = 0.13, ns). Raw generations not yet read.
- Poster (`docs/poster/`) refreshed with X1-X4: 15-model zero-capture figure (ratio bars + predicted-vs-measured scatter), fan-in with starts/ends-aligned arms, delegation with the context arm, the two-failure-types / three-rules box, and pre-registration noted. Removed stale items (Llama QK-norm test, "fix the delegation splice", 2.3-4.4x). PDF re-rendered, 1 A3 page.
- 22:40: R1 landed (R-028): Mistral real_prefix 43 vs text 42 (p = 1.0), vs answer-only 34 (+9, p = 0.012). The value-error account replicates on a second model. Poster delegation caption updated. R2 (Qwen3-8B delegation, 7 arms) started 22:35.

### 8 Dec 2026, morning - R2 (Qwen3 delegation) and C1 dose (Qwen2.5) analysed

- R-029: Qwen3 delegation. Cache 64 vs none 19 (+45). Context splice 69 = bare text 69. Zeroed 18 = none 19. The `[stdout]` text arm (2%, 98/100 turn-limit) is a format failure: Qwen3 closes the open code fence with an empty block and loops on `[stdout]`. It is excluded, and real_bare@text is used as the text comparison on Qwen3. Decision: in the paper, report the text arm per model and footnote this failure; consider making real_bare@text the main text arm for delegation, since it works on all three models (Qwen2.5 61, Mistral 42, Qwen3 69).
- R-030: C1 dose, Qwen2.5. Zeroed 57/34/17/11/5 vs masked 57/62/55/50/36 at 0/5/10/20/40%. 10% zeroed is at the no-cache level; masking costs nothing up to 20%. This is the first accuracy evidence that the zero-fill penalty is an allocation error, not information loss. Raw output checked (zeroed 40%: 39/100 garbage; masked: fluent).
- Queue: step 52 (c1_dose_mistral) running since 06:22; then c1_dose_qwen3_8b, which is the QK-norm prediction test (expect zeroed ≈ masked).

### 8 Dec 2026, midday - queue hang; new experiments from the walkthrough

- Queue hung after step 52 (Mistral dose, results complete at 09:08; R-031). handover -> watchdog -> run_queue2 all share one console; no log line from any of them since 06:51 (queue) / 21:53 (watchdog), GPU idle, no python process. Most likely cause: the console was put in QuickEdit "Select" mode, which blocks every write to it (the watchdog's own hang check also writes to that console, so it could not fire). User asked to press Esc or restart the watchdog; recommend disabling QuickEdit in that window.
- Added experiment list section 8 (N1-N7): 3-4-child fan-in (and whether end-aligned cache beats concatenated text there), long-relay timing curve, alternative fills (mean, sink copy, anti-key, renormalisation) predicted first on CPU, adaptive fan-in alignment, the X4 confound control (prefix without the answer), cheaper delegation repairs, and the predictor-to-accuracy link.
- Flagged a confound in R-026 / R-028 / R-029: real_prefix gives the root the gold passages, so "context fixes the value error" is not separated from "the root now has the evidence". N5a must run before that claim is final.

### 8 Dec 2026, afternoon - queue restarted; CPU checks; literature check of the prediction

- Queue restarted by the user at 12:07 (new watchdog, `queue2_20261208_1207`); step 53 (c1_dose_qwen3_8b) running. The old frozen run_queue2 (PID 44072, no children) was stopped to avoid a duplicate step 53.
- **CPU check 1 (synthetic, one head, d = 64):**
  - o_zeroed = Z/(Z+m) * o_masked holds to 1.6e-7.
  - Renormalising the zeroed output by (Z+m)/Z equals masking to 1.8e-7.
  - An anti-key fill drives capture from 0.098 (logit 0) to 0.0006 (logit -5).
- **CPU check 2 (sink-copy fill, existing intact-logit runs, 15 models, n = 20, last receiver token):**
  - Each copy's logit is s0 = log(mass_slot0) + log Z_all, so the predicted capture is sigmoid(log m + s0 - log Z_kept).
  - Predicted sink-copy capture is far above zero-fill on 14/15 models, for example Qwen3-8B 0.857 vs 0.014 and Mistral 0.955 vs 0.647.
  - Exception: Qwen2.5-7B 0.011, whose slot-0 mass is tiny. Qwen has no BOS, so its sink may sit elsewhere; not investigated.
  - Conclusion: copying the sink is not a safe fill. Dropped from N3.
- **CPU check 3 (dose-curve raw outputs):**
  - Mistral zeroed 10-40% fails by rambling and repetition ("The Hork-Bajir Hork-Bajir the Hork-Bajir"; 55-66/100 answers over 100 chars), not by non-ASCII junk like Qwen2.5.
  - Exact match overstates Mistral's 10% collapse: EM 5 but gold contained in 30/100 (masked: 49 / 60). At 20%: EM 0, contained 10, F1 0.03 vs masked 0.48.
  - Qwen2.5 10%: EM 17, contained 25 (masked 55 / 59).
  - The zero-vs-mask gap is large on every metric. Report F1 / contained next to EM in the paper.
- **Literature check of the zero-capture prediction:**
  - The algebra is known: softmax off by one (Miller 2023), attention sinks (StreamingLLM; Gu et al. ICLR 2025), engineering reports that zero K/V rows dilute the softmax (NVIDIA kvpress PR #296 and others).
  - Zero ablation is known to be off-distribution in interpretability (Heimersheim & Nanda 2404.15255; Li & Janson 2409.09951).
  - No paper found that predicts per-head zero capture from an intact run, or that tests it against accuracy.
  - Cheng et al. (2608.04893) keep zeroed slots in the normalisation and read the arm as content removal (per the search summary; verify against the PDF). 2606.13594 uses zeroing of non-selected KV groups as a baseline.
  - Paper change: a "What is known and what is new" paragraph in `05_zero_fill.tex` that claims only the predictive use, its validation and its consequence for audits.
  - Added bib entries li2024optimalablation and densecomm2026 (the latter UNVERIFIED).
- 8 Dec: poster updated. The dose curve (R-030/R-031) replaces the causal-audit chart, the takeaway is now '10% zeros = no cache'. One A3 page.
- 8 Dec, afternoon: poster readability pass, following the user's 10-point brief. One masking claim (28-39 points, Qwen2.5); plain wording; 'This phase' line under the title; headline in Results; three rule boxes; chart text at least 8 pt (15-model chart split into two panels with predicted dots); QR code to the GitHub repo and references (KVCOMM, DroidSpeak NSDI 2026, KIVI). Exported as PDF and 300 dpi PNG.
- 8 Dec, later: removed the QR/references footer at the user's request. Replaced the hand-drawn SVG architecture diagrams with figures redrawn in the report's figure style (docs/poster/make_arch.py: arch_relay, arch_slots, arch_layouts). The report's own fig1_overview/fig2_topologies were NOT reused: they show the October design (receivers see passages, old numbers) and would contradict the current results.

### 8 Dec 2026, 16:00 (automatic check) - Qwen3 dose curve landed (R-032): the QK-norm prediction holds

- Zeroed = masked at every dose on Qwen3-8B: 61/61, 58/57, 53/53, 43/43. At most 1 discordant question, all p = 1, and 88-96/100 identical predictions.
- With Qwen2.5 (R-030) and Mistral (R-031), the three dose curves order exactly as the logit probe predicted (zeros win 73% / 53% / 0% of heads; gap at 10% 44 / 38 / -1 points).
- This is the accuracy-level test of the zero-fill account, and it passed. The poster dose chart and the 05_zero_fill.tex dose paragraph now include Qwen3.
- Queue: step 54 (b1_mistral_2wiki) started 15:43; GPU at 100%.

### 8 Dec 2026, 19:40 - N2/N3/N5a/N8/N9 built, tested and queued (steps 66-76)

- N3 anti-key fill: `scripts/attention_mass.py` gets conditions antikey1/2/4 (damaged keys = -s x mean of the last 64 real
  keys before the range, values 0). 2 new unit tests (33/33 in the file). CPU real-model test on Qwen2.5-0.5B (same
  family as Qwen2.5-7B, zeros win there) running: intact / zeroed / antikey1 / antikey4 / masked, n = 4, 20% damaged.
  Queue steps 68-71: the same probe on Qwen2.5-7B and Mistral (n = 20).
- N2 + N8: new `scripts/relay_scaling.py`. One QuALITY article cut to L = 1k-8k tokens; the sender prefills once; one
  receiver turn timed via the cache vs via the same L tokens as text (interleaved, CUDA-synced, median of 3); fan-out
  table K = 1/2/4/8 computed from those times (sequential receivers, not concurrent: stated in the docstring). CPU smoke
  test on Qwen2.5-0.5B: cache and text give the same first token in 4/4 checks (the cache continuation is right); CPU
  times are not reportable. Queue steps 66-67 (Qwen2.5-7B, Mistral).
- N5a: delegation arm `real_context` (paper2-fanin): splice the sub-LM's prompt region (instructions, gold passages,
  query) without its answer. Tells whether the passages, not the answer, carry real_prefix's gain (the confound in
  R-026). 2 new tests; 71/71 delegation tests pass. Cells deleg2_n5a_{qwen25,mistral,qwen3_8b}_hotpot (n = 100, same
  questions as R-020/R-027/R-029), queue steps 72-74.
- N9: cells n9_longctx_qwen25 (real, none, message text) and n9_b1_longctx_qwen25 (same-content text), n = 100,
  QuALITY. No wrong arm (donor pools infeasible on 24 GB, longctx pilot). Queue steps 75-76.
- Not built yet: N5d's passages-only, context-free-answer and self-contained-answer arms (each needs a different
  sub-LM generation, not just a different splice); N5b repairs; N1 cells. The new steps run after step 65, so a
  handover restart is needed to run them earlier.

### 8 Dec 2026, 22:15 - N3 anti-key fill, CPU real-model test (Qwen2.5-0.5B, n = 4, 20% damaged): the hypothesis is rejected

- Mean attention on the damaged slots (24 layers x 14 heads): intact 0.147, zeroed 0.519, masked 0.000, antikey1 (key = -1 x mean of the
  last 64 real keys, value 0) **0.698**, antikey4 **0.745**. The anti-key fill takes MORE attention than zeros: more in 250 of 336
  heads, less in none. In layers 5-21 it takes up to all of it (1.0).
- Reading: queries do not point where the average real key points. Most real keys score LOW for a given query (softmax needs that
  so the few relevant keys win), so the negated mean key scores HIGH. The premise of an anti-key ("score below 0") was wrong.
- Caveats: 0.5B model, 4 questions, attention mass only (no accuracy), one window size (64), one fill rule.
- Follow-up running: `meankey` (key = +mean of nearby real keys, value 0), predicted to take about what a typical real key takes
  (0.15), well below zeros. Queue steps 68-71 (antikey on the 7B models) are now low value; keep or replace with meankey once this lands.
- Renormalising was not run as an experiment: it equals masking by algebra (zero slots scale each head's output by Z/(Z+m); dividing
  by that factor at every layer reproduces the masked forward pass). At layer 0, the only layer with identical inputs in both runs,
  zeros take 0.0 attention on this model, so a layer-0 check is vacuous. Eq. 1 stays verified on the toy model only.

### 8 Dec 2026, 22:50 - meankey fill nearly matches masking (CPU, Qwen2.5-0.5B, n = 4); queue steps 68-71 changed

- Follow-up to the rejected anti-key fill. `meankey` = key set to +mean of the 64 real keys before the damaged range, values 0.
  Mean attention on the damaged 20% of the cache: **meankey 0.009**, intact 0.147, zeroed 0.519, masked 0.000, antikey1 0.698.
  Meankey takes less than zeros in 234 of 336 heads and more in 38. By layer it is 0.00-0.03 everywhere.
- Prediction was about 0.15 (a typical real key). It came out about 15x lower: the average of 64 keys is a short vector, so it
  scores low for almost every query. Since the values are 0, the output is about masked (damping factor about 1 - 0.009).
- So a cache with no attention mask support could be made to behave like a masked one by filling with a mean key. This is
  attention mass only on a 0.5B model with 4 questions; no accuracy yet. It needs a `meankey` corruption operator in
  `lakv/cache_corruption.py` (so a dose cell can run), not built.
- `run_queue2.ps1`: the four antikey steps (68-71) are replaced by one `meankey` mass step per 7B model (Qwen2.5, Mistral). Takes
  effect when the queue process restarts; the running instance still has the old list. Later step numbers shift down by 2.

### 8 Dec 2026, 22:55 (automatic check) - step 54 b1_mistral_2wiki landed (R-033): the pre-registered equivalence passes

- Cache 39.3 vs same-content text 39.7 on Mistral 2Wiki (n = 300): 1 vs 2 discordant, p = 1.0; TOST (+/-5 points, fixed 7 Dec before the
  run) EM diff -0.3 [-1.0, +0.3], F1 -0.2 [-0.8, +0.5]; equivalent on every metric. Wrong cache 18.9 vs wrong text 18.6 (p = 1.0).
  Receiver prefill 166 vs 3,021 tokens (18x).
- Raw outputs checked: no junk, Finalizer never at the 128-token cap (Reasoner/Verifier at it on 131/113 of 300, as on HotpotQA).
- Paper: Mistral 2Wiki row filled in `tab:equiv`; the Qwen3-8B 2Wiki row stays pending (step 55, started 21:28, running).
- Tooling note: `scripts/paper_analyses.py` crashes when any cell has arms but no `real` yet (step 55 mid-run). Worked around with a scratch
  root holding only the finished cell; fix it before the next automatic check or run it on a copy of finished cells only.
- Google Doc: row 52 added (B1 Mistral 2Wiki). Queue: step 55 running, GPU busy.

### 9 Dec 2026, 07:15 (automatic check) - step 55 b1_qwen3_8b_2wiki landed (R-034): the last content-matched cell is equivalent

- Cache 57.7 vs same-content text 57.0 on Qwen3-8B 2Wiki (n = 300): 2 vs 0 discordant, p = 0.50; TOST (+/-5) EM +0.7 [+0.0, +1.3], F1 +1.0
  [+0.3, +1.7]; equivalent. Wrong cache 24.7 vs wrong text 24.3 (p = 1.0). Receiver prefill 189 vs 2,854 tokens (15x).
- All six content-matched cells now pass the pre-registered equivalence.
- Odd detail logged, not chased: wrong arms show limit hits only for agent 0 in the per-agent flags.
- Paper: Qwen3-8B 2Wiki row filled in `tab:equiv`. Google Doc: row added.
- Queue: step 56 (p2_fanin_merge_qwen3_8b_n300) started 04:27, GPU 100%.

### 9 Dec 2026, 10:15 (automatic check) - step 56 p2_fanin_merge_qwen3_8b_n300 landed (R-035): the fan-in loss repeats on Qwen3-8B

- Concat 46.3 vs right-aligned 58.0 (45 vs 10 discordant, p = 2e-6, +11.7 [+7.0, +16.3]); right-aligned vs text 56.3: +1.7, p = 0.56;
  re-encode 57.3. merge_concat equals real on 300 of 300.
- Raw answers clean (no junk). Agents 0 and 1 hit the 128-token cap on 61 and 63 of 300; the result holds with hits counted wrong.
- Reading: QK-norm protects Qwen3 from zero-fill damage but not from the fan-in position loss; they are different mechanisms.
- Paper: `\pending{Qwen3-8B fan-in.}` in 06_fanin.tex filled. Google Doc: row added.
- Queue: step 57 (chain_mistral_2wiki) started 08:42, GPU busy.

### 9 Dec 2026, 16:15 (automatic check) - step 57 chain_mistral_2wiki landed (R-036)

- Real 39.3 vs none 18.0 (80 vs 16, p = 2e-11); wrong 21.4 = none (p = 0.20); message text 31.0 (real +8.3, p = 0.0022, but -1.7, p = 0.5 with
  limit hits counted wrong). Zeroed and random 0.0, junk answers (83% / 31% over 150 chars).
- Real EM equals the real arm of the b1 cell (39.3), as expected.
- Queue: step 58 (chain_qwen3_8b_2wiki) started 15:38, GPU at 100%. No paper pending item filled.
- Incident: my own script truncated RESULTS_LOG.md to 0 bytes while inserting this entry (it opened the file for writing before reading the
  new text). Restored from the editor's file history (identical copy with R-035); the diff against HEAD is additions only (R-033 to R-036).

### 9 Dec 2026, 22:20 - QUEUE STOPPED: the PC restarted twice for Windows Update (19:59 and 20:02); nothing is running

- Cause: Windows Update restarts at 19:59 (service pack) and 20:02 (OS upgrade). The queue process died with it. The last write to step 58 was 19:54.
- State of step 58 (`chain_qwen3_8b_2wiki`): real, real_text, none complete (300 each); wrong 50 of 300; zeroed and random not started. The queue skips
  finished cells and resumes partial ones, so no work is lost except the in-flight question.
- GPU idle (10%, 696 MiB) at 22:19. No queue or python process alive. I did not start anything (standing rule).
- To restart (user runs it): `powershell -ExecutionPolicy Bypass -File C:\Users\Student5\Projects\LAKV_wt\matrix-runner\scripts\queue_watchdog.ps1`
- Not yet checked: whether Windows has more updates pending (it may restart again); active hours / "pause updates" would prevent it.

## 10 Dec 2026, 04:15 - step 58 `chain_qwen3_8b_2wiki` finished (R-041)

- The queue was restarted at 22:48 on 9 Dec and finished step 58 at 02:27 (DONE, 1 step). All six arms have 300 rows.
- Result: real 57.7, message text 52.7, none 24.3, wrong 27.1, zeroed 24.7, random 0.0. Wrong = none, zeroed = none (Qwen3 is not hurt by
  zero-fill), random is the only arm below none. Full numbers and tests in R-041.
- Checked the junk: random answers are junk tokens; zeroed answers look like none. Four random rows read.
- Queue is empty now (DONE). GPU showed 79% at 04:11, so something else is using it (not this queue). I started nothing.
- Experiment Google Doc row added for this cell.

## 11 Dec 2026 - Wave C built and pre-registered (R-065): GSM8K and MMLU-Pro

- Branch `exp/acl-wave-c` (worktree `LAKV_wt\acl-wave-c`, cut from `exp/acl-next`), commit 976221c. CPU only; nothing launched. `acl-next`, `acl-main-upgrades` and the GPU were not touched while R-055 and Wave A run.
- Cells: content-matched chain on both datasets x Qwen2.5 and Qwen3-8B (n=300); zero-key check on GSM8K (n=100, intact / 10% zeroed / 10% masked); fan-in on MMLU-Pro (n=300, children split the options A-E / F-J).
- Choices I made that the request did not fix: 512 tokens for MMLU-Pro too; "C1 zero-key check" = the 10% dose of the C1 curve, with and without the mask; MMLU-Pro restricted to 10-option items and shuffled with a fixed seed.
- Found and fixed: GSM8K gold answers with commas could never score (4 of questions 0-299).
- Tests: full suite 2,276 passed and 1 failed (a test that lists every prompt set); updated, and it passes. Queue dry run clean. The smoke gate was rehearsed end to end on a tiny CPU model: structural checks pass.
- To run after Wave A (user runs it): `scripts/run_acl_wave_c.ps1 -WaitForPid <Wave A queue pid>`; about 28 h estimated, `-StopAfter 5` for the GSM8K half.

## 11 Dec 2026 - R-055 finished: not confirmed (R-066)

- Both cells finished 12:40. `real_top10_ctx` - `real`: Qwen3-8B +5.5 (p = 0.027, Holm 0.053), Mistral +2.0 (p = 0.56). Neither passes the pre-registered rule.
- Correction: `real_prefix` is the whole sub-call context, not a first-8-tokens control. Whole context gains only +2.5 / +5.5 over answer-only, and top-10% matches it. R-055 did not run `real_sinks_only`, so it says nothing about attention-based selection vs other selections.
- User decision (11 Dec): drop attention-guided context selection as a general delegation claim and cancel the Wave B delegation Pareto sweep. The decision was made while the log still carried the wrong reading; flagged to the user.
- Still to compute: out-of-turns rate, accuracy among finished sessions, relayed tokens. Google Doc not yet updated.
- Wave A started 12:40 and its smoke gate passed; Wave C is queued behind it.

## 11 Dec 2026 - KIVI x right-aligned fan-in built and pre-registered (R-067)

- Built in `LAKV_wt\acl-main-upgrades` on CPU; not queued or launched until Wave A step 4 is in.
- Choices I made: quantize each child separately before the merge; added `merge_concat` (replay gate) and `merge_concat_kivi` (does the right-aligned gain survive 4 bits); equivalence margin 5 points.
- User decision (11 Dec): Wave B delegation Pareto sweep cancelled.
