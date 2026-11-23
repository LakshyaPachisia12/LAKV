# Mismatched-arm dependency audit (read-only)

Scope: which code paths length-adjust a donor KV cache (truncate or zero-pad) and which v9 paper results depend on them.
Code audited at commit `feb66ac` (paper code, read via `git show`, nothing checked out or edited). Paper: `docs/latex/main_v9.tex`. Results: `results/` in the main checkout (read-only scans).
Written 2026-11-16. Nothing here was run on GPU.

## 1. Where the length adjustment lives (one function, three callers)

The only length-adjusting code is `_match_seq_len` in `lakv/causal_audit.py`. Everything else reaches it through `apply_causal_audit`.

| Item | file:line (feb66ac) | Donor length-adjusted? | Detail |
|---|---|---|---|
| `_match_seq_len` | `lakv/causal_audit.py:68-89` | **Yes (this is the function)** | donor longer than target: tail cut (`slice(0,target_len)`); donor shorter: zero tensors appended along seq dim. Applied separately to K and V. Returns `(tensor, resized)`. |
| `KVAuditPool.sample` | `lakv/causal_audit.py:136-171` (calls at 167-168) | **Yes** | draws one pooled held-out entry (random, seeded) and adjusts every layer's K and V to `target_shape`. Returns `was_resized`, which is logged as `shape_resized`. |
| `apply_causal_audit`, mode `mismatched` | `lakv/causal_audit.py:176-222` (branch 200-222) | **Yes** | `target_shape = real_kv[0][0].shape`; log keys: `mode, shape_resized, donor_question`. No pad/truncate amounts are logged (see section 5). |
| zeroed / random | `lakv/causal_audit.py:~30-66, 195-199` | No | built from `real_kv` itself, so shape-native. |
| dropped | `pipeline.py:409-425`, `recursive_pipeline.py:376-388,665-671`, `rlm_repl_kv.py:573` | No | no tensor injected at all. |

### Callers of the mismatched path

| Topology | Call site | Target the donor is fitted to | Donor length-adjusted? | Notes |
|---|---|---|---|---|
| **Sequential chain** (Reasoner, Verifier, Finalizer) | `lakv/pipeline.py:495` (inside the hop loop; pool recorded at `:491-492`); pool pre-pass `lakv/evaluator.py:579-603` (held-out samples beyond n) | each receiving hop's own transmitted cache (agent_idx 1 and 2), after compression/layer handling | **Yes, both hops** | pool is keyed by receiving agent_idx; 20 held-out chains by default. |
| **Static fan-in** | `lakv/recursive_pipeline.py:674` (pool recorded at `:656-657`) | the targeted child's cache (`child_kvs[target_idx]`), pool keyed by child index | **Yes, per substituted child** | `causal_audit_child_idx="all"` replaces every child. The adjusted tensor then goes through `merge_child_kv` (`:400-447`), which RoPE-shifts each child by the cumulative length of earlier children, so padded zero positions shift later children too. |
| **RLM+KV delegation** | `lakv/rlm_repl_kv.py:558` (pool recorded at `:479`) | the real child call's full cache (prompt + answer) | **Yes** | afterwards `splice_child_kv` (`:432-443`) drops the first `answer_only_from` (= the real child's prompt length) positions and keeps the rest. So what the root receives from a donor is the donor's positions `[prompt_len:target_len]`: its tail when truncated, or its tail followed by zeros when padded. That is NOT the donor's answer region. This is an extra misalignment specific to this path (read from code, not tested). |

### Paths that are NOT length-adjusted

| Path | Where | Why unaffected |
|---|---|---|
| Text-relay mismatched | `lakv/evaluator.py:468-515`, `lakv_v2/pipeline/text_agent.py` (`text_agent_audit_mismatched`) | the donor is another question's decoded text; there is no tensor and no length matching. |
| C2C mismatched | `C2C_external/lakv_pipeline_c2c_audit.py:124-180` | corrupts the sharer's INPUT text (pairs item i with item i+1); no KV tensor is adjusted. |
| Config E offset corrector | `lakv/anchor_table.py:265` | truncates to the shortest common length when summing deltas. Not a mismatched arm. |
| Compressor | `lakv/kv_compressor.py:108` | zero-pad note belongs to quantization grouping. Unrelated. |
| Matched-donor branch arms (`length_matched`, `matched_passages`, `matched_wrong_answer`, `self_replay`) | `exp/matched-donor`, `lakv/donor_traces.py`, `causal_audit.py:238-380` | inject the donor unmodified (checker enforces `pad_positions==0`). On that branch the old `mismatched` arm is unchanged and still length-adjusts (`causal_audit.py:205-206`). |

### How often the adjustment actually fires (measured on saved results)

I scanned every `experiment_results.json` / `transcripts.json` under `results/` that contains a mismatched arm and counted audit-log entries with `mode == "mismatched"` and `shape_resized == True`:

- **Sequential chain: 32 KV mismatched arms across the saved runs (one is a 3-example 2Wiki smoke): 100% of substitutions were resized** (for example 200/200 in the n=100 runs, 100/100 in the n=50 runs). A further 3 mismatched arms are text relay and have 0 KV logs (no tensor, nothing to resize).
- **Fan-in** (`results/recursive_poc_check*`): 100/100, 100/100, 200/200 (n=100), 200/200 (withpass).
- **RLM+KV** (`results/rlm_kv_check`): 55/55 in each of 5 transcripts; `results/rlm_long_context_audit`: all logged substitutions resized (7 to 68 per run).

So in the saved v9 data there is no example where a donor was used as-is. Every mismatched cache was either truncated or zero-padded.

## 2. Which paper claims and runs depend on the length-adjusted path

Model attribution for old runs is **inferred** (the old run folders carry no embedded metadata): I matched accuracies to numbers printed in the paper. Dataset for two runs is confirmed from question text (GSM8K: `run_20260909_120933`; 2Wiki: `run_20261007_102953`).

| Paper claim (main_v9.tex lines) | Depends on mismatched path? | Run folders |
|---|---|---|
| Title / abstract / headline figure: "a wrong cache is worse than none" (59.0 vs 29.0 Qwen2.5, 49.0 vs 26.0 Mistral, 25.0 vs 8.0 fan-in) (lines 59-61, 102-106) | **Yes**, the mismatched number in every pair | Qwen2.5 chain `run_20261009_113254`; Mistral chain `run_20261011_141020` (inferred); fan-in `recursive_poc_check/run_20261009_125426` |
| Table `tab:no_relay`: Real/Mism and Dropped/Mism p-values, 3 models + fan-in (lines 354-358) | **Yes** | same, plus Qwen3-8B `run_20261011_221317` (62.0%, inferred) |
| "Wrong is worse than none" + donor-draw robustness: Qwen 29/23/23, Mistral 26/19/21 (lines 363-376, 718-726) | **Yes** (three draws of the same padded path) | Qwen: `run_20261009_113254`, `run_20261011_150444`, `run_20261011_184238`; Mistral: `run_20261011_141020`, `run_20261011_234807`, `run_20261012_093630` (all inferred) |
| Wrong text vs wrong cache; "harm gap 18 points, CI [7,29]" (table `tab:textctrl`, lines 401-417) | **Yes, and there is an extra asymmetry**: the KV side uses the length-adjusted donor, the text side (`text_agent_audit_mismatched`) has no length adjustment at all. The paper names the donor-passages confound (line 415) but not this one. | KV: `run_20261009_113254`, `run_20261011_122408` (hidden: 7.0%); text: `run_20261011_202231`, `run_20261011_211406`, hidden text `run_20261011_231449` |
| Fan-in: real/dropped vs mismatched, 30 of 31 discordant pairs (lines 434-444) and n=50 ladder 6.0% | **Yes** | `recursive_poc_check/run_20261009_125426` (n=100), `run_20260917_102302` (n=50) |
| Passage-hidden chain: mismatched 7.0% vs dropped 20.0% (lines 467-472) | **Yes** | `run_20261011_122408` |
| Fan-in with passages: mismatched 30.0% (line 477) | **Yes** | `recursive_poc_check_withpass/run_20261011_132223` |
| RLM+KV: kv vs mismatched p=0.0156; timeout rate 42% mismatched; mismatched vs random p<0.0001 (lines 487-503, behavioral appendix) | **Yes** (and with the extra splice misalignment above) | `rlm_kv_check/run_20260916_203322` (reproduced bit-identically by `run_20260918_113108`; also `run_20260922_093855`, `run_20261010_120819`) |
| Architecture dependence: Qwen3-8B mismatched ~ dropped, 80/100 identical outputs (lines 507-519) | **Yes**, but the conclusion (model ignores the wrong cache) is a null, so padding would only matter if the model reacts differently to well-formed donors | `run_20261011_221317` (n=100), `run_20260914_022638`, `run_20261008_233123` (n=50) |
| Compression keeps the real-vs-mismatched gap (lines 526-532, Table `tab:causal_audit_full`) | **Yes**, the mismatched leg of every config | Qwen2.5 D/B_int8 `run_20260908_205938`, `run_20260909_080434`; C/B_int4_kivi `run_20260910_181034`; Mistral C/B_int4_kivi `run_20260913_090529`, D/B_int8 `run_20260913_230847`, `run_20260916_153013`; Qwen3 A/D `run_20260914_022638` |
| Three-tier ladder on A (Qwen 28.0%, p=0.0127), GSM8K 28.0%, 2Wiki 16.0% (lines 324-334, `tab:ladder`) | **Yes**, the mismatched tier | `run_20260907_222745`, `run_20260909_120933` (GSM8K), `run_20261007_102953` (2Wiki), `run_20260911_101259`, `run_20261008_215649`, `run_20261008_225127` (A, other models/seeds, inferred) |
| Donor leakage review, 20 of 36 wrong answers (lines 367-370, 911-924) | **Yes**, qualitative review of padded-donor outputs | `run_20260909_104129` |
| Holm-corrected primary family (lines 687-697) | **Yes: all 8 primary comparisons are real-vs-mismatched or dropped-vs-mismatched** | the runs above |
| "Donor pool changes with n" (16% vs 22% on the same Mistral questions, lines 618-624, 706-714) | **Yes**, and consistent with sensitivity to the donor's length relative to the target (observation, not shown) | Mistral n=50 vs n=100 runs |

### What does NOT depend on it

- Real vs dropped comparisons (p=0.68, 0.45, 1.0, 0.050 fan-in) and the claim that real is not distinguishable from no cache in the chain.
- The zeroed and random legs, and the real-vs-zeroed/random results (shape-native tensors).
- Dropped controls, text-relay real/dropped numbers, passage-access ablation real vs dropped (the 56.0 to 52.0 vs 59.0 to 20.0 pattern itself).
- Compression and layer-selection accuracy results (A, B_int8, B_int4_kivi, C, D versus real or dropped).
- The C2C cross-architecture bridge results (its mismatched arm swaps input text, not KV).
- Single-agent and text_agent baselines, Qwen3-8B real vs dropped.

## 3. Evidence already in hand about the confound

- Stage 3.1 of the GPU runbook (Qwen2.5-7B, HotpotQA, config A, n=100, passages in prompt), results `LAKV_wt/matched-donor/results/matched_lm/run_20261116_111634`: a mismatched cache with length matched within 5% and NO padding/truncation scored **55.4%** on the 92 non-skipped questions (51.0% on all 100 counting 8 skips as wrong). On the same 92 questions the old padded mismatched arm scored 28.3%, real 54.3%, dropped 57.6%. length_matched vs old padded: p = 4.65e-06 (28 vs 3 discordant); vs real p = 1.0; vs dropped p = 0.727.
- This covers one model, one topology and one task. It does not by itself say the other topologies or models behave the same, and `length_matched` also uses a different donor pool (100 chains, length filtered) and skips 8% of questions.
- A mechanism that would fit (hypothesis only, not tested): zero K gives attention logit 0 rather than minus infinity, so padded positions still receive softmax mass and zero V dilutes the output. This differs from the zeroed arm only in degree.

## 4. Caveats on this audit

- Model labels for pre-October runs are inferred from accuracies; the run folders have no embedded `run_metadata`.
- Line numbers are for `feb66ac`. The matched-donor branch shifts some of them (for example `causal_audit.py:205-206` instead of `167-168`).
- The saved logs record only `shape_resized` (true/false). They do not record donor length, target length, or how much was padded versus truncated, so the pad/truncate split for v9 cannot be recovered exactly from the logs. `scripts/analyze_mismatched_padding.py` on `exp/matched-donor` estimates it from existing data; I have not run it.
- I did not search the other paper drafts (`main_rlm_focus.tex`, older `main_v*.tex`) for additional dependents.
