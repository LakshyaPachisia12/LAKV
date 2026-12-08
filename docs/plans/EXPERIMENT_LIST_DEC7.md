# Experiment list for the ARR resubmission (written 7 Dec 2026)

Every experiment still needed before writing starts on 28 Dec. Each one is tied to the reviewer question it answers.
Results go in `docs/reassessment/RESULTS_LOG.md`. This list extends
`PLAN_JAN4_ARR_RESUBMISSION.md` and does not replace its decision rules.

**Status (7 Dec, evening):**
- The thesis experiments X1–X4 (`THESIS_DECISION_DEC7.md` §6) are built, tested and in `run_queue2.ps1` as steps 14–48,
  right after the MuSiQue check. Predictions are pre-registered in RESULTS_LOG R-022.
  - X3 includes F1, the fan-in attention probe.
  - Llama was removed (gated).
- X5 (the decomposition figure) is not built yet: it is next, once X1 and X4 confirm the measurement path.
- Earlier status: CPU work A1–A8 is done (R-019), apart from committing. Still to build: F2, F4, S2, and E2 after E1.
  Note: the "X2" of this list (per-layer damage) is a different experiment from the thesis doc's X2.

**Priority:**
- **P0:** without it, a reviewer has a direct, valid attack on a main claim.
- **P1:** strengthens a claim or answers a likely question.
- **P2:** nice to have, or a limitation we can state instead.

**Build:**
- **ready:** the cell or script exists.
- **small:** under half a day of CPU work by Claude, with tests.
- **medium:** about a day.

---

## 0. What the paper claims, and where each claim is weak today

| # | Claim | Evidence now | Weakest point a reviewer will hit |
|---|---|---|---|
| C1 | With the same content, the cache and text give the same answers. The cache needs about 20x less receiver prefill and is about 1 s faster (median). | Content-matched cells on Qwen2.5, Mistral and Qwen3-8B (R-011, R-015); timing on Qwen2.5 and Mistral (R-018). HotpotQA, plus 2Wiki on Qwen2.5 only. | (a) Message-style text is faster than the cache. (b) No equivalence margin was set. (c) One dataset on two of the three models. (d) Unexplained slow path in the timing. (e) No timing on Qwen3-8B. |
| C2 | Mask, don't zero: zero-filled cache slots hurt because zero keys capture attention, and how much depends on the architecture. | R-004 to R-007 (layer dropping, old `run.py` protocol, n=100); attention mass on 3 models (R-017, n=20). | (a) The accuracy evidence is from the old protocol, not v2. (b) The attention mass has no undamaged baseline. (c) Correlation on 3 models is not causation. (d) QK-norm is a guess. |
| C3 | Fan-in loses accuracy because of position, and right-aligning the children fixes it at no cost. | R-013 (screen), R-016 (n=300: Qwen2.5 confirmed; Mistral no harm). | (a) Close to Parallel Context Windows and APE (novelty). (b) "The far child is under-read" is inferred, not measured. (c) Only 2 children, HotpotQA only, 2 models. |
| C4 | The relayed cache carries specific content: real > wrong ≈ none > zeroed/random, across topologies and models. | Chain on 3 models; fan-in on 2; delegation underpowered (deleg2 queued). | (a) Delegation has no power yet. (b) The wrong arm silently skips the longest questions. (c) Thinking mode is not covered yet (running). |
| — | Generality | 7-8B models, greedy decoding, one prompt template, mostly HotpotQA. | "Naam ke vaaste" breadth: one dataset, one model size, one decoding mode. |

---

## 1. Already running or queued (no action)

| ID | Run | Answers | Status |
|---|---|---|---|
| Q1 | `think_lite_qwen3_8b_hotpot` (thinking on, n=100) | Reviewer: "Qwen3 only in non-thinking mode" | running, step 15 |
| Q2 | `deleg2_qwen25_hotpot` (delegation v2, n=100) | C4(a): keep delegation as a third topology only if real beats none clearly | queued, step 16, ~4.7 h |

---

## 2. P0 runs (must do)

### Mechanism for C2

| ID | Run | Reviewer question | Decision rule / expected | GPU | Build |
|---|---|---|---|---|---|
| M1 | **Attention-mass baseline**: the same slots, undamaged (`--condition intact`), on 3 models, n=20 | "Maybe those slots get 0.48 anyway." | If intact mass on the slots is close to the zeroed mass, drop "zeros capture attention" and report only the accuracy result. Expected: intact is about 0.1-0.2 (close to the slots' share). | 0.5 h | small (add the condition) |
| M2 | **QK-norm test via attention mass** on models that separate "QK-norm" from "Qwen3 family": Qwen3-4B and Qwen3-1.7B (already downloaded), OLMo-2-7B-Instruct (QK-norm, not Qwen), Llama-3.1-8B-Instruct (no QK-norm, gated), Qwen2.5-3B (no QK-norm, same family as Qwen2.5) | "Why is Qwen3 immune? Is it QK-norm or just Qwen3?" | Prediction written before the run: QK-norm models < 0.05, the others > 0.3. One clear miss means QK-norm is not the explanation, and we report the mass as an observed property. | 1.5 h plus downloads | ready (the script takes `--model`); check the RoPE guard for OLMo-2 |
| M3 | **C1 dose grid under protocol v2** (`configs/grids/c1_dose_qwen25.yaml`: frac_zeroed {0, .05, .1, .2, .4} x mask {off, on}, n=100). Run on Qwen2.5, then copies for Mistral and Qwen3-8B. | "The mask results are from the old protocol." "Show a dose-response, not one point." | Expected: on Qwen2.5 and Mistral, accuracy falls with frac_zeroed without the mask and stays flat with it; on Qwen3, flat both ways. This is the causal half of R-017 (an intervention on the mechanism, with a dose). | ~4.7 h per model, ~14 h total | ready for Qwen2.5; small for the 2 copies |

### C1: efficiency and equivalence

| ID | Run | Reviewer question | Decision rule / expected | GPU | Build |
|---|---|---|---|---|---|
| E1 | **Diagnose the timing slow path**: profile Qwen2.5 qid 13 (b1 final hop 44 s for about 3.6k tokens) with `torch.profiler`, deterministic mode on and off | "Your latency numbers are odd." Also: did the same slow path make the long-context cell "infeasible"? | If it is a fallback kernel or a code path that recomputes the prompt, fix it and rerun E2. If it is real, report it. | 0.3 h | small |
| E2 | **Timing rerun** after the fix, plus Qwen3-8B, logging generated tokens per hop. Fix the `summary.json` bug first. | "Timing on two models only; the mean is not trustworthy." "Is the gap prefill or decode?" | Report medians and the per-hop split. | ~2 h (3 models x 50) | small |
| E3 | **C2 graded-need grid** (`configs/grids/c2_need_qwen25.yaml`: hide 0 / 1 / 2 / all gold passages from the receiver, arms real / none / wrong, n=300) | "The cache only matters because you hid the passages." "Prompts mention content that isn't there" (ARR). "When does relaying a cache pay off?" | Expected: real ≈ none when the receiver sees the gold passages, and the gap grows as passages are hidden. This turns the passage-hiding design choice into a measured curve. | ~9 h | ready |

### Breadth: datasets

| ID | Run | Reviewer question | GPU | Build |
|---|---|---|---|---|
| D1 | `chain_mistral_2wiki` (core arms, n=300) | "One dataset." | 7.6 h | ready |
| D2 | `chain_qwen3_8b_2wiki` (core arms, n=300; settle 128 vs 512 first: R-014 says 128 is fine) | Same | 8.6 h | ready |
| D3 | **MuSiQue**: loader plus scorer with aliases, a 50-question accuracy check, then `chain_qwen25_musique` (core arms, n=300) | Same. MuSiQue is the multi-hop set built to resist shortcuts. A reviewer may say HotpotQA can be answered with one hop. | 0.5 + 8 h | medium (the dataset is already in the HF cache: `dgslibisey/MuSiQue`) |
| D4 | `b1_mistral_2wiki` and `b1_qwen3_8b_2wiki` (content-matched) | Takes C1 to 2 datasets x 3 models. | ~6 h each | small (copy cells) |

**P0 GPU total: about 70 h.**

---

## 3. P1 runs (should do)

| ID | Run | Reviewer question | GPU | Build |
|---|---|---|---|---|
| F1 | **Fan-in attention probe**: the aggregator's attention mass on the child-0 vs child-1 block, under concat vs right-aligned, Qwen2.5 and Mistral, n=20 | C3(b): show the far child is under-read and that right-aligning evens it out. | 0.5 h | small (adapt `attention_mass.py`) |
| F2 | **Fan-in with 3 children** (concat vs right-aligned vs text, n=100, Qwen2.5) | C3(c): the position story predicts that concat gets worse with more children and that right-aligned holds. | ~3 h | medium (passage split and merge for k children) |
| F3 | `p2_fanin_merge_qwen3_8b_n300` | C3(c): a third model. Qwen3 may have no gap (as with zero keys). Report it either way. | ~3 h | small (copy cell) |
| F4 | Fan-in on 2Wiki (concat vs right-aligned vs text, n=300, Qwen2.5) | C3(c): second dataset | ~3 h | medium (structured 2Wiki loader for fan-in) |
| S1 | **Qwen3-4B**: light tuning, then chain HotpotQA (core arms) | Reviewer: "only 7-8B". The only other size that fits. M2 gives its zero-key mass for free. | 5 h | ready (plan row 5c) |
| S2 | **Wrong-arm donor fix**: rerun `wrong` on the 12-17 questions with no donor, using a donor pool from the train split | C4(b): the wrong arm silently excludes ~5% of questions. They are enriched for the longest caches (R-019: 7 of the 16 longest on Qwen2.5), and real accuracy is 1-8 points higher on them. | ~1 h per cell, 3 cells | medium |
| S3 | **Second prompt template** (`v2_neutral_c`): real, none, wrong, real@text; n=100; Qwen2.5 and Mistral | "Results are prompt-specific." | ~4 h | ready (template exists) |
| S4 | GSM8K, real / none / wrong, n=100, on Mistral and Qwen3-8B (Qwen2.5 cell exists) | "Only QA." A cheap second task type where the cache carries reasoning. | ~1 h each | small (cells) |

**P1 GPU total: about 25 h.**

---

## 4. P2 runs (only if time allows; otherwise state the limitation)

| ID | Run | Reviewer question | GPU | Note |
|---|---|---|---|---|
| X1 | **Sampling robustness**: temperature 0.7, 3 seeds, real / wrong / real@text (content-matched), n=100, Qwen2.5 | "Greedy only." | ~6 h | small build |
| X2 | **Layer-targeted masking**: zero-fill everywhere but mask only Qwen2.5 layers 4-5 (99% capture) | Sharper mechanism: do a few high-capture layers carry most of the harm? | ~2 h | medium build (per-layer damage) |
| X3 | **Logit-bias dose** instead of a binary mask (bias 0, -2, -4, -8, then masked) on the zeroed slots | Finer causal curve than M3. M3 may already be enough. | ~4 h | small (`lakv/span_mask.py` has a bias) |
| X4 | Llama-3.1-8B full tier 1 (tuning plus 2 cells) | Fourth model family | ~18 h | gated access |
| X5 | Reasoning-only relay under protocol v2 (plan row 10) | A second efficiency result | ~3 h | harness wiring |
| X6 | Cross-machine check: 20 questions of one cell on machine B | Hardware determinism | ~0.5 h | needs machine B |
| X7 | ARC-Challenge | "Datasets the related papers used" | ~2 h | expected null (nothing to relay); run only if a reviewer asks |

**Not feasible, so state it as a limitation:**
- Models above about 9B in bf16 on 24 GB.
- Quantized larger models (this changes the numerics we study).
- Long-context cells, until E1 says whether they were infeasible because of the slow path.

---

## 5. CPU work (Claude, no GPU, can start now)

| ID | Task | Answers |
|---|---|---|
| A1 | Token F1 plus paired bootstrap for every finished cell, next to exact match | "Why exact match only?" |
| A2 | **Equivalence margin: ±5 points, 90% paired bootstrap CI (TOST). FIXED 7 Dec 2026**, before the D4 cells. Done on the 4 existing content-matched cells: all equivalent, every CI inside ±2 (R-019). | C1(b) |
| A3 | **Accuracy vs receiver cost table**: real / content-matched text / message text per model. Prefill tokens from the logs, latency from E2. | C1(a): cache vs message text is a trade-off (Mistral 54 vs 46, Qwen3-8B 60.7 vs 54.0, Qwen2.5 equal), not a win |
| A4 | Limit-hit sensitivity table for every cell (as scored / hits as wrong / hits excluded) | "Your agents were truncated" (Qwen3-8B hits 46% at 128) |
| A5 | Donor-exclusion disclosure: which questions, their lengths, real accuracy on them | C4(b), until S2 runs |
| A6 | Answer-format audit per arm: length, abstention ("None", "Not specified"), garbage rate | Separates "wrong answer" from "no answer", per arm |
| A7 | Multiplicity plan: one Holm family per claim, written into the paper's stats section | ARR stats criticism |
| A8 | Fix `timing_control.py` (summary bug, generated-token logging), add `--condition intact` to `attention_mass.py`, and add the MuSiQue loader and cells (with tests) | Enables E2, M1, D3 |
| A9 | Refresh the claims table and plan rows. Commit logs, plan and script changes (when asked). | Bookkeeping |

---

## 6. Suggested GPU order (after Q1 and Q2)

| # | Runs | Hours | Why this order |
|---|---|---|---|
| 1 | M1, M2, E1, F1 | ~3 | All short. Settles the mechanism and the timing question early. |
| 2 | M3 (Qwen2.5) | ~5 | The causal test of C2 |
| 3 | E2 | ~2 | Timing after the E1 fix |
| 4 | D1, D2 | ~16 | Breadth on existing cells (overnight) |
| 5 | M3 (Mistral, Qwen3-8B) | ~10 | |
| 6 | E3 | ~9 | |
| 7 | D3 (MuSiQue) | ~9 | After the loader is built and checked |
| 8 | D4 | ~12 | |
| 9 | S1, S2, S3, S4, F2, F3 | ~20 | As time allows, by 27 Dec |
| 10 | P2 runs | rest | Only if the above are done |

**Total for P0 + P1: about 95 GPU-hours.** That is 5-6 days of continuous queue time, so it fits by 27 Dec with room
for reruns. Writing starts 28 Dec (no new GPU jobs).

---

## 7. Reviewer-question index

| Reviewer question | Runs |
|---|---|
| Novelty vs Cheng / Zhang / Baquero | M1-M3 (a mechanism they don't have), C3 fix, E3 (when it matters) |
| Content-matched control | done (3 models); D4 extends it to 2Wiki |
| Prompts mention missing content | E3 |
| Statistics | A2, A7 |
| Only 7-8B models | S1, M2 (Qwen3-1.7B / 4B, mass only) |
| Qwen3 only non-thinking | Q1 |
| One dataset | D1-D4, S4, F4 |
| Greedy only, one prompt | X1, S3 |
| Latency claims | E1, E2, A3 |
| Truncation at 128 tokens | done (R-014); A4 |
| Fan-in fix is known (PCW, APE) | F1 (mechanism), F2 (prediction), related-work framing |
| Delegation has no power | Q2 |

---

## 8. Added 8 Dec 2026 (walkthrough questions): new experiments and candidate methods

None of these is queued yet. Priority is for the ARR deadline: **N1, N5a, N3 first**; the rest are P2 or future work.

| Id | Question | Design | Cost | Why it matters |
|---|---|---|---|---|
| **N1** | Does "align the ends" hold with 3-4 children, and can the cache beat concatenated text there? | Fan-in, Qwen2.5 (then Mistral), n_children = 3 and 4, arms concat / right_aligned / left_aligned / text, n = 300. `RecursivePipelineConfig.n_children` and `right_aligned_extra_shifts(lengths)` already take any number of children; needs a matrix cell + a CPU dry run. | ~3-4 h per model per child count | Reviewer "does it scale?". Second hypothesis (pre-register before running): concatenated **text** also has a recency bias that grows with more sources, while end-aligned caches give every source equal recency, so cache may *beat* text at 4 children. |
| **N2** | Is the cache faster when the relayed text is long? | Receiver time-to-first-token, prefill FLOPs and peak memory vs relayed length (1k, 2k, 4k, 8k, 16k tokens): cache vs same-content text vs message text. Timing only (no accuracy), a few questions per length. | ~1-2 h | Already known: vs same-content text the cache is ~0.9 s faster per question; vs short message text ~0.7 s slower. A length curve shows where the saving grows. Also report bytes transferred (text wins: KB vs MB). |
| **N3** | Can a *fill* be as safe as masking, without touching the mask? | 10% dose, Qwen2.5 + Mistral, n = 100. Fills: zero (baseline), masked (target), **mean key/value** of the kept slots, **BOS/sink copy** (copy of the attention-sink token's K/V), **anti-key** (K = −c · mean query direction, V = 0; drives the logit far below the kept keys), **post-hoc renormalisation** (divide the output by Z/(Z+m), mathematically = masking at the layer, as a check). CPU first: predict each fill's attention capture from the intact logits with the existing probe (the formula generalises to any fill with a known K). | ~2-3 h per model | Turns "absent is not zero" into a method: fills that work under fixed attention kernels where masks cannot be passed. Also tests the predictor on fills other than zero. |
| N3b | Fill the slots with something *useful* | Partial recompute of the damaged slots (CacheBlend-style: re-run the model on those tokens) vs int4-quantised instead of dropped vs text re-injection of the missing span. | ~3 h | Upper bound for "fill": real content at some cost. |
| N4 | Adaptive alignment for fan-in | (a) Training-free: per-block logit bias chosen at run time so that each child's attention mass at the aggregator is equal (we already measure the mass in `fanin_attention.py`). (b) Relevance order: place the child whose cache best matches the question last. (c) Learned: a tiny trained per-block bias / position offset (Parallel-Synthesis-like). Do (a)/(b) only if N1 shows a gap. | (a)/(b) ~2 h each | Only route by which the cache could *beat* text in fan-in; a learned version is future work. |
| **N5a** | Is X4's "context fixes it" just "the boss now has the passages"? (confound) | Delegation, Qwen2.5, n = 100: **prefix without the answer** (splice the sub-agent's prompt + passages but not its answer). If it scores ~64 alone, the gain came from reading the passages, not from interpreting the answer. Also: prefix with the passages masked after splicing. | ~20 min per arm | A reviewer will say "obviously sending everything helps". This separates "value error repaired" from "more information". Must run before the claim is final. |
| N5b | Cheaper delegation repairs | Context as cache + answer as text (hybrid); answer-only cache with top-k attended passage spans (selective context); recompute only the answer tokens' upper layers in the boss's context. | ~1 h per arm | A decision rule: text for short answers, context-cache for long sub-agent outputs. |
| N5c | Long sub-agent outputs | Sub-agent returns a 200-400-token summary instead of a short answer; compare answer-only cache, text, context+cache. | ~2 h | Where text re-reading costs more, the cache options may win on cost. |
| N6 | Does the predictor predict *accuracy*, not just attention? | (a) Correlate predicted capture with the dose-curve drop across Qwen2.5 / Mistral / Qwen3 (free once step 53 lands). (b) Accuracy at 10% zeroed vs masked on 2-3 of the 8 new models (Phi-4-mini, Falcon3, OLMoE). (c) Per-question: does a question's predicted capture predict whether it fails? | (a) CPU; (b) ~3-4 h; (c) needs per-question logits | Closes the biggest remaining gap (accuracy only on 3 models). |
| N7 | Damage position | Zero/mask 10% at the start or middle of the cache instead of the end. | ~2 h | All dose results damage the end; a reviewer may ask. |

### 8b. Added 8 Dec afternoon (second walkthrough round)

| Id | Question | Design | Cost |
|---|---|---|---|
| **N8** | Where does the cache *win* on efficiency? | Fan-out reuse: one sender cache read by K = 1, 2, 4, 8 receivers; report total receiver prefill FLOPs, time-to-first-token and peak memory vs text (text re-reads K times). Plus N2's length curve. Datasets: HotpotQA (as now) and a long-context set where the relayed context is 5-20k tokens (QuALITY `longctx` loader already exists; LongBench multi-doc QA as an option). | ~3 h, timing only plus a small accuracy check |
| N9 | Accuracy on long relays | Chain on QuALITY (`longctx`, n = 300): cache vs same-content text vs message text. Long relays are where text re-reading costs most and where truncating text to a short message loses most. | ~10 h per model |
| N10 | Which architecture features predict relay behaviour beyond QK-norm? | Use the 15 attention runs we have, CPU only first: regress zero capture on QK-norm, GQA ratio (query heads per KV head), RoPE base, model size within a family (Qwen3 1.7/4/8B), MoE (OLMoE), BOS present or not, sliding-window attention. Then accuracy on 1-2 models chosen to break a tie (e.g. Gemma-2 for logit soft-capping, a base vs instruct pair). | CPU, then ~4 h |
| **N5d** | What does the boss actually use in delegation? (decomposition, extends N5a) | Qwen2.5 + Mistral, n = 100, arms: answer-only (have), prefix (have), **prefix without the answer**, **passages-only cache** (no sub-agent prompt, no answer), **answer re-encoded by the sub-agent with the passages masked** (a context-free answer cache), bare text (have). Coordination variant: the sub-agent is told to write a **self-contained answer** that restates the entities ("Derrickson and Ed Wood were both American, so yes"), then answer-only cache. | ~20 min per arm per model |

**CPU results already obtained (8 Dec):**
- **N3:** a sink-copy fill is ruled out. Predicted capture is worse than zeros on 14 of 15 models (0.26-0.96 vs 0.01-0.72). The anti-key and renormalisation identities were checked on synthetic tensors. RESEARCH_LOG, 8 Dec afternoon.
