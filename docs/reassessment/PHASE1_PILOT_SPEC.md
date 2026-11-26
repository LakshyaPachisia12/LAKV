# Phase 1 pilot specification

Written 2026-11-25, BEFORE any Phase 1 GPU run. The predictions in section 6
are recorded here so the pilot cannot be reinterpreted after the fact.

Status: infrastructure implemented and CPU-tested; pilot NOT yet run.

## 1. Questions this phase tries to resolve

Phase 0 (see `phase0/PHASE0_FINDINGS.md`) showed that the legacy `mismatched`
condition truncated or zero-padded every donor cache to the real cache's
length. About half the hops therefore carried a block of zero K/V slots next
to the receiver, and the 30/23-point "wrong cache is worse than no cache"
headline came almost entirely from those hops. That evidence is
observational: post-hoc subgroups of runs that were not designed to test it.

Phase 1 asks, with designed interventions on the same items and donors:

| ID | Question | Contrast(s) |
|---|---|---|
| Q1 | Does a clean (natural-length, zero-free) wrong cache harm the receiver relative to no cache? | C1 |
| Q2 | How much of the legacy harm is the resize itself, holding the donor fixed? | C2 |
| Q3 | Do zero K/V slots harm a receiver even when the cache content is right? | C3 |
| Q4 | Does a position gap alone (no zeros) harm it? | C4, with C5 as the decode-path control |
| Q5 | Does relayed content matter (real vs clean wrong), and does that depend on whether the receiver has its own copy of the evidence? | C6, C8, by setting |
| Q6 | Does the sole-route result survive prompts that make no false claims? | C6 and C8 in `neutral_nopass` vs `nopass` |
| Q7 | Is wrong KV more or less harmful than wrong text, with identical donors? | C7 (difference in differences) |

Q1 to Q4 isolate the artifact. Q5 to Q7 are the scientific questions the
provisional direction rests on.

## 2. Conditions and position policies

Model: Qwen2.5-7B-Instruct, bf16, greedy. HotpotQA validation, items 0 to 19.
Donors: held-out items 20 to 39. All modes act on config `A` (uncompressed).

Chain geometry. Hop 1: Verifier receives the Reasoner cache. Hop 2: Finalizer
receives the cumulative cache (Reasoner and Verifier). The final answer
depends only on hop 2, because a hop-2 substitution replaces the whole
cumulative cache.

**New modes act at the final hop only** (`LAKVPipeline._hop_audit_mode`).
Legacy modes still act at every hop, unchanged.

Notation: L = real cache length, Ld = donor length, P = receiver prompt
length, Z = 512 (zero tail), G = 512 (gap).

| Arm | Config suffix | Injected cache at final hop | Receiver positions | Decode path |
|---|---|---|---|---|
| real | (none) | real, length L | L .. L+P-1 | prime, then `generate()` |
| dropped | `_audit_dropped` | none | 0 .. P-1 | plain `generate()` |
| legacy resized wrong | `_audit_mismatched` | donor truncated or zero-padded to L (every hop) | L .. | prime, then `generate()` |
| **natural wrong** | `_audit_mismatched_natural` | donor's own cumulative cache, length Ld | Ld .. Ld+P-1 | prime, then `generate()` |
| **zero tail** | `_audit_real_zero_tail` | real (L) + Z zero K/V slots | L+Z .. | prime, then `generate()` |
| **position gap** | `_audit_real_pos_gap` | real, length L, no zeros | L+G .. L+G+P-1 | manual loop |
| **decode-path control** | `_audit_real_manual_decode` | real, length L | L .. L+P-1 | manual loop |
| text real / dropped / wrong | `text_agent[...]` | none (relayed as text in the user message) | n/a | `generate()` |

Why each position policy:

- **Natural wrong.** Positions follow the tensor length, so the receiver
  starts exactly where it would after the donor's own chain. This is the
  only construction in which the injected cache is internally consistent:
  positions 0..Ld-1, no zero slots, no gap, and nothing cut mid-turn. It
  needs no new position arithmetic, because the existing code already
  starts the receiver at the physical cache length.
- **Zero tail.** This reproduces the legacy padded structure (content, then
  a zero block, then the receiver after the block) with the right content.
  A fixed Z=512 is about the median legacy pad. It tests the mechanism; it
  does not reproduce each item's legacy pad size.
- **Position gap.** This is the legacy positional gap without zero slots: a
  relative-distance jump of G between the cache and the receiver. It uses
  the manual decode loop that the existing offset path requires.
- **Decode-path control.** The same cache and positions as real, forced
  through the manual loop. If its outputs differ from real, a C4 effect
  could come from the code path, so C4 compares pos_gap against this
  control, never against real. On a tiny random model the outputs are
  identical (`tests/test_phase1_audit_modes.py`); on the 7B model in bf16
  that is checked by the pilot, not assumed.

### Settings (prompt × passage access)

| Setting | Receiver's own prompt | Prompt set | Purpose |
|---|---|---|---|
| `passages` | passages + question | original | redundant route (the receiver has its own evidence) |
| `nopass` | question only | original | sole route (the cache or text is the only evidence) |
| `neutral_nopass` | question only | neutral | Q6: sole route without false prompt claims |
| `neutral_passages` | passages + question | neutral | does dropped's false prompt claim change the redundant-route picture? |

The neutral prompts (`PROMPT_SETS["hotpotqa_neutral"]`) are a separate
condition. Arms are compared only within one prompt set. See
`PROMPT_MANIFEST.md`.

### Donor design

The schedule comes from `lakv.causal_audit.build_donor_schedule`, with seed
0, 3 replicates and a pool of P=20 held-out items.

- Item i in replicate r gets donor `perm[(i + r*floor(P/3)) mod P]`.
- Each item's three donors are distinct.
- Within a replicate, every donor is used equally often (±1).
- **The same item and replicate get the same donor in every donor arm**:
  KV resized, KV natural and text, in every setting. This holds by
  construction (one schedule built from the held-out keys) and is checked
  per example by `analyze_phase1.py`.
- Replicates are separate configs (`__d1`, `__d2`) in the same run.
- Legacy resized runs on replicate 0 only in the pilot. It is there to
  measure the artifact against identical donors, not to estimate donor
  variance.

## 3. Logging (every example)

- **`hop_logs`, per receiving hop:**
  - mode and `injected`;
  - `real_len` (pre-substitution) and `injected_len`;
  - `position_offset` and `position_start`;
  - `receiver_prompt_len` and `decode_path`;
  - for donor modes: `donor_key`, `donor_held_out_index`, `donor_len`,
    `resize_op`, `pad_tokens`, `trunc_tokens`, `length_diff` and
    `donor_assignment`.
- **`audit_logs`:** as above, plus the donor question text. Text-relay
  examples now also save `audit_logs`, with the donor key and character
  lengths.
- **`audit_design.json`, per run:**
  - all CLI parameters, argv, git commit and dirty flag;
  - scored and held-out question keys;
  - every pool entry's length;
  - all donor schedules.
- **Raw `hop_texts` and `raw_answer`:** unchanged.

## 4. Analysis (prespecified)

Script: `docs/reassessment/phase1/analyze_phase1.py <run_dir>`.

1. **Integrity checks** (exit code 2 on any failure). Each one was verified
   to fire on deliberately corrupted output.
   - Same items in every arm.
   - Positions and lengths match the table above, per example.
   - Natural donors are never resized.
   - Every donor matches the schedule in every arm.
   - The upstream cache length is identical to the real arm. This tests
     whether hops 0 and 1 are deterministic across configs.
   - Dropped arms inject nothing.
   - Decode-path control vs real: raw answers are identical.
2. **Contrasts**, within each setting:

   | ID | Contrast (x − y) |
   |---|---|
   | C1 | natural − dropped |
   | C2 | resized − natural (same donors) |
   | C3 | zero_tail − real |
   | C4 | pos_gap − manual_decode |
   | C5 | manual_decode − real |
   | C6 | real − natural |
   | C8 | real − dropped |
   | T1 | text wrong − text dropped |
   | T2 | text real − text dropped |
   | C7 | (KV natural − KV dropped) − (text wrong − text dropped), item-level |

   For each contrast:
   - **Estimate:** risk difference in exact match, with donor replicates
     averaged within an item.
   - **95% CI:** two-way pigeonhole bootstrap (Owen 2007). It resamples
     items and donors independently, so the interval reflects both
     sources of variance. In simulation it was conservative: it covered
     the true difference in 40 of 40 trials.
   - **p-value:** sign-flip permutation on per-item differences.
   - **Sensitivity check:** exact McNemar per replicate.
   - **Equivalence:** the 90% two-way CI lies within ±10 points (TOST).
     "No harm" is claimed **only** on an equivalence result, never on a
     non-significant difference.
3. **Descriptive:** F1, and the rate of garbage-flagged outputs (CJK,
   repeated runs of a word, or a final answer over 600 characters). This
   flag is never used to filter results.
4. **Variance summaries** feed `power_sim.py`: per-arm accuracy,
   item-level concordance between arms, and within-item agreement across
   donors.

**Pilot results are descriptive.** With n=20 no contrast is inferential. The
pilot exists to (a) validate the implementation on the real model, (b) look
at raw outputs, and (c) estimate the variance terms for the confirmatory
sample size.

### Confirmatory analysis (to be approved after the pilot; listed now)

- **Primary family**, with Holm correction across the family:
  - C1 in `passages` (equivalence test);
  - C1 in `nopass`;
  - C6 in `nopass`;
  - C6 in `neutral_nopass`;
  - C3 in `passages`.
- **Secondary:** everything else.
- **Sensitivity analyses:**
  - (a) per-replicate McNemar;
  - (b) F1 instead of exact match;
  - (c) a logistic GLMM with crossed random intercepts for item and donor
    (needs `statsmodels`, not installed; installing it needs your OK);
  - (d) natural-arm outcomes regressed on `length_diff` with item fixed
    effects, because natural donors differ in length from the real cache
    and a length effect must not be read as a content effect;
  - (e) a second donor seed.

### Sample size

`power_sim.py` fits a crossed-random-effects logistic model to the pilot's
moments and simulates the confirmatory design. A provisional run with
assumed moments (accuracy 0.42 vs 0.48, concordance 0.70, donor agreement
0.80; pool 60, 3 donors per item) gives:

| Goal | n needed (provisional) |
|---|---|
| Detect a 10-point harm, 80% power | about 200 |
| Establish "no harm beyond ±10 points" (TOST), 80–90% power | about 250–300 |
| n = 100 | 45–53% power for a 10-point effect; 26–29% for equivalence |

**n=100 is not enough for the claims we care about.** These figures rest on
assumed moments; the pilot replaces them.

## 5. What each arm can and cannot establish

| Arm / contrast | Establishes | Cannot establish |
|---|---|---|
| natural vs dropped (C1) | whether well-formed wrong content harms, at this model and task | Donor length differs from L, so a pure length effect is not excluded (sensitivity analysis (d)). Says nothing about adversarial caches. |
| resized vs natural (C2) | the causal size of the resize artifact with donor identity fixed | which part of resizing does the damage (zeros, gap or truncation); C3 and C4 split that |
| zero tail vs real (C3) | whether zero slots harm even correct content (the mechanism) | the dose-response in Z (only 512 tested); other models |
| pos gap vs manual (C4) | whether a positional discontinuity alone harms | gaps other than 512; gaps inside the cache (fan-in) |
| manual vs real (C5) | whether the manual decode path is equivalent | — |
| real vs natural (C6) | whether specific content matters, per route | **Not content-matched to text.** The KV cache holds the donor's passages, question, Reasoner and Verifier; the text arm holds only the donor's Verifier text. A content-matched control is proposed in section 8, not in this pilot. |
| neutral vs original prompts | whether the sole-route result depends on false prompt claims | "May or may not contain" wording could itself make the receiver more sceptical of a real cache. Compare within a prompt set only. |
| KV vs text DiD (C7) | relative harm of wrong KV vs wrong text, with the same donors | the content mismatch above; also the two channels' receiver messages differ slightly (see the prompt manifest), which is why C7 compares each channel against its own no-relay arm |

The pilot establishes nothing about other models (Mistral, Qwen3), the
fan-in, RLM+KV, compressed configs or other tasks.

## 6. Predictions (recorded before running)

From Phase 0 (observational, Qwen2.5, n=100). Each prediction is stated so
that it could fail.

| Contrast | `passages` | `nopass` |
|---|---|---|
| C1 natural − dropped | about 0 (within ±10) | negative but small (−5 to −15) |
| C2 resized − natural | clearly negative (−15 to −35) | clearly negative |
| C3 zero tail − real | large negative (−30 or more; the CPU probe predicts collapse) | large negative |
| C4 pos gap − manual | about 0 | about 0 |
| C5 manual − real | 0, identical outputs | 0 |
| C6 real − natural | small (0 to +10) | large positive (+25 or more) |
| C8 real − dropped | about 0 | large positive (+25 or more) |
| C7 KV − text harm | wrong KV no more harmful than wrong text | open |

`neutral_nopass`: **open.** If C8 and C6 stay large, the sole-route result
is not a prompt artifact. If they shrink sharply, the original nopass prompt
was doing part of the work.

## 7. Pilot gates (before any confirmatory run)

1. `analyze_phase1.py` exits 0 on all four runs.
2. C5: raw answers identical on 20/20 per setting. If not, C4 uses only the
   manual control, and I investigate why the paths differ before anything
   else.
3. I read the raw final answers for real, natural, zero tail and pos gap in
   every setting. Any corruption signature in real or natural is a bug
   until shown otherwise.
4. If zero tail does **not** degrade the 7B model, the Phase 0 mechanism
   explanation is in doubt. That gets reported, not explained away.
5. `power_sim.py --from_analysis` on the pilot moments, for the primary
   contrasts, gives the confirmatory n and pool size. The final choice is
   yours.

## 8. Not in this pilot (needs separate approval)

- **Content-matched control** (the reviewers' main confound). Proposed arm:
  relay the donor's *full transcript* as text (passages, question, Reasoner
  and Verifier text). Its content then matches the wrong KV cache's,
  without changing which donor is used. Restricting the KV side to
  "reasoning only" is not possible: those tokens' K/V were computed while
  attending to the donor's passages, so slicing them off does not remove
  that information.
- Mistral-7B and Qwen3-8B: the zero-slot contrast across architectures (the
  QK-norm question; see `VERIFICATION_NOTES.md`).
- Fan-in `kv_audit_mismatched_natural` and RLM `kv_audit_mismatched_natural`
  are implemented and unit-tested, not piloted.
- The confirmatory n, from the power analysis.

## 9. Commands (you run these; each makes its own `run_<timestamp>` folder)

From the repo root, on the GPU machine. Four separate invocations keep one
KV donor pool in memory per process (about 5–7 GB of CPU RAM each).
Estimated total: about 2.5–3.5 GPU-hours on the RTX 4090, in the order
listed. The zero-tail arm will be slow if outputs degenerate up to the
1536-token cap.

**P1 · passages:**

```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path profiles/run_20260904_115736/qwen_hotpotqa.json --n_samples 20 --audit_pool_size 20 --donor_assignment balanced --n_donor_replicates 3 --audit_donor_seed 0 --audit_pad_len 512 --audit_gap_len 512 --output_dir results/phase1_pilot/passages --configs A A_audit_dropped A_audit_real_manual_decode A_audit_real_zero_tail A_audit_real_pos_gap A_audit_mismatched A_audit_mismatched_natural A_audit_mismatched_natural__d1 A_audit_mismatched_natural__d2 text_agent text_agent_audit_dropped text_agent_audit_mismatched text_agent_audit_mismatched__d1 text_agent_audit_mismatched__d2
```

**P2 · nopass:**

```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path profiles/run_20260904_115736/qwen_hotpotqa.json --n_samples 20 --audit_pool_size 20 --donor_assignment balanced --n_donor_replicates 3 --audit_donor_seed 0 --audit_pad_len 512 --audit_gap_len 512 --output_dir results/phase1_pilot/nopass --configs A_nopass A_nopass_audit_dropped A_nopass_audit_real_manual_decode A_nopass_audit_real_zero_tail A_nopass_audit_real_pos_gap A_nopass_audit_mismatched A_nopass_audit_mismatched_natural A_nopass_audit_mismatched_natural__d1 A_nopass_audit_mismatched_natural__d2 text_agent_nopass text_agent_nopass_audit_dropped text_agent_nopass_audit_mismatched text_agent_nopass_audit_mismatched__d1 text_agent_nopass_audit_mismatched__d2
```

**P3 · neutral_nopass:**

```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path profiles/run_20260904_115736/qwen_hotpotqa.json --n_samples 20 --audit_pool_size 20 --donor_assignment balanced --n_donor_replicates 3 --audit_donor_seed 0 --output_dir results/phase1_pilot/neutral_nopass --configs A_neutral_nopass A_neutral_nopass_audit_dropped A_neutral_nopass_audit_mismatched_natural A_neutral_nopass_audit_mismatched_natural__d1 A_neutral_nopass_audit_mismatched_natural__d2 text_agent_neutral_nopass text_agent_neutral_nopass_audit_dropped text_agent_neutral_nopass_audit_mismatched text_agent_neutral_nopass_audit_mismatched__d1 text_agent_neutral_nopass_audit_mismatched__d2
```

**P4 · neutral_passages:**

```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path profiles/run_20260904_115736/qwen_hotpotqa.json --n_samples 20 --audit_pool_size 20 --donor_assignment balanced --n_donor_replicates 3 --audit_donor_seed 0 --output_dir results/phase1_pilot/neutral_passages --configs A_neutral A_neutral_audit_dropped A_neutral_audit_mismatched_natural A_neutral_audit_mismatched_natural__d1 A_neutral_audit_mismatched_natural__d2
```

**Analysis** (CPU, after each run):

```
python docs/reassessment/phase1/analyze_phase1.py results/phase1_pilot/passages/run_<ts> results/phase1_pilot/nopass/run_<ts> results/phase1_pilot/neutral_nopass/run_<ts> results/phase1_pilot/neutral_passages/run_<ts> --out results/phase1_pilot/phase1_analysis.json
```

Then, for example:

```
python docs/reassessment/phase1/power_sim.py --from_analysis results/phase1_pilot/phase1_analysis.json --setting nopass --x kv:mismatched_natural --y kv:dropped
```

Each run is resumable with `--resume_dir results/phase1_pilot/<setting>/run_<ts>`.
The pools are rebuilt on resume; with greedy decoding they come out
identical.
