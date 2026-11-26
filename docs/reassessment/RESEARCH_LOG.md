# Research log

What we discussed and decided, and why. Newest first. Results with numbers
live in `RESULTS_LOG.md` (referenced as R-xxx). Designs live in
`DELIVERABLE_1_AUDIT_AND_ROADMAP.md`, `PHASE1_PILOT_SPEC.md` and
`NEW_DIRECTIONS.md`.

---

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
