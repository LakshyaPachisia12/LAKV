# New observations and methods (2026-11-25)

Status labels:
- **built**: implemented and CPU-tested (`pytest tests`: 242 passed).
- **design**: specified, no code yet.

Novelty labels follow `LITERATURE_COMPARISON.md`. "Not found" means a
negative search result, not proof that the idea is new.

## The enabling tool: masking instead of zeroing (built)

`lakv/span_mask.py` hooks each attention module so that chosen layers
either ignore a range of relayed key slots (bias −∞) or re-weight it
(finite bias β).

Verified on CPU (sdpa and eager) by `tests/test_span_mask.py`:
1. Masking the relayed span in every layer gives exactly the output of the
   receiver with no cache at the same positions.
2. Masked layers are invariant to the cache contents (real, zeros or noise
   give the same output).
3. Unmasked zero slots change the output; masked ones do not.
4. `generate()` with the hook gives the same tokens as a manual greedy
   loop.

Prior art: blocking attention edges is an established interpretability
intervention ("attention knockout", Geva et al. 2023). We must cite it and
cannot claim the technique. What is ours is using it as the control in
relay audits, where zero-filling is known to be confounded (Phase 0).

## Methods

### M1. "Mask, don't zero" for layer-selected relay (built: `C_mask`, `D_mask`)

- **Change.** Dropped layers get placeholders that are masked out of
  attention, instead of zero K/V that soak up attention. Same bytes as
  `C`/`D`.
- **Prediction (untested).** Recovers part of `D`'s loss versus `A`.
  Strongest on Mistral, where `D` lost 30.5 F1 points and zero slots
  collapse the model.
- **Baselines:** `C`/`D` (zeros), `*_nearest`, `*_interpolate`, and `A`
  (upper bound).
- **What it can establish:** whether the layer-selection cost was partly a
  zero-slot artifact. It cannot establish that the dropped layers carried
  nothing useful; it only removes the harm of the placeholders.

### M2. Relay-contrastive decoding (design)

- **How it works.** At the final hop, two streams share the same cache:
  - relay visible: logits l_r;
  - relay masked: l_m. With all layers masked, this is the exact no-relay
    counterfactual at the same positions, and the cache is not recomputed.
- **Decode:** l = l_m + w·(l_r − l_m).
  - w > 1 amplifies the relay (useful when it is the only route).
  - w < 1 hedges against a bad relay.
  - The adaptive version sets w from JSD(l_r, l_m), as in AdaCAD.
- **Prior art:**
  - CAD (Shi et al., NAACL'24) and AdaCAD do this for *text* context.
  - Not found for relayed KV.
- **Honest scope:**
  - The idea is channel-agnostic: CAD on the text transcript is the
    matching baseline.
  - The KV-specific advantage is that the counterfactual is exact and
    cheap (no second prefill).
  - It is a robustness or accuracy method, not a KV-beats-text argument.
- **Cost:** two decode streams over a short answer (a few dozen tokens) at
  the final hop only.

### M3. Receiver-side relay gate (design; now concrete)

- **The gate:** a per-input bias β on the relayed span, chosen from
  receiver-side signals:
  - JSD(l_r, l_m) at the first answer token;
  - attention mass on the relay;
  - a small probe on hidden states.
- **Training and test data:** the audit conditions (real,
  mismatched-natural, zero tail, masked).
- **Run N3 first.** If the real and mismatched dose-response curves do not
  separate in β, no gate can work, and we stop.
- **Prior art:** CacheBack is sender-side. 2610.22026 (per its summary)
  reports that an oracle per-token router earns nothing. So the bar is
  beating the best *fixed* β, not just β=0.

## New observations

### N1. Layer necessity and sufficiency map of the relay (design; infrastructure built)

- **Necessity:** with the real relay, mask the span in one band of 4
  layers at a time.
- **Sufficiency:** mask everywhere *except* that band.
- Run on Qwen2.5, Mistral and Qwen3; HotpotQA, with passages and without.
- **Question:** where does the receiver actually read the relay?
- **Follow-up:** do the calibration profiles keep those layers? This
  connects to Finding 7: confident calibration that is wrong would show up
  as a mismatch between the two.
- **Prior art:** 2610.22026 localised the same question by substitution on
  a toy probe (1.5B), finding keys "dead". Ours uses masking (no dilution
  confound), a real multi-hop task and 7–8B models.

### N2. Segment decomposition: evidence or reasoning? (design; segment logging built)

- Every hop now logs `relay_segments`: the key-slot ranges of
  `reasoner_prompt` (system prompt + passages + question), `reasoner_gen`,
  `verifier_prompt` and `verifier_gen`.
- **Experiment:** mask one segment at a time in the final hop, for real and
  mismatched-natural caches.
- **Questions:**
  - Does the Finalizer use the relayed *evidence* or the relayed
    *reasoning*?
  - Is wrong-cache harm caused by the donor's passages or by its
    reasoning?
- This answers all three reviewers' content-mismatch confound **inside**
  the KV channel, as a complement to the text-transcript control.
- Novelty: not found.
- **Caveat:** later segments were computed while attending to earlier ones,
  so masking `reasoner_prompt` does not remove its influence that is
  already absorbed into `reasoner_gen`'s K/V. The experiment measures
  *direct* reading only.

### N3. Reliance dose-response curves (design; bias built)

- Sweep β ∈ {−∞, −4, −2, −1, 0, +1, +2} on the whole relayed span, for
  real, mismatched-natural and passage-hidden caches.
- **Questions:**
  - Is reliance graded or a threshold?
  - Does down-weighting hurt a real relay less than it removes
    wrong-relay harm? If so, a fixed β is already a cheap robustness
    method.
- **Prior art:** PASTA steers attention towards highlighted *prompt* text.
  Not found for relayed caches or robustness.

### N4. Zero-key mechanism, explaining published data

- Measure attention mass on a zero block, by layer and head, for each 7B
  model.
- Cheng et al.'s Table 1 shows the same architecture split without
  explaining it: zero arm 0/500 on Mistral-Nemo and phi-4, but not on
  Qwen3.
- **Causal check:** a zero tail that is masked versus one that is not, in
  one model (already a unit-tested contrast).

## Content-matched text control (built: `text_transcript`)

- The receiver gets the whole upstream transcript as text: the Reasoner's
  input with passages, plus every earlier response. Under `mismatched`, it
  gets the donor's transcript.
- This matches what a relayed cache contains, which is the confound all
  three reviewers named.
- Config names compose as for `text_agent`, e.g.
  `text_transcript_nopass_audit_mismatched__d1`.
- Pools now store a `transcript` per entry.
- **Formatting difference, disclosed:**
  - The transcript says "Input given to the Reasoner:", and so on.
  - The KV cache also holds the system prompts and chat-template tokens,
    which the transcript does not include.

## GPU commands (none run yet; the user runs them)

M1, Qwen2.5, n=100 (about 1–1.5 h):
```
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path profiles/run_20260904_115736/qwen_hotpotqa.json --n_samples 100 --output_dir results/mask_vs_zero/qwen25 --configs A C C_mask D D_mask
```
M1, Mistral, n=100 (the strongest test):
```
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset hotpotqa --profile_path profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json --n_samples 100 --output_dir results/mask_vs_zero/mistral --configs A C C_mask D D_mask
```
Qwen3 (`profiles/run_20260909_141104/qwen3-8b_hotpotqa.json`) follows the
same pattern.

Masked control and transcript control: add `A_audit_masked`,
`A_nopass_audit_masked`, `text_transcript`, `text_transcript_nopass`,
`text_transcript_audit_mismatched` and `text_transcript_nopass_audit_mismatched`
to the pilot runs. The mismatched arms need `--donor_assignment balanced`.

**Analysis:** `python -m lakv.stats <experiment_results.json> D D_mask`,
and the same for C vs C_mask and A vs D_mask. Check the raw `raw_answer`
and `hop_texts` before trusting any number.

N1–N3 need a sweep runner (`scripts/relay_mask_sweep.py`), not yet built.
They should come after M1, because M1 checks that masking behaves as the
unit tests say on real 7B bf16 models.
