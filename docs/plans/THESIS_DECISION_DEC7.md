# Thesis decision: is "prefix consistency" the paper's contribution?

Written 7 Dec 2026, as the follow-up to `CRITICAL_REVIEW_DEC7.md`. It tests the prefix-consistency hypothesis proposed
there against our own data and the literature, compares it with alternatives, and recommends a thesis, the minimum
experiments, and a roadmap.

**Verdict in one paragraph:**
- **Prefix consistency does not survive our own data.** Two interventions that fix the fan-in loss make the cache
  *less* like any prefix the receiver could compute, yet both work:
  - right-aligned positions, which put two tokens at the same position;
  - a +1 or +2 logit bias on the far child's block.
  A thesis our own controls already refute would be torn apart by reviewers.
- **The observations still share a common layer.** Every failure we have is visible in how the receiver's softmax
  divides its attention, except delegation, which is not.
- **Recommended thesis:** an *allocation vs value* decomposition of relay error, with the zero-fill result as its
  sharpest, closed-form instance.

---

## 1. Do masking, fan-in position and delegation share one mechanism?

### 1.1 Test prefix consistency against what we already have

Definition, made precise: a relayed cache $C$ over tokens $x$ is *prefix-consistent* for receiver $R$ if $C$ equals the
cache $R$ would compute for $x$ at the same positions. The thesis predicts that accuracy loss grows with the distance
from consistency, and that fixes work by restoring consistency.

| Observation | Is the fix more consistent? | Does the fix work? | Verdict |
|---|---|---|---|
| Zero-fill → mask | Yes: an absent slot is consistent with "never sent" | Yes (+19, +27) | Consistent with the thesis |
| Fan-in concat → right-aligned | **No.** Two tokens share each position, which no forward pass produces | **Yes**, = text (R-013, R-016) | **Contradicts** |
| Fan-in concat → logit bias +1/+2 | **No.** Adds logits no forward pass produces | **Yes**, +10/+13 (R-013, n = 100, not Holm-significant) | **Contradicts** |
| Fan-in bias +4 | Even less consistent | Over-corrects: the near child is now under-read (48.1 → 11.1) | Explained by allocation, not consistency |
| Fan-in re-encode | Partly restores consistency (conclusions recomputed) | Yes (49.0) | Consistent with both |
| Delegation answer-only | No (detached from its context) | Loses 17 to text | Consistent with the thesis, untested fix |

**Conclusion.** Prefix consistency is sufficient for success (the chain) but not necessary (right-aligned, bias). As a
general law it is false on our own data. Calling it the thesis would be forcing the observations into one story.

### 1.2 What the observations do share: how the softmax divides attention

Write one attention head's output at the receiver's query as $o = \sum_i p_i v_i$, with $p = \mathrm{softmax}(\ell)$.
Compare the relayed condition (primed) with a reference in which the receiver attends over the same information in
the form it was trained on (content-matched text):

$$o' - o \;=\; \underbrace{\sum_i (p'_i - p_i)\, v_i}_{\text{allocation error } A} \;+\; \underbrace{\sum_i p'_i\,(v'_i - v_i)}_{\text{value error } V}$$

(exact for matched token sets; zero slots and extra keys enter $A$ as keys with $v = 0$ or as missing terms).

| Failure | Which term | Evidence we already have |
|---|---|---|
| **Zero-fill** | **A**: mass moves to keys whose $v = 0$ | Zero K and V (`causal_audit.zero_kv`), so the head output is *exactly* the masked output times $Z/(Z+m)$ (§2). Measured capture 2.3–4.4x on non-QK-norm models. |
| **Fan-in concat** | **A**: mass moves away from the far block | Two allocation-only interventions (positions, logit bias) fix it; the bias over-corrects symmetrically; the far child is answered as "missing" (abstention, R-019). |
| **Chain, full cache** | A ≈ 0 and V ≈ 0 | = content-matched text within ±2 points (R-019). |
| **Delegation answer-only** | Probably **V** | The answer span is short, recent and next to the query, so there is no allocation reason to under-read it. Its K/V were computed against passages the root never sees. Errors are near-miss copies (1999 → 1993), the signature of reading a slightly wrong value. **Not yet measured.** |

This decomposition is not forced: it is an exact identity, and it predicts a **difference** between failures instead of
one cause for all of them:
- **Allocation errors** can be repaired at the softmax for free (mask, re-position, bias), with no recomputation.
- **Value errors** need recomputation or the missing context (re-encode, or send the prefix).

That split is a design rule. It is also falsifiable: if delegation turns out to be an allocation error, or zero-fill a
value error, the account is wrong.

---

## 2. The zero-fill result in closed form

With $m$ zeroed slots (K = 0 and V = 0) and real keys with logits $\ell_i$ and partition $Z = \sum_i e^{\ell_i}$:

$$\text{mass on zeros} = \frac{m}{m+Z}, \qquad o_{\text{zeroed}} = \frac{Z}{Z+m}\; o_{\text{masked}}.$$

**Consequences:**
1. Zero-filling never "misdirects" attention to content. It **damps** each head's output by $Z/(Z+m)$, exactly. Masking
   is the $m \to 0$ case.
2. Whether a head is damaged depends on one quantity: $\log Z - \log m$, i.e. where 0 sits in the head's logit
   distribution.
   - Heads whose real logits are mostly negative (Z small) are switched off: Qwen2.5 layers 4–5 at 0.99 capture means
     those layers' attention output is scaled to 1%.
   - Heads with large positive logits shrug it off.
3. Architecture dependence becomes a measurable property: the distribution of $\log Z$ per head. QK-norm fixes the norms
   of q and k and lets the model learn large logit scales. The 7 models we measured line up with it (QK-norm 0.11–0.84x,
   no QK-norm 2.3–4.4x).
   - **This is correlational across families.** We cannot remove QK-norm from a trained model.
4. Random (moment-matched) fill differs in kind: $v \neq 0$, so it adds a value error on top. That fits it being worse
   than zeroed in every audit we ran.
5. **Prediction for other people's results:** Cheng et al. (2608.04893) zero *all* cache entries and report Mistral-Nemo
   and phi-4 at 0/500 while Qwen3 is not at zero, without a mechanism. Nemo and phi-4 have no QK-norm and Qwen3 does, so
   our account predicts exactly that split.
   - Caveat: their Table 1 cells were read from a summary. Verify that those cells are the zero arm before citing.

**What is new versus what is algebra:**
- The identity in (1) is elementary.
- The contributions are: (a) showing it is *the* mechanism of a failure seen in published audits and in
  layer-reconstruction pipelines; (b) the per-head log-partition measurement and its architecture split; (c) a
  prospective, pre-registered prediction on models not yet run; (d) the fix (mask) with its exactness argument.
- Related: APE (2502.05431) already corrects a LogSumExp inflation when parallel contexts are merged, and ValueDiff
  (2609.23314) reports weaker sinks in QK-norm models. See §5 for the literature check on this specific point.

---

## 3. Competing theses, evaluated

| Thesis | Novelty | Feasible by 4 Jan | Expected impact | Reviewer appeal | Main risk |
|---|---|---|---|---|---|
| **A. Prefix consistency** | Medium (close to CacheBlend's deviation idea) | Yes | — | Looks unifying at first | **Refuted by our own fan-in arms** (§1.1) |
| **B. Allocation vs value decomposition of relay error** (recommended) | Medium-high: the identity is simple; using it to classify relay failures and match each to a fix class is new | Yes: mostly measurements on existing arms plus 2 new arms | High: one framework, three topologies, prescriptive | High: principled, falsifiable, gives a protocol | Delegation may not separate cleanly; the measurement needs a same-token reference |
| **C. Absent ≠ zero: softmax dilution** (strongest alternative) | High for the KV/audit community, if §5 finds no prior statement | Yes: mostly done; needs the logit probe and a prospective model test | High within its scope; also corrects published audits | High: crisp, closed-form, predicts others' results | Narrower paper; "zero-ablation is off-distribution" folklore; the fan-in and delegation results become secondary |
| D. Recency / RoPE distance explains relay failures | Low: APE, Peng et al. and PCW cover it | Yes | Medium | Low | Explains fan-in only |
| E. Missing evidence, not channel (message text vs content-matched) | Medium: explains Latent-Agents-Lie's gap (their text = commitments only) | Done | Medium | Medium | A control, not a thesis |

B contains C as its sharpest case, so choosing B does not give up C. If the decomposition measurement fails or is
ambiguous, fall back to C with fan-in as a second, allocation-type finding.

---

## 4. Literature: overlap and room to go beyond (read today; partial reads, see notes)

| Work | What it establishes | Overlap with us | How we go beyond |
|---|---|---|---|
| **APE**, Yang et al., ICLR 2025 (2502.05431) | Parallel-encoded contexts lose accuracy from attention misalignment (sink-like anomalies at initial tokens, dispersed attention). Training-free fixes: shared prefix, lower temperature, LogSumExp scaling. Reuses positions. | Fan-in allocation story; LSE correction is a cousin of our partition analysis. | Agent fan-in with generated reasoning; **shared-end vs shared-start** test (§6, X3); abstention evidence; logit-bias over-correction symmetry. |
| **Parallel-Synthesis**, Liu et al. 2026 (2606.14672) | Re-rotates branch keys to a **shared start position**, then needs a learned mapper plus LoRA ("cache calibration alone is insufficient"). Qwen3-14B, 9 datasets, 3–5 branches. Matches text on 7/9. No analysis of why concat fails. | Fan-in fix family. | Our training-free shared-**end** alignment matches text without training (Qwen2.5, n = 300). If shared-start fails where shared-end works, that explains why PS needed training. **Strong opportunity**, but a weaker model and fewer branches than theirs. |
| **When Latent Agents Lie**, Brito & Baquero 2026 (2606.28958) | Latent beat "matched text" on Qwen3-4B (0.338 vs 0.231 EM, McNemar p = 0.14, not significant). Their text branch carries only the specialists' visible commitments. | Cache vs text. | Our content-matched control explains their gap as missing evidence (thesis E). Cite as consistent with our account. |
| **Cheng et al.** 2026 (2608.04893), "When Does Latent Communication Pay?" | Zero / mismatched / random audits across LatentMAS, KVComm, C2C. Zero arm = all entries zeroed. Nemo and phi-4 collapse, Qwen3 does not (to verify). No mechanism offered; they note an all-zero block is out of distribution. | The audit design, the zero arm. | Mechanism and closed form for their unexplained split (§2); the masked arm as the correct null. |
| **ValueDiff** (2609.23314) | QK-norm, gated attention and softcapping give weaker attention sinks; sink-based eviction fails on QK-norm models. | Supports the QK-norm split. | Zero keys as competitors for the partition function, and the per-head prediction. |
| CacheBlend; Peng et al. (2611.06397); Huang et al. (2611.29107) | Non-prefix KV reuse has deviation; repair budget; cross-worker attention loss. | The value-error side (delegation); fan-in. | Classifying when recomputation is needed (value error) vs not (allocation error). |
| §5 search on zero-key dilution | See §5. | | |

---

## 5. Is "zero-fill = softmax damping" already published?

From a search and full-text reads on 7 Dec. Classic papers were cited from memory by the search agent; re-check
before citing.

**Already known, so do not claim it:**
- **The algebra.** One zero key plus zero value is Miller's "softmax off by one" (2023) and PyTorch's
  `MultiheadAttention(add_zero_attn=True)`. Our $Z/(Z+m)$ is the same thing with $m$ slots. Present it as a one-line
  derivation.
- **"Zero ablation is off-distribution."** Standard in interpretability: Zhang & Nanda 2309.16042, Heimersheim & Nanda
  2404.15255, causal scrubbing, Li & Janson 2409.09951. Geva et al. 2304.14767's attention knockout (logits set to −∞)
  is the precedent for masking.
- **Zeroing KV slots hurts more than neutral filler.** Shown empirically, with no mechanism, by **2605.30574** ("Probing
  the Prompt KV Cache", Qwen3 / Gemma 3 / Llama 3).

**Not found anywhere (moderate confidence):**
- Predicting the harm per head from $\log Z$ vs $\log m$.
- Measuring per-layer attention mass on zero slots.
- **The QK-norm split.** ValueDiff (2609.23314) and the QK-norm logit-growth papers (Dehghani et al. 2302.05442, Wortsman
  et al. 2309.14322) make it plausible; none test it.
- An explanation of Cheng et al.'s split, or of 2605.30574's results.

**A tension to resolve, which is also an opportunity:**
- 2605.30574 finds zeroing collapses **Qwen3** too.
- Our account separates two harms:
  1. **Information loss**, which any removal causes. Zeroed ≈ masked ≈ absent.
  2. **Damping**, extra and only where $Z$ is small (no QK-norm).
- Their zeros replace the receiver's *own prompt scaffold*, so on Qwen3 they mostly remove information. Our data agree:
  on Qwen3, zeroed = no cache (200/300 identical answers) and masked = unmasked (63 → 63).
- The prediction to test is **zeroed ≈ masked on QK-norm models and zeroed ≪ masked without QK-norm**. That is stronger
  than "zeros hurt", and it reconciles their result with ours.

**Analogues to cite:**
- "Quantized Keys Steal Attention" (2605.26266): the same partition-mass reasoning for quantization noise.
- APE's LogSumExp correction.
- Gated attention (2505.06708): zero-fill is a forced, input-independent version of a "do nothing" gate.
- Gu et al. 2410.10781: sinks as key biases with no value contribution.
- Fesser et al. 2606.08105: "nop" sinks.
- 2610.22026: augment the cache, don't substitute.

**Net novelty of thesis C:** the derivation is known, but the measured per-head mechanism, the architecture law, the
prospective test and the reconciliation of two published results are not. That is enough for a solid contribution if
framed modestly. It is not enough to sell "we discovered zero-fill is damping".

---

## 6. Experiments to establish causality and separate the hypotheses

Ordered by value per GPU-hour. "Kill" means what result would refute the thesis.

### X1. Logit probe: verify the closed form and measure log Z per head (cheap, decisive for §2)
- **Do:** extend `scripts/attention_mass.py` to record pre-softmax logits at the receiver's last prompt token (eager
  attention; hook in the attention forward). Per head, compute $\log Z$ over real keys and the predicted capture
  $m/(m+Z)$.
- **Compare:** predicted capture from the **intact** run with measured capture in the **zeroed** run, layer by layer. They
  agree exactly at layer 0. The divergence at higher layers measures how the damping compounds through depth, which is
  itself a result.
- **Cost:** half a day of code, under 1 GPU-hour for 7 models at n = 20.
- **Kill:** if measured capture at layer 0 differs from $m/(m+Z)$, the zeroed operator is not what we think. That would
  be a bug, not a refutation.

### X2. Prospective architecture test (cheap; the strongest reviewer evidence for §2)
- **Pre-register before running:** for each new model, predict capture ratio > 1.5 without QK-norm and < 1 with
  QK-norm, from the architecture alone.
- **Candidates (open weights, fit on 24 GB; check each config.json for QK-norm before registering):** Phi-4-mini-instruct
  and Falcon3-7B-Instruct (expected: no QK-norm); OLMo-2-1B (QK-norm); Gemma-3-4B-it (QK-norm, gated, may fail like
  Llama).
- **Cost:** about 15 min each.
- **Kill:** two or more wrong predictions.

### X3. Fan-in: shared-end vs shared-start, plus an attention-mass probe (cheap-moderate; separates D from B, and goes beyond PS)
- **New strategy `left_aligned`:** every child starts at the same position, as Parallel-Synthesis and APE do. Ours
  (`right_aligned`) has every child end at the same position.
- Distance-to-query allocation predicts right > left. Pure position reuse predicts left ≈ right.
- Add per-block attention mass for concat / right / left / bias_b2 / text-ids.
- Predicted: accuracy by child group tracks each block's share of mass.
- **Cost:** about 2 h of code, about 1.5 GPU-hours (Qwen2.5, n = 100 reusing saved children; n = 300 if it is the
  headline).
- **Kill:** left ≈ right, *and* block mass does not track child-group accuracy.

### X4. Delegation: allocation or value? (cheap; tests the decomposition's boundary)
- **Arms:**
  - `real_prefix` (splice the child's prompt and answer);
  - `text_bare` (answer as text with the splice's bare framing);
  - attention mass on the answer span in cache vs text.
- **Prediction:** mass similar (allocation fine); `real_prefix` closes most of the gap (value error fixed by context);
  `text_bare` ≈ text (framing irrelevant).
- **Cost:** half a day of code, about 2 GPU-hours.
- **Kill:** cache mass on the answer span far below text's, which would make delegation an allocation error. That is
  fine for the decomposition but changes the story.

### X5. The decomposition measurement (moderate; the central figure for thesis B)
- For each condition, compute per-layer $\|A\|$ and $\|V\|$ at the receiver's query, against a same-token reference:
  - chain: B1 content-matched;
  - fan-in: `fanin_text_ids`;
  - delegation: `text_bare`.
- **Plot:** accuracy loss vs ($\|A\|$, $\|V\|$) per condition.
- **Prediction:** zeroed and fan-in concat sit high on A and low on V; delegation answer-only high on V; chain at the
  origin; fixes move points toward the origin along the predicted axis.
- **Cost:** 1–2 days of code, about 3 GPU-hours at n = 50.
- **Risks:**
  - The references differ in token count (zeros and duplicates), so define A over the shared tokens and report the extra
    keys' mass separately. That is exactly the zero-fill capture term.
- **Kill:** delegation and fan-in land on the same axis.

### X6. Damping curve (uses the queued C1 dose grids; cheap)
- The c1_dose grids (queue 2 steps 16, 19, 20) give accuracy vs fraction zeroed (masked and unmasked) on 3 models.
- Combine with X1's per-model capture at each dose, and plot accuracy against **predicted mean damping**, not against
  dose.
- **Prediction:** the three models collapse onto one curve. That is "the model does not matter, the damping does".
- **Cost:** the dose grids are already queued; X1 at 4 doses.
- **Kill:** curves stay separate by model at equal damping.

### Not now
- Cross-fine-tune agents, 14B AWQ, 3-child fan-in: paper-2 or nice-to-have.
- A learned repair (PS-style mapper): out of scope before 4 Jan.

---

## 7. A concrete technical solution: a training-free relay protocol

Our findings turn into a short protocol, a **relay contract**, that a sender and receiver can follow. Each rule is
backed by an experiment.

1. **Absent ≠ zero.** Every slot or layer that is not sent is masked out of the receiver's attention, never filled.
   - Masking is *exactly* equivalent to not having the slot (§2), and costs nothing.
   - Evidence: R-004 to R-007; X1, X6.
2. **Align by distance to the query.** When several caches arrive, re-rotate each so it ends just before the receiver's
   prompt (shared-end).
   - Evidence: R-013, R-016; X3 versus shared-start.
3. **Send context, or re-encode.** A span relayed without the context it was computed in (an answer region) has value
   error. Either send its conditioning prefix, or relay it as text when it is short (re-encoding a 20-token answer
   costs nothing).
   - Evidence: R-020; X4.
4. **Check allocation before trusting a relay (optional).** At the receiver's first query, the mass on the relayed
   block is a free, label-free signal. Flag it if it falls below a model-specific floor.
   - Only claim this if X3 and X4 show mass predicts errors; otherwise leave it out.

**Implementation:** one function, `relay(cache_blocks, policy)`, in `lakv/` that applies rules 1–3. Most parts exist:
- `span_mask` for rule 1;
- `right_aligned_extra_shifts` for rule 2;
- `splice_child_kv(answer_only_from=0)` for rule 3.

Evaluate the protocol once per topology against naive relay and text: chain zero-dropped layers, fan-in, delegation.
That gives the paper a method section and a single "naive vs contract vs text" results table. Cost: about 2 days of
code; the GPU runs mostly reuse the arms above.

**Feasibility vs reviewer appeal:**
- A training-free protocol with one rule per failure type, each tied to a mechanism, answers "empirical extension"
  directly.
- It is honest about scope: same-model agents, 7–8B, multi-hop QA.

---

## 8. Recommendation

### Central thesis (recommended)
> **KV relay fails in two distinct ways: it misallocates the receiver's attention, or it delivers values computed in
> the wrong context. Allocation failures, which include zero-filling (an exact softmax damping whose severity is set by
> the head's log-partition and splits by QK-norm) and multi-source position effects, can be repaired at the softmax
> for free. Value failures need the missing context or recomputation.** A content-matched control shows that when
> neither failure occurs, a relayed cache is equivalent to text at a fraction of the prefill.

### Strongest alternative
> **Absent is not zero:** zero-filling a KV cache is an exact, architecture-dependent damping of attention, predictable
> from intact logits. It explains the unexplained architecture split in published latent-communication audits, and
> masking is the exact fix.

This is narrower and more certain. Choose it if X5 fails or runs out of time.

### Minimum experiments to validate the recommended thesis
1. **X1** logit probe: the closed form plus log Z per head (under 1 GPU-hour).
2. **X2** prospective architecture test, pre-registered (about 1 GPU-hour).
3. **X3** shared-end vs shared-start, plus block attention mass (about 1.5 GPU-hours).
4. **X4** delegation allocation vs value arms (about 2 GPU-hours).
5. **X5** decomposition figure (about 3 GPU-hours; the figure that makes it a framework).

Total: about 9 GPU-hours plus about 4–5 days of code. **X6** comes free with the queued dose grids.

### Roadmap

| Dates | Work | Type |
|---|---|---|
| 7–9 Dec | Verify Cheng Table 1 and the §5 literature; pre-register X2; build X1 + X3 (code) | CPU |
| 9–11 Dec | Run X1, X2, X3 (insert into the queue after the MuSiQue check); build X4 | GPU ~3 h |
| 11–14 Dec | Run X4; build X5 and the `relay()` protocol function | GPU ~2 h |
| 14–18 Dec | Run X5 and the protocol table; decide B vs C on X5's outcome (decision rule: delegation and fan-in on different axes → B, otherwise C) | GPU ~5 h |
| From 9 Dec, in parallel | **Write** the method (decomposition, closed form, protocol) and related-work sections now; they do not depend on the outcomes | Writing |
| 18–28 Dec | Results, figures, discussion; cut old-protocol material | Writing |
| 28 Dec–4 Jan | Full pass, stats tables (`make_tables.py`), limitations | Writing |

### Claims to avoid explicitly
- **"Prefix consistency"** as a principle or law. Our own right-aligned and logit-bias arms refute it.
- **"QK-norm causes robustness."** Say: "is associated with, across 7 (or more) models, and is consistent with the
  log-partition mechanism". We cannot ablate QK-norm.
- **"Zero keys misdirect attention."** They damp it; V = 0 contributes nothing.
- **"We show zero-filling is softmax damping"** as a discovery. The algebra is softmax-off-by-one. Claim the measured
  mechanism, the architecture law and the predictions.
- **"Cache beats text"** on accuracy, or "the cache is faster" in wall time, except above a measured crossover length.
- **"Our fan-in fix is novel position sharing."** APE and Parallel-Synthesis reuse positions. Only "shared-end beats
  shared-start, training-free" is ours, and only if X3 shows it.
- **"Wrong is worse than none"** in the chain (withdrawn); "KV amplifies harm" (withdrawn).
- Anything about delegation beyond Qwen2.5 HotpotQA n = 100; anything about scale beyond 8B.
- Cheng et al.'s per-model zero-arm numbers until their Table 1 is read in full.
