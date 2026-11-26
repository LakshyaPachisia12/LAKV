# Literature comparison (status 2026-11-25)

Every entry is labelled with how it was read. No novelty claim in this file
is final.

**Labels:**
- **[full]** — main text read in full (Phase 0).
- **[partial]** — part of the text read verbatim; the rest via a model
  summary (2026-11-25 fetch).
- **[abstract/summary]** — abstract plus a model summary only.
- **[prior]** — from background knowledge, not re-read this session. Needs
  a full-text check before it is cited.

## Closest work

### Cheng et al., "When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches" (arXiv 2608.04893 v2) — [partial]

**Design**
- Arms: true / deranged (a within-batch permutation with no fixed point) /
  zero / no-relay.
- Claim: every arm delivers "identical geometry, meaning the same layer
  count, sequence length, and dtype".
- **How length is equalised for natural data is not stated** in the text
  read verbatim.
- Zero arm: "all cache entries zeroed". Per the summary, the zero-valued
  key slots stay in the attention normalisation. That would make their
  zero arm subject to the same dilution we measured, if confirmed.

**Coverage**
- Models: Qwen3-4B/8B/14B, Mistral-Nemo-12B, phi-4.
- Systems: LatentMAS, C2C, KVComm.
- Tasks: GSM8K, ARC-C, MedQA.
- 500 examples per arm per seed, 3–5 seeds.
- A **calibrated regime withholds sender-private information from the
  receiver**, so the relay is the only route to it.
- Key result (Phase 0 read): on Qwen3, deranged ≈ true (TOST-equivalent)
  and deranged ≥ no relay.
- No analysis of K vs V, layers, attention mass or position (summary); a
  position factorial is proposed as future work.
- Code: they report a released harness; no URL in the text read.

**Overlap with us**
- **High.** Same audit logic.
- Their calibrated regime is conceptually our sole route.
- Their Qwen3 null matches our Qwen3 null.

**Not covered by them** (as far as read)
- Same-model relay on Qwen2.5/Mistral, where zero slots are catastrophic.
- Construct validity of zero-filled or padded controls.
- Fan-in and RLM topologies.
- Prompt-truth controls.

**D5 read, 2026-11-25** (v2 HTML; §1–§7 verbatim, Appendices A–H summary
only):

- **Calibrated regime.**
  - Each example carries a synthetic registry of four entity→signal-word
    bindings. "The sender observes the registry, the receiver observes
    only the query."
  - Table 1, out of 500: true ≈ 425–500 and deranged ≈ 37–124, so
    **T−D = +61 to +91 points** across Qwen3-4B/8B/14B, Mistral-Nemo-12B
    and phi-4.
  - Under deranged, 64% of answers match the *donor's* label.
  - **So "content matters when the relay is the only route" is already
    shown by them**, on a synthetic task. Our HotpotQA passage-hidden
    result is a natural-data instance of the same claim, not a new claim.
- **Natural regime.** T−D is about 0 (−1.1 to +1.5 points) on GSM8K, ARC
  and MedQA.
- **Zero arm.**
  - Reported per model: Qwen3 gets 8–50/500 right; **Mistral-Nemo and phi-4
    get 0/500 in every seed**.
  - Zero is sometimes below deranged.
  - In the main text the paper says only that the zero control "may also be
    behaviorally nonneutral". It gives no mechanism and no attention-mass
    analysis. (The zero keys staying in the softmax comes from App. F.4,
    summary only.)
  - This is **independent evidence for our architecture-dependent
    zero-slot fragility**, which we can explain and they do not.
- **Geometry.** Deranged caches come from the same batch with a constant
  prompt length ("by construction rather than by padding", App. F.1,
  summary only). So no truncation or padding was needed, unlike our legacy
  audit.
- **Not in the text read:**
  - no separation of K and V;
  - no layer bands, except KVComm's own layer selection;
  - no attention mass on the relayed block;
  - no position analysis;
  - no gate, detector or other method. It is purely an audit, and its
    conclusion is "demand a mismatched-cache control".
- **Harness:** described as released; no URL found.

### Zhang & Emu (arXiv 2607.26773) — [full]

- K=4 "approximately length-matched" donors per item, apparently chosen by
  length rather than padded; a no-message (∅) baseline.
- Other-message effects are small and mixed in sign (−6 to +8 points) on
  Qwen3-4B/8B with thinking on.
- They define a K/V and layer attribution metric but report no results for
  it.
- **Overlap:** donor-based substitution with length handled by selection.
  This is the design we propose as a sensitivity arm; they had it first.

### Baquero & Brito, CanonicalMerge (arXiv 2607.01308 v2) — [full]

- Merge order (BagMerge/CanonicalMerge) and attention mass on prefix vs
  tail slots, with HotpotQA bridge results.
- No substitution controls.
- **Overlap:** fan-in merge ordering and attention-mass methodology.

### Brito & Baquero, "When Latent Agents Lie" (arXiv 2606.28958) — [full]

- HMAC integrity checks for tampered transport.
- A learned or statistical detector of adversarial caches reaches 0.354
  recall at 5% false positives, under a **detector-aware adversarial**
  attack.
- Wrong-but-well-formed honest caches are explicitly out of scope.
- **Overlap:** low with route dependence; relevant to any "cache gate"
  idea.

## Latent multi-agent communication

| Work | Read | Relevant content | Substitution controls? | When content matters? |
|---|---|---|---|---|
| SelectKV / HyLaMAS (2610.37779) | [partial] | Selective KV relay (Qwen3-4B), hybrid KV + DeltaNet state (Qwen3.5); n=100 per benchmark | none | not studied; "neither channel" 90% vs full transfer 88% is reported but not analysed |
| Orthogonal BackFill (2604.13349) | [partial] | KV eviction plus a low-rank residual on LatentMAS (Qwen3-4B/8B/14B); attention-based retention; right padding excluded from eligible indices | none | partly: full relay best on factual tasks, compressed best on code; conjectural |
| LatentMAS | [prior] | training-free latent collaboration via KV/hidden-state transfer | — | — |
| KVCOMM (NeurIPS'25) | [prior] (the source of our config E) | anchor-based offset correction for cross-context KV reuse | — | — |
| CacheBack (Rossi et al., 2609.32046) | [partial] | The receiver sends its query, and the **sender** keeps the KV positions the query attends to (SnapKV-style), under a budget. Qwen3/Ministral/Gemma/Nemotron; FanOutQA (+14.7 points at 4x for Qwen3-8B) and LongBench v2 | a mismatched *query* only | sender-side selection, not receiver-side reliance |
| Augment vs Replace 2x2 (Deng et al., 2610.22026) | [partial] | KV **substitution fails at the floor**. KV **augmentation** works: the receiver keeps its own cache and cross-attends a peer's, with low-rank query adapters. Keys are "dead at every depth"; values transfer only in a suffix regime (summary). Qwen2.5-1.5B on a SQuAD fact probe, n=200 | no-op / position / mis-source ladder; no zero or random | **K-vs-V and layer localisation partly done** on a toy probe |
| KVComm, selective KV sharing (Shi et al., ICLR'26, 2510.03346) | [partial] | Sends a fixed fraction (30/50/70%) of layers, scored by attention importance plus a Gaussian prior. "The selected layers are then fixed and used for all samples." **Unsent layers: the official code (`Zephyroam/KVComm`, `models.py`) keeps only the sender's first token, "due to attention sink", and drops the rest, i.e. unattended rather than zero-filled; it always keeps layer 0 (code read via fetch; the appendix wording is summary-only).** Nine model pairs; HotpotQA, MuSiQue, 2Wiki and others. FLOPs and memory only; no wall-clock end-to-end | random-layer baseline only (summary) | no per-input decision and no abstention |
| Q-KVComm (Kriuk & Ng, 2512.17914) | [full] | 8/6/4-bit by layer sensitivity, plus extracted facts sent as text; 1.1–1.5B models; non-standard metrics | none | precision adapts to memory pressure, not to accuracy risk; always communicates |
| Token/KV media selection (Dai et al., 2605.25422) | [partial] | per-round choice of text vs KV, plus bandwidth allocation, minimising **simulated** latency (FLOP and Shannon models; no real model run) | none | no accuracy-risk term; no "do not communicate" option |
| Agent Primitives (Jin et al., ICML'26, 2602.03695) | [abstract/summary] | Review / Voting / Planning primitives that communicate through KV (LatentMAS-style); reports +12–16.5% over single agent and 3–4× fewer tokens than text MAS | not known | not known; **full read needed** |
| Octopus (2611.06956) | [partial] | RL-trained agent that mounts sibling KV pages (full-attention layers only), with fork/read primitives; Qwen3.5-4B, BrowseComp-Plus | no-sibling-read / blocked-read; no corruption controls | receiver picks the span to read; not per token |
| KV repair budget (Peng et al., 2611.06397) | [partial] | non-prefix chunk reuse (not multi-agent); spending the repair budget on the target chunk beats token selectors | distractor types only | — |
| C2C (Fu et al., ICLR'26) | [prior] plus code read | learned projector fusing sharer KV into the receiver; gate is input-independent at inference | our own audit; zeroed/random arms invalid (`VERIFICATION_NOTES.md`) | real ≈ mismatched ≈ no_comm (our finding 17) |

## KV reuse and repair (positional and contextual mismatch)

| Work | Read | Content |
|---|---|---|
| RelayCaching (2603.13289, ICML'26) | [abstract/summary] | recomputes mismatched positions in middle layers |
| LatentRemedy (2610.18014) | [abstract/summary] | learned latent tokens after reused KV under a conflicting task; direct reuse can drop accuracy by up to 90% |
| SemShareKV (2509.24832) | [abstract/summary] | semantic KV reuse across similar prompts; L2-deviation-guided selective recompute |
| KVShare (2503.16525) | [abstract/summary] | KV sharing across similar multi-user requests |
| KVShareArena (2609.10266) | [abstract/summary] | benchmark of reuse and repair across contexts and checkpoints |
| CacheBlend / EPIC / KVLink | [prior] | position-independent or chunk KV reuse with selective recompute, re-encoding or link tokens (RAG setting) |
| KVFlow / KVzip | [prior] | agent-workflow prefix caching / query-agnostic KV compression; not substitution |

**Takeaway.** Repairing approximate or misplaced KV is a crowded area. A
"cache gate / repair" contribution would be competing there (direction C,
deprioritised).

## The zero-slot mechanism itself

- Engineering discussions already state that unmasked padding columns add
  terms to the softmax denominator, and that weakly masked zero keys leak
  attention:
  - [dotLLM #534](https://github.com/jamesburton/dotLLM/pull/534)
  - [NVIDIA kvpress #296](https://github.com/NVIDIA/kvpress/pull/296)
  - [ReLSM #172](https://github.com/jpturcotte/ReLSM/issues/172)
- So "zero keys dilute attention" is **known engineering knowledge, not a
  discovery**. What we have not found published:
  - (a) that zero-filled or padded *substitution controls* in causal audits
    are therefore not neutral, with the quantified consequence;
  - (b) model-dependence of the effect (Qwen3 robust; Qwen2.5 and Mistral
    collapse).
- Attention-sink work offers a related mechanistic lens:
  - ICLR'25, sinks act like key biases;
  - Qwen3 sink formation without BOS (2610.16745);
  - Qwen2.5 position-0 query-key preference (2601.22966 or 2603.06591;
    search result, not read).
- No paper found tests QK-norm against zero-key robustness (negative search
  result).

## Current novelty assessment (provisional)

| Candidate claim | Prior art found | Status |
|---|---|---|
| Content matters mainly when the cache is the receiver's only route to the evidence | **Cheng's calibrated regime shows this** (synthetic, T−D of +61 to +91 points) | **not novel** as a claim; ours is a natural-data replication only |
| Malformed caches (zero slots) harm far more than semantically wrong ones; zero-filled controls are not neutral | engineering lore; Cheng flags their zero arm as "may be nonneutral", with no mechanism | plausible: **the mechanism and a corrected control are ours** |
| Zero-slot fragility is architecture-dependent | Cheng's Table 1 *shows* it (Nemo and phi-4 at 0/500, Qwen3 not) without noting or explaining it | plausible: an explanation for a pattern already in published data |
| Where relayed content lives (K vs V, layer bands) | 2610.22026 (toy probe, 1.5B; keys dead, values suffix) | partly covered; a real multi-hop task at 7B with natural donors would extend it |
| A receiver-side, input-dependent reliance gate | CacheBack is sender-side; 2610.22026 found an oracle per-token router "earns nothing" (summary) | open, but in a crowded area; needs a strong baseline set |
| The above across chain, fan-in and RLM topologies | Cheng varies systems, not topologies | plausible, incremental |
| Prompt-truth confound in no-relay controls | not found | plausible, small (methods) |
