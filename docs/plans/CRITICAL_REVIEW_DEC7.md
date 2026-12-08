# Critical review of the LAKV project and a plan for the ARR resubmission

Written 7 Dec 2026. Covers: the submitted paper (ARR 6698, scores 2/3/2), its reviews, the protocol v2 matrix, every
result logged as R-004 to R-021, the literature checked so far, and a fresh literature search done today.

The short version:
- The paper we submitted no longer exists. Its headline claim was withdrawn, and the resubmission is effectively a new
  paper.
- Of the three planned contributions, one is strong (**mask, don't zero**, now with a mechanism), one is weaker than it
  looks (**content-matched tie**), and one is at real risk of being scooped (**the fan-in fix**).
- Our results point to a single principle that would turn a list of audits into a paper with a thesis. I recommend
  building the resubmission around it (section 3).

---

## 1. Where we really are

### 1.1 What the submitted paper claimed, and what survives

| Submitted claim | Status today | Why |
|---|---|---|
| "Wrong is worse than none" (30/23-point harm) | **Withdrawn** | Zero-padding artifact in `_match_seq_len` (Phase 0). With length-matched donors, chain wrong ≈ none (p = 0.80, 0.81). |
| "KV relay amplifies harm vs text" | **Withdrawn** | Same artifact. Text harm was flat across donor lengths. |
| Real cache carries the content (real vs none) | **Survives, stronger** | 56.7 vs 18.3 (Qwen2.5), 49.3 vs 21.7 (Mistral), 60.7 vs 20.3 (Qwen3-8B), n = 300. |
| Three-topology ladder | **Partly survives** | Chain and fan-in under v2. Delegation now works (R-020), but text beats the cache there by 17 points. |
| Qwen3 insensitive to content | **Reinterpreted** | Qwen3 ignores zero keys (QK-norm). It is not insensitive to content: real vs none is +40 on Qwen3. |
| Timeout-rate significance | **Withdrawn** | Stats error the reviewer caught (zeroed vs random p = 0.50). |

**Brutal point 1.** The current `docs/latex/acl_latex.tex` is obsolete:
- Its section title "wrong is worse than none" is the withdrawn claim.
- About half the appendix (sections from line ~1009 on: RLM nondeterminism, nibble packing, C2C, old compression) is
  old-protocol material that a reviewer will read as padding.

The paper has to be **rewritten from a new outline, not edited.** Writing is scheduled to start 28 Dec, one week
before the deadline. That is the single largest risk to the resubmission, larger than any missing experiment.

### 1.2 The three planned contributions, judged as a reviewer would

**C1: content-matched relay, the same answers at 13–22x less prefill.**
- In the chain, the receiver gets the sender's full cache as a **prefix**. That is prefix caching. A cache computed over
  the same tokens at the same positions *should* give the same answers, so a tie is close to guaranteed by
  construction, and "less prefill" is the definition of prefix reuse.
- A sharp reviewer will say: "you rediscovered that prefix caching is exact."
- The value of B1 is as a **control**: it kills the confound all three reviewers named, and it shows the message-text gap
  is *missing evidence, not a channel effect*. That is important, but it is a methodological correction, not a
  contribution.
- Wall time: the cache is ≈0.7 s **slower** than message text (R-018), so there is no headline efficiency win either.
- **Verdict:** keep it, but as the paper's control and calibration, not as contribution 1.

**C2: mask, don't zero, with a mechanism.** This is the strongest and most original piece.
- Causal: masking recovers +27 (Mistral) and +19 (Qwen2.5) points, on 3 models x 2 datasets.
- Mechanistic: zero keys take 3.6–4.4x their normal attention on non-QK-norm models and 0.1–0.8x on QK-norm models. So
  far this holds on 7 models (R-017); Llama is pending.
- Behavioural: on Qwen3, zeroed = none on 200 of 300 identical answers.
- It also explains an unexplained result in Cheng et al. (their zero arm fails on Nemo and phi-4 but not Qwen3).
- **Weaknesses a reviewer will raise:**
  1. "Who zero-fills in practice?" We must show it is a real default: audit papers' zero arms (Cheng et al., our own
     earlier paper, 2610.22026) and layer-dropping relays that reconstruct with zeros.
  2. "Zero-ablation is off-distribution" is folklore in interpretability (activation-patching best practice: Zhang &
     Nanda 2023; Heimersheim & Nanda 2024). We have to cite it and say what is new: the architecture split, the QK-norm
     mechanism, and quantified consequences for KV relay and audits.
  3. No **mean-fill** arm, the standard interpretability alternative. Without it a reviewer can say masking is just one
     of several fixes.

**C3: fan-in, a diagnosed failure plus a fix.**
- The evidence is good:
  - Qwen2.5 35.3 → 48.7 with right-aligned positions, Holm p = 2.8e-7, equal to text.
  - The abstention pattern explains the mechanism (the far child is read as "missing").
- **The fix is probably not new.**
  - Parallel Context Windows and APE already share positions across parallel contexts.
  - **Today's search found Parallel-Synthesis (arXiv 2606.14672).** Per a third-party summary, it re-encodes parallel
    worker caches to a *shared start position* for a synthesizer, i.e. the same move as our right-aligned merge. It
    reports that the correction helps even without its trained parts. **Must be read before we claim anything.**
- At best our contribution is the controlled demonstration in agent fan-in with generated reasoning, plus the abstention
  diagnosis. That is a finding, not a method.

### 1.3 Weaknesses that cut across everything

1. **No single thesis.** The paper reads as three audits plus fixes. Reviewer fQAF's "empirical extension" criticism
   will return unless a principle ties the findings together (section 3).
2. **Truncation.** At the frozen 128-token budget, the sender agents hit the limit on 122 (Mistral) and 139 (Qwen3-8B)
   of 300 real-arm questions. "40% of your senders were cut off" is an easy reviewer attack.
   - The 512-token control (R-014) and hits-as-wrong views (R-019 A4) defend it, but this must be in the main text, not
     an appendix.
   - Alternative: rerun the core arms at 512 for these two models if GPU time allows.
3. **Exact match is too strict for some claims.** In delegation, 9 of the 19 cache-only errors are shortened spans of a
   correct answer. Report F1 everywhere. For delegation, add an alias-aware or LLM-judged correctness view as a
   robustness check.
4. **Settings differ by model.** Qwen2.5 uses template c with 448 tokens; the others use b with 128. Tuned per model is
   defensible (disclosed in plan §7), but the robustness cells (`tplb_qwen25_hotpot`, `tplc_mistral_hotpot`) must land
   before submission.
5. **"Multi-agent" means one model with different prompts.** Every pipeline uses the same weights for all agents.
   Reviewers may call it a prompt chain. Real agent systems use different fine-tunes. Nothing tests that (section 4,
   E7).
6. **Scale: 7–8B only.** The 1.7B and 4B Qwen3 runs help the mechanism, but nothing is above 8B. A 14B model in 4-bit
   fits on the 4090 (section 4, E6).
7. **One seed (greedy).** Acceptable with paired tests on n = 300, but say it.
8. **The equivalence margin was set after the results** (disclosed in R-019). The 2Wiki content-matched cells (queue 2
   steps 23–24) are pre-registered; make them the confirmatory test.

---

## 2. Literature risks found today (verify before writing)

These come from search snippets, not full texts. Each needs a careful read (one day of CPU work in total).

| Paper | What the snippet says | Risk to us | Action |
|---|---|---|---|
| **Parallel-Synthesis** (2606.14672) | A synthesizer reads parallel workers' caches; positional re-encoding to a shared start position helps even without training. | **High:** scoops the fan-in *fix*. | Read §method and ablations. Reframe C3 as a diagnosis plus a controlled replication if it matches. |
| **When Latent Agents Lie** (2606.28958) | Latent (KV) collaboration *beat* text collaboration "with the same content" on Qwen3-4B (0.338 vs 0.231 EM). | **High:** contradicts our tie unless their "same content" differs from our B1. | Read their text arm's construction. If their text drops the passages (like our message arm), our B1 explains their gap, which would be a strong point for us. |
| **ValueDiff** (2609.23314) | QK-norm, gated attention, sinks and softcapping make *attention sinks* weaker; sink-based eviction fails on QK-norm models. | **Medium, mostly helpful:** independent support for our QK-norm split, but someone may already link QK-norm and sinks. | Cite as support. Our new piece is zero keys acting as sinks (E2). |
| **RelayCaching** (Geng et al. 2026, cited by 2610.16165) | A KV-reuse method named "relay". | Unknown: name collision at least. | Find and read. |
| HeteroFold / Swarm Telepathy (2609.32259, 2610.15095) | Prefill-free cross-family KV transfer. | Low (different problem). | Cite in related work. |
| 2610.22026 (known) | Substitution fails, augmentation works, keys "dead". | Medium: overlaps "mask vs zero". | Already on our list; read fully. |

Sources: [Parallel-Synthesis](https://arxiv.org/pdf/2606.14672), [review of it](https://www.zhongzhuzhou.org/blog/2026-06-15-parallelsynthesis-technical-review-en/),
[When Latent Agents Lie](https://arxiv.org/abs/2606.28958), [ValueDiff](https://arxiv.org/html/2609.23314),
[Think Before You Speak / CacheFuse](https://arxiv.org/pdf/2610.16165), [HeteroFold](https://arxiv.org/abs/2609.32259),
[Swarm Telepathy](https://arxiv.org/pdf/2610.15095), [Cache merging as convergent state](https://docshare.wps.com/document/cache-merging-as-a-convergent-replicated-state-for-multi-agent-latent-reasoning/81802/).

---

## 3. The thesis I recommend: a relayed cache works when it looks like a prefix the receiver could have computed

Put every result we have into one table:

| Setting | Is the relayed cache prefix-consistent? | Result |
|---|---|---|
| Chain, full sender cache | **Yes**: a true prefix at true positions | = same-content text (±2 points) |
| Zero-filled slots | **No**: states no forward pass can produce (k = 0, v = 0) | Collapse on non-QK-norm models; zeros take 2.3–4.4x normal attention |
| Masked slots | Yes: the slots are simply absent | Recovers +19 to +27 |
| Fan-in, concatenated | **No**: child 2 was computed from position 0 without child 1, but placed far away | −13.3 vs text (Qwen2.5); aggregator abstains |
| Fan-in, right-aligned | Closer: each child sits where a prefix of that length would | = text |
| Delegation, answer-only splice | **No**: answer K/V computed against passages the root never sees | −17 vs text; 8 contradictions |

**Thesis:** cache relay is exactly as good as text when the relayed states are ones the receiver's own forward pass could
have produced. Each failure we found is a specific violation (impossible values, wrong positions, a missing
conditioning context), and each fix restores consistency.

**Why this helps the paper:**
- It turns three audits into one explanatory claim with a prediction, which answers "empirical extension".
- It makes C1 the **positive anchor**: the case where consistency holds, rather than a weak standalone contribution.
- It is falsifiable: a fix that restores consistency should recover accuracy, and a measure of inconsistency should
  predict the loss (E1).

**Risk:** the idea is close to CacheBlend's "KV deviation" and to RAG non-prefix-reuse work (Peng et al. 2611.06397).
- We must present it as unifying *multi-agent relay* failures and testing that link causally across failure types and
  architectures.
- We must not present it as discovering that non-prefix reuse is lossy.

---

## 4. Experiments, ranked by how much they move the paper

Each entry gives the rationale, the expected impact, the implementation, the risks and how to validate it.

### E1. A consistency diagnostic that predicts accuracy loss (deep; the thesis's main test)

- **Rationale:** if the thesis holds, the deviation of the receiver's hidden states from the text-computed counterfactual
  should predict the accuracy loss across *all* conditions and models.
  - Conditions: zeroed, masked, mean-filled, concat, right-aligned, re-encode, answer-only, prefix-kept.
- **Impact:** high. One scatter plot (deviation vs accuracy loss, roughly 8 conditions x 3 models) becomes the paper's
  central figure, and the claim becomes predictive.
- **Implementation:**
  - For n = 50 questions per condition, run the receiver's prompt once over the relayed cache and once over the
    same-content text (the B1 path already builds it).
  - Record per-layer cosine distance of the last prompt token's hidden state and the KL of the first-token
    distribution.
  - Code: one script built on `timing_control.py`'s paired machinery plus `attention_mass.py`'s damage operators.
  - Cost: about 4 h of coding and 6–8 GPU-h.
- **Risks:**
  - The deviation may saturate (every broken condition far, every good one near), giving a two-cluster plot rather than
    a curve. That still supports the claim but is weaker.
  - Using the receiver's own text forward pass as ground truth is circular for content-matched conditions. Say so.
- **Validation:** pre-register "Spearman ρ ≥ 0.7 across condition x model cells". Hold out one model to show the
  relation transfers.

### E2. Zero keys act as surrogate attention sinks, plus a mean-fill arm (quick; deepens C2)

- **Rationale:**
  - Qwen2.5 layers 4–5 put 0.99 of attention on zero slots (R-017), typical of "dormant" heads that normally dump mass
    on the first-token sink.
  - A zero key has logit 0. In heads whose real logits are strongly negative relative to the sink, 0 is competitive, so
    zeros become free sinks.
  - QK-norm bounds the logits, which is consistent with ValueDiff's finding that QK-norm models have weak sinks.
- **Impact:** high for novelty. It ties our finding to the attention-sink literature and gives a per-head prediction:
  a head's intact sink mass should predict how much it puts on zero keys.
- **Implementation:**
  1. Extend `attention_mass.py` to log, per head, the mass on token 0 (BOS / sink) in the intact condition and the mass
     on zero slots in the zeroed condition. Correlate across heads and models. Uses the existing n = 20 setup; minutes
     of GPU per model.
  2. Add a **mean-fill** operator (fill the damaged slots with that layer's mean key and value over the real cache) to
     the chain matrix. Arms zeroed / mean / masked on 3 models, n = 300 (about 9 GPU-h) or n = 100 (about 3 GPU-h).
- **Risks:**
  - The head-level correlation may be weak, because zero keys can also win in non-sink heads.
  - Mean-fill may match masking, which is fine: it shows the problem is out-of-range keys, not "zero" specifically.
- **Validation:**
  - Pre-register ρ > 0.5 between head-level sink mass and zero-key mass on non-QK-norm models.
  - Mean-fill should sit between zeroed and masked, close to masked.

### E3. Delegation: keep the child's prefix (quick; turns a liability into evidence)

- **Rationale:** R-020 shows the cache loses 17 points to text, with the child's output identical in both arms. The
  thesis predicts the answer-only splice fails because the answer's K/V are detached from their context.
- **Impact:** high. Without it, delegation is an unexplained loss a reviewer will use against the cache. With it, it is
  the cleanest test of the thesis in the paper.
- **Implementation:** two new arms in `delegation_runner.py`:
  - `real_prefix`: splice the child's prompt and answer (`answer_only_from = 0`; the primitive already supports it).
  - `real@text_bare`: text appended with the same bare turn marker as the splice, no `[stdout]` label. This separates
    framing from representation.
  - n = 100, Qwen2.5, about 1.5 GPU-h.
- **Risks:**
  - The prefix-kept splice puts the gold passages into the root's context, which changes what the root knows. Report it
    as "consistency restored at the cost of relaying more", not as a free fix.
  - If neither arm closes the gap, report that honestly; it is still informative.
- **Validation:** pre-register that `real_prefix` ≥ text − 3 points and the bare text arm within 3 points of the labelled
  text arm.

### E4. Where cache relay pays off in wall time: a crossover curve (quick; rescues the efficiency story)

- **Rationale:** at 2–4k tokens decoding dominates, so the cache is not faster than message text. As context grows,
  prefill grows and the cache should win. The useful systems claim is *where the crossover is*.
- **Impact:** medium-high. Gives designers a decision rule and turns "no speed win" into "speed win above N tokens".
- **Implementation:**
  - Synthetic long contexts (HotpotQA passages concatenated to 2k / 4k / 8k / 16k / 32k tokens, or the longctx data).
  - Timing only; accuracy equivalence is already shown by B1.
  - Arms: cache vs b1 text vs message text, CUDA-synced, 20 questions per length.
  - First diagnose the b1 slow path (queue 2 step 14), because the same path would distort this curve.
  - Cost: about 2 GPU-h; 32k may need a smaller model on 24 GB.
- **Risks:** the cache's memory footprint at 32k on a 24 GB GPU. Report bytes as well as time. A transfer-bandwidth
  model (bytes vs prefill FLOPs) gives the distributed-system version without multi-GPU hardware.
- **Validation:** state the predicted crossover from the FLOP model before running, then check it.

### E5. Settle the literature conflicts (quick, CPU; needed for honesty)

- Read Parallel-Synthesis, When Latent Agents Lie, RelayCaching, ValueDiff and 2610.22026.
- Decide C3's framing.
- Reconcile our tie with their "latent > text with the same content".
- Re-derive Cheng et al.'s zero-arm split under our mechanism, using their model list and the QK-norm presence of each
  model.

### E6. Scale: a 14B model in 4-bit (moderate; answers "only 7–8B")

- **Rationale:** the reviewers asked about scale. Qwen2.5-14B-Instruct-AWQ (or Qwen3-14B-AWQ) fits on 24 GB with room for
  caches at our lengths.
- **Implementation:**
  - Chain, arms real / none / zeroed / masked plus content-matched text, n = 300.
  - About 8–10 GPU-h, plus checking that the AWQ kernels give deterministic greedy outputs.
- **Risks:**
  - Weight quantization is a confound. Report it as a scale check, not a clean scale curve.
  - Tuning the template and token budget costs extra time. Reuse Qwen2.5's frozen setting and say so.
- **Validation:**
  - The QK-norm prediction says Qwen2.5-14B collapses when zeroed and Qwen3-14B does not. Running both would be a strong
    out-of-sample test of the mechanism.

### E7. Different agents, same architecture (moderate; answers "is it really multi-agent?")

- **Rationale:** real systems use specialised fine-tunes. Does a cache built by one fine-tune transfer to another of the
  same base? DroidSpeak (2024) studied cross-fine-tune reuse and found partial recomputation was needed, so this is a
  robustness axis, not a new claim.
- **Implementation:**
  - Sender Qwen2.5-7B-Instruct, receiver a same-architecture fine-tune (Qwen2.5-Math-7B-Instruct, or
    DeepSeek-R1-Distill-Qwen-7B with thinking stripped). Chain arms real / none / text.
  - Needs a two-model loader in the harness (two 7B models in bf16 do not fit on 24 GB; load one in 8-bit).
  - About 1 day of code and 4 GPU-h.
- **Risks:** the engineering cost is the main risk. If the receiver diverges a lot, the result is "relay needs
  matched weights", which is also useful.
- **Validation:** relayed cache vs content-matched text in the receiver, with the same paired tests.

### E8. Fan-in with 3 children, and order effects (moderate; only if C3 survives E5)

- Reversed merge order and a third child show whether the loss grows with distance from the query, as the
  position story predicts. The F2 code is not built.
- About 4 GPU-h for Qwen2.5.

### E9. Things to stop or deprioritise

- **Template robustness and GSM8K cells (queue 2 steps 26–29).** Useful but low marginal value. Let them run last,
  which they already do.
- **The relay gate.** The chain oracle headroom is +3–4 points, below the kill rule. Revisit only for delegation and
  fan-in, where the cache-text gaps are larger (13–17 points), and only after E3.
- **Old-protocol appendix material:** RLM nondeterminism, nibble packing, C2C, int4 variants. Cut from the ARR paper.
  Keep one line of "earlier compression study" if any.

---

## 5. Mapping to the reviewers' criticisms

| Criticism | Answer in the resubmission | Status |
|---|---|---|
| Novelty vs Cheng et al., Zhang & Emu, CanonicalMerge | The thesis (§3) plus the zero-key mechanism, which explains Cheng et al.'s unexplained zero-arm split; real multi-hop tasks, not synthetic calibrated tasks. | Needs E1/E2 for full strength; E5 to check overlaps. |
| Content confound (wrong cache holds passages, wrong text doesn't) | B1 content-matched arms: tied on 4/4 settings, wrong vs wrong@text tied. | **Done**; 2Wiki cells are the confirmatory test. |
| Prompts mention content that isn't there | Protocol v2's neutral wording (D4), true in every arm. | Done; state it in the method section. |
| Timeout stats error | The withdrawn claim does not return; Holm everywhere. | Done. |
| Only Qwen2.5 for topologies | Chain on 3 models, fan-in on 2 (+ Qwen3-8B queued), delegation on 1. | Partial; delegation on Mistral would close it (about 1 GPU-h). |
| Only 7–8B | 1.7B / 4B for the mechanism; 14B AWQ (E6). | Partial. |
| Qwen3 only non-thinking | Thinking mode: +39 vs +44 (R-021). | **Done**. |

---

## 6. Roadmap

GPU time is the constraint: queue 2 runs until about 10–11 Dec. Writing has to start well before 28 Dec.

### Week of 7–13 Dec: quick wins (mostly CPU, under 10 GPU-h)

1. **E5 literature reads** (1 day, CPU). Decides C3's framing and the thesis's wording. *Do first.*
2. **E3 delegation arms** (code half a day, 1.5 GPU-h). Insert into the queue after the MuSiQue check.
3. **E2 sink logging plus mean-fill** (code half a day, about 3–9 GPU-h).
4. **New outline and figure list** for the paper around the thesis (§3). Draft the method section now, since it no longer
   depends on results.

### 14–21 Dec: the deeper pieces

5. **E1 consistency diagnostic** (6–8 GPU-h). The central figure.
6. **E4 timing crossover** (2 GPU-h, after step 14's profile).
7. **E6 14B AWQ** (8–10 GPU-h), if the queue allows.

### 21–28 Dec: lock

8. Freeze results, run `make_tables.py`, write all sections.
9. Deprioritise E7 and E8 unless something finishes early. They are paper-2 material otherwise.

### After ARR (paper 2)

- A learned or receiver-side repair for inconsistent caches, e.g. recompute only the inconsistent spans (CacheBlend-style)
  chosen by the E1 diagnostic.
- Cross-fine-tune and cross-family relay (E7 at full scale).
- Real distributed transfer with int8 / KIVI-int4 compression.

### Decisions needed from you

1. Adopt the prefix-consistency thesis as the paper's spine? (Recommended.)
2. Approve E3 and E2 for the queue now (about 5–10 GPU-h), ahead of the template and GSM8K cells?
3. Start the rewrite from a new outline this week rather than on 28 Dec?
