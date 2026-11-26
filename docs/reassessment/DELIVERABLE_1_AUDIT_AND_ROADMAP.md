# Deliverable 1: audit, reviewer mapping, contributions and roadmap (2026-11-25)

**Scope.** This is the "first action" of the research-upgrade brief. No GPU
run has been launched. Every number below was recomputed from files in
`results/` or is marked as coming from elsewhere.

**Evidence labels:**

| Label | Meaning |
|---|---|
| **[V]** | verified in this session from raw per-example files or code |
| **[R]** | taken from the repo docs (CLAUDE.md, RESULTS_SUMMARY) and not re-derived |
| **[L]** | literature; read depth is in `LITERATURE_COMPARISON.md` |
| **[H]** | hypothesis |

**Inputs I did not have.** The three reviews are not in the repository. The
reviewer points below come from my earlier summary (memory, 2026-11-24/25).
**Please add the review text to `docs/reassessment/reviews/`** so the
mapping can be attributed by reviewer ID and checked line by line.

Paper audited: `docs/latex/main_v9.tex`, "Worse Than Silence".

---

## A. Audit of the existing paper and code

### A1. Implemented and validated (reusable as is)

| Result | Evidence | Notes |
|---|---|---|
| Uncompressed relay `A` ≈ single agent ≈ text relay on HotpotQA/Qwen2.5 (56/57/54%) | [R] n=100 | relay gives **no accuracy gain** when every agent sees the passages |
| int8 KV ≈ uncompressed (`A` vs `B_int8`: 3 discordant pairs on Qwen2.5, 0 on Mistral) | [R] | a near-zero-cost result; TOST at ±5 points would make it a proper equivalence claim |
| int4 per-head min-max collapses to 0% **on both HotpotQA and GSM8K** | [V] GSM8K: `run_20260331_001019` (n=100) and `run_20260331_065729` (n=200), B_int4 0.0% | root cause: K is cached post-RoPE, and per-head range quantisation at 16 levels cannot cope with RoPE's channel-pair mixing. Per-channel K (KIVI) recovers 52% (HotpotQA n=100) [R]. **The collapse also happens with 99.5-percentile clipping on** (`B_int4` has `outlier_clipping=True`), so clipping is not the fix. Per-channel K is |
| Layer selection costs much more on Mistral (−30.5 F1, p=0.0001) than on Qwen2.5 or Qwen3 | [R] | the confound is now known: dropped layers were **zero-filled**, and zero slots absorb attention (Phase 0). Needs the masked variant (`D_mask`) before it can be interpreted |
| Real relay ≫ no relay when the receiver's own prompt lacks the passages (Qwen2.5 chain: 52 vs 20 of 100) | [V] `run_20261011_122408` | real, but **Cheng et al.'s calibrated regime already establishes the general claim** [L]. Also confounded by prompt claims about absent passages (§2.3) |
| RLM+KV ladder is bit-reproducible under the determinism fix | [R] | — |

### A2. Claimed but not supported, so it must be removed or qualified

| Claim (location) | Problem | Status |
|---|---|---|
| "Another question's cache lands 30 and 23 points below no cache" (abstract, §4.1) | the legacy `mismatched` arm truncated or **zero-padded** donor caches. Zero-padded donors gave 0%; truncated, zero-free donors gave ≈0 harm (Phase 0) [V] | **withdrawn** (approved 2026-11-25) |
| "KV amplifies harm relative to text" | text relay used the same donors, and its harm is flat across resize groups, so the KV excess tracks zero-padding [V] | **withdrawn** |
| Fan-in and RLM `mismatched` results (Findings 13, 18) | fan-in resizes every donor; RLM spliced donors at the *real* `prompt_len` [V] (Phase 0, code) | **rerun** with natural-length donors (code ready: `kv_audit_mismatched_natural`) |
| Zeroed/random "carry no content" | zero K/V slots are not neutral: they take 38–65% of attention mass (Phase 0 CPU probe) [V]. They test a *malformed* cache, not an *empty* one | **reinterpret**. Proper control: `masked` (built; exact no-content control, unit-tested) |
| Timeout: "every pairwise comparison is significant" (App. "RLM+KV Behavioral Signal") | recomputed from `run_20260918_113108` [V]; see table below | **correct**: 1 of 6 pairs is not significant, and real-vs-mismatched does not survive Holm |
| "Qwen3-8B shows no sensitivity to the cache" (abstract) | random cache collapses Qwen3 to 0% (p<0.0001) [R, Finding 15]. Qwen3 is insensitive to *which* question, and to zeroing, but not to noise | **qualify** |
| C2C Finding 17: "the channel is load-bearing" | the zeroed/random wrappers replaced `target + gate·projected`, deleting the receiver's own KV [V] | **remove**. Mismatched ≈ real ≈ no_comm survives |
| Dropped arms as the "no relay" baseline | the Verifier/Finalizer prompts assert that previous work is in context [V] (`PROMPT_MANIFEST.md`) | **rerun** with the neutral prompt set (built) |
| Passage-hidden arms | the prompts tell receivers to check "the context passages given" [V] | **rerun** with neutral prompts |
| Any latency or efficiency benefit | `A` is ~15% *slower* than text (7.8 vs 6.7 s) [R]; nothing was ever serialised or transferred | **do not claim** without the §VI measurements |
| int4 nibble packing compression ratios | unit-tested on tensors, never confirmed in a GPU run [R] | qualify, or confirm in Stage 1 |

**Recomputed timeout McNemar** (RLM+KV, n=50, `run_20260918_113108`; exact
two-sided; Holm over the 6 pairs) [V]:

| Pair | both time out | only first | only second | neither | p | Holm p | Δ timeout rate |
|---|---|---|---|---|---|---|---|
| real vs mismatched | 7 | 4 | 14 | 25 | 0.031 | **0.062** | −20 pts |
| real vs zeroed | 10 | 1 | 26 | 13 | 4.2e-7 | 2.1e-6 | −50 |
| real vs random | 11 | 0 | 27 | 12 | 1.5e-8 | 8.9e-8 | −54 |
| mismatched vs zeroed | 21 | 0 | 15 | 14 | 6.1e-5 | 1.8e-4 | −30 |
| mismatched vs random | 21 | 0 | 17 | 12 | 1.5e-5 | 6.1e-5 | −34 |
| zeroed vs random | 36 | 0 | 2 | 12 | **0.50** | 0.50 | −4 |

Marginal timeout rates: real 22%, mismatched 42%, zeroed 72%, random 76%,
text 14%. The "mismatched" arm here is the old splice-at-real-`prompt_len`
version, so even the 0.062 belongs to a condition that is being rerun.

### A3. Implementation state (code)

| Component | State |
|---|---|
| Chain / fan-in / RLM pipelines, quantisation (int8, KIVI int4, nibble packing), layer selection | existing, tested |
| Phase 1 audit modes (`mismatched_natural`, `real_zero_tail`, `real_pos_gap`, `real_manual_decode`, `masked`), balanced donor schedule, per-hop logging, `audit_design.json` | **built 2026-11-25**, 242 CPU tests pass, not GPU-validated |
| Per-layer span mask or bias (`lakv/span_mask.py`); `C_mask`/`D_mask`; `relay_segments` logging | **built**, not GPU-validated |
| Content-matched text transcript (`text_transcript*`) | **built** |
| Neutral prompt set | **built** |
| Analysis: integrity checks, contrasts, two-way bootstrap, TOST, Holm, power simulation | **built** (`docs/reassessment/phase1/`) |
| Merge-operator variants beyond concatenation order | **not built** (only `reverse_child_merge_order`) |
| Latency profiler (component timings, serialisation) | **not built** |
| Config-file experiment system with IDs | **partial**: run-level `audit_design.json` and `run_metadata` (argv, git commit); no YAML configs |
| Gate / relay policy | **not built** |

**Repository hygiene.** All of the above is uncommitted on
`feat/research-extensions`, mixed with a parallel session's uncommitted
work (`kt/`, `cache_reliance.py`). Commit it to a separate branch before
any GPU run, so each run's `git_commit` field means something (decision
D-1).

---

## B. Reviewer-to-action matrix

Reviewer attribution is approximate until the review text is in the repo.

| Reviewer | Concern | Required intervention | Experiment | Expected evidence | Priority |
|---|---|---|---|---|---|
| all 3 | Mismatched cache holds donor passages + reasoning; mismatched text holds only reasoning | Content-matched factorial (§2.2) | E2 | Δ(wrong-transcript text vs no relay) compared with Δ(wrong KV vs no relay); a difference in differences with CIs | **P0** |
| all 3 | Novelty vs Cheng, Zhang & Emu, Baquero & Brito | Drop route-dependence as the headline; add a method contribution (§D/E); explicit matrix | literature (done in part), C1 | a contribution none of them covers | **P0** |
| ≥1 | Dropped and passage-hidden prompts mention absent content | Neutral prompt set; prompt matrix; rerun dropped/nopass arms | E1 | real-vs-dropped under neutral prompts, reported beside the original | **P0** |
| ≥1 | Stats: timeout claim wrong | Recompute (done above); Holm everywhere; TOST for equivalence claims | E0 (CPU) | corrected tables | **P0** |
| ≥1 | Fan-in conflates the merge operator with the architecture | Merge-operator isolation with child caches held fixed (§2.4) | E4 | operator effect with child content identical | P1 |
| ≥1 | No end-to-end latency advantage | Component-level profiler; honest end-to-end; simulated transfer kept separate | E6 | measured table; likely "no win at 7B on one GPU except long-context fan-in" | P1 |
| ≥1 | Coverage: one model per topology; 7–8B only; Qwen3 non-thinking only | Mistral + Qwen3 on all core arms; Qwen3 thinking on; one more family (Llama-3.1-8B, if access) and one smaller scale (Qwen2.5-3B) | E7 | per-architecture tables | P2 |
| (new, ours) | Zero/random controls are malformed, not empty | `masked` control; attention-mass mechanism | E1, E3 | a corrected ladder | **P0** |
| (new, ours) | C2C finding 17 invalid | Correct arms (zero only the projected term) | E8 | corrected C2C ladder | P2 |

---

## C. Updated literature comparison

Full matrix and read depths: `LITERATURE_COMPARISON.md`. Two papers were
added this session at partial depth: KVComm-selective (Shi et al.) and the
text/KV media-selection paper; Q-KVComm was read in full. Summary:

| Work | Question | Mechanism | Causal controls | Topology | Models | Adaptive? | Systems eval |
|---|---|---|---|---|---|---|---|
| Cheng et al. 2608.04893 [§1–7 verbatim] | does relayed KV carry example-specific content? | audits LatentMAS, C2C, KVComm | true / deranged / zero / intact-no-private; TOST | system-level | Qwen3-4/8/14B, Nemo-12B, phi-4 | no | no |
| Zhang & Emu 2607.26773 [full] | do latent channels communicate? | substitution with length-matched donors | other-message, ∅ | pairwise | Qwen3-4/8B (thinking) | no | no |
| Baquero & Brito 2607.01308 [full] | cache merging as a replicated state | BagMerge / CanonicalMerge; attention mass | none | fan-in | — | no | no |
| Li et al. 2604.13349 (OBF) [partial] | does less latent relay better? | eviction + low-rank backfill | none | LatentMAS | Qwen3-4/8/14B | budget only | partial |
| KVComm-sel. 2510.03346 [partial] | selective KV sharing | fixed layer fraction by attention + prior | random layers | pairwise | 9 pairs | **fixed after calibration** | FLOPs, memory |
| Q-KVComm 2512.17914 [full] | adaptive compression | 8/6/4-bit by layer sensitivity | none | pairwise | 1.1–1.5B | memory-adaptive | unclear |
| Media selection 2605.25422 [partial] | text vs KV | latency-optimal choice | none | edge MAS | analytic only | per round, latency only | simulated |
| CacheBack 2609.32046 [partial] | receiver-conditioned selection | sender keeps positions the query attends to | mismatched query | fan-in, chain | 4 families | per query, sender side | latency |
| 2610.22026 [partial] | augment vs replace | receiver keeps its own cache + query adapters | no-op / position / mis-source | pairwise | Qwen2.5-1.5B | no | no |
| CAD / AdaCAD [prior] | context-aware decoding | logit contrast with and without context; AdaCAD sets α from JSD | — | single agent, text context | — | per token | — |
| Agent Primitives 2602.03695 [abstract] | reusable KV-communicating primitives | LatentMAS-style | unknown | primitives | — | — | tokens, latency |

**Already established by others, so not claimable:**
- That content matters when the relay is the only route (Cheng).
- Mismatched / zero / random / no-relay arms as such (Cheng, Zhang & Emu).
- Fixed layer selection (KVComm) and sensitivity-based mixed precision
  (Q-KVComm, and our own `D`).
- Text-vs-KV choice for latency (2605.25422).
- Sender-side query-conditioned selection (CacheBack).
- Merge-order effects (Baquero & Brito).
- Logit-contrast weighting with a JSD-based α (AdaCAD).

**Open, as far as read:**
1. A **per-input, accuracy-risk-aware** decision, including **not using**
   a relay that has arrived. Every system above always transmits and
   always consumes.
2. **Construct validity of audit controls.** Zero-filled controls are
   malformed rather than empty. We have a mechanism and an exact masked
   alternative.
3. Validating relay policies against **naturally occurring bad relays**
   (a wrong upstream agent, compression damage), not only synthetic
   substitution.
4. Explaining the architecture split in zero-control sensitivity that
   Cheng's Table 1 shows but does not explain.

**Still to read in full before novelty claims are final:**
- Agent Primitives;
- LatentMAS;
- KVCOMM (Ye et al.);
- OBF (rest of the paper);
- KVComm-selective §4 onward and appendices;
- AdaCAD;
- the RLM paper.

---

## D. Candidate contributions (ranked)

### C1 (recommended primary). Risk-aware receiver-side relay control

**Idea.** One knob decides how much the receiver uses an incoming cache:
w ∈ {0 (abstain), partial, 1, >1 (amplify)}. It is chosen **per input**
from cheap signals, and it has two decision points:

- **Pre-transmission (cost):** relay or not, at what budget. The signals
  are available before anything is sent:
  - the receiver's own evidence state (does it hold the passages?);
  - the receiver's confidence answering without the relay, which it would
    compute anyway;
  - the sender's own answer confidence (free: logits it already computed).
- **Post-transmission (risk):** how much to trust what arrived. Uses the
  **exact counterfactual** from masking:
  - relay-visible next-token distribution p_r;
  - relay-masked p_m, which is the receiver with no relay at identical
    positions, computed on the same cache with no re-prefill;
  - signals: JSD(p_r, p_m), each distribution's entropy and margin, top-1
    agreement, attention mass on the relay span.

**Integration options** (compared, not assumed):
- (i) attention bias β on the relay span;
- (ii) logit mixing p ∝ p_m^(1−w) · p_r^w, which is AdaCAD-style.

**Technical novelty:**
- The decision is driven by expected accuracy risk, with abstention, not
  by latency or memory alone.
- The no-relay counterfactual is exact and cheap for KV, which text cannot
  match without a second prefill.
- It is validated against natural failure sources:
  - a wrong upstream answer;
  - compression damage (D/int4);
  - stale or mismatched caches.

**Difference from the literature:**
- KVComm, Q-KVComm and OBF always relay, with fixed or budget-driven
  selection.
- 2605.25422 optimises simulated latency with no accuracy term.
- CacheBack is sender-side and has no abstention.
- AdaCAD weights *text* context in a single agent; its JSD signal is
  close to ours, so AdaCAD-on-transcript **must** be a baseline.

**Feasibility:** high.
- Masking, bias, transcript and per-example logging all exist.
- New code: a final-hop dual-stream decoder; a feature extractor; a
  logistic or small-tree policy calibrated on a development split.

**Headroom check** [V], from saved runs: an oracle choosing per item
between "use relay" and "ignore relay" beats the best fixed policy by:

| Run | Model / setting | Real | Dropped | Oracle | Oracle gain |
|---|---|---|---|---|---|
| `run_20261009_113254` | Qwen2.5, passages | 56 | 59 | 69 | +10 |
| `run_20261011_122408` | Qwen2.5, passages hidden | 52 | 20 | 57 | +5 |
| `run_20261011_141020` | Mistral, passages (32 layers in hop stats) | 53 | 49 | 59 | +6 |
| `run_20261011_221317` | Qwen3, passages (36 layers in hop stats) | 63 | 62 | 74 | +11 |

This is an **upper bound**:
- part of it is decoding noise between two near-equivalent conditions,
  which no input-level signal can predict;
- the dropped arms carry the prompt-claim confound.

**Risks:**
- Being seen as "AdaCAD for KV".
- Realistic gates may capture little of the headroom. 2610.22026 reports
  (summary-level) that an oracle per-token router "earns nothing".
- **Kill criterion, pre-registered:** on the development split, the gate
  must beat the best *fixed* policy by ≥3 points with a 95% CI excluding
  0, on ≥2 of 3 models in at least one setting. Otherwise drop C1 and
  publish C2+C3.

**Suitability:** a methods paper with a clear baseline-beating metric;
fits the user's stated preference for methods over measurement.

### C2. Valid controls for KV-relay audits (malformed is not empty)

**Content:**
- The zero-key attention-dilution mechanism (per layer and head attention
  mass), and its architecture dependence.
- A causal check in one model: a masked versus unmasked zero tail.
- The exact `masked` control.
- A re-audit of all three topologies with natural-length donors.
- Masking-based necessity and sufficiency maps over layers and relay
  segments: does the receiver read the evidence or the reasoning?

**Novelty:**
- Zero-key dilution is engineering lore [L].
- Consequences for audit design, the explanation of Cheng's
  architecture-dependent zero arm, and segment-level reading: not found.
- Attention knockout as a technique is prior art (Geva et al. 2023).

**Feasibility:** high; mostly built.

**Risk:** reviewers called the paper "an empirical extension" already, and
this is still measurement. It is strongest as the **foundation section**
of the C1 paper, since it is needed to fix the reviews regardless.

> **Update 2026-11-25 (R-004).**
> - Mistral result: C 23% → C_mask 50% (A 53%); D 27% → D_mask 44%.
>   Holm-significant.
> - KVComm's official code already leaves unsent layers unattended: it
>   keeps only the sink token.
> - So C3 is a **correction plus a quantified warning about zero
>   reconstruction, not a method contribution**.
> - Finding 3 must be rewritten.

### C3. Mask, don't zero, for layer-selected and compressed relay

**Content:** `C_mask`/`D_mask` replace zero placeholders with masking at
equal bytes. It extends to KVComm-style selection, which as far as read
does not specify its handling of unsent layers, and to token selection
(mask unsent positions).

**Novelty:**
- Small and specific.
- High practical value if it recovers Mistral's −30 F1. A Pareto
  improvement at zero cost.

**Feasibility:** built. Validation is 2–3 GPU-hours.

**Risk:**
- Small on its own.
- If masking does not recover accuracy, the dropped layers really did
  carry needed content. That is still a clean finding.

### C4. Merge-operator isolation (fix, not contribution)

- Needed to answer the fan-in criticism.
- The operators themselves (BagMerge/CanonicalMerge) are Baquero & Brito's.
- The novel part is limited to the cached-children factorial and the
  masking-based segment reading per child.

### Rejected or deprioritised

| Idea | Reason |
|---|---|
| More quantisation levels (int6/int3), group-size sweeps | Q-KVComm and KIVI cover them; no new insight, per the brief's own rule |
| Learned cross-model bridges | C2C covers them; our audit shows no content identity |
| Repairing reused KV | crowded (CacheBlend, RelayCaching, LatentRemedy) |
| Token-level importance selection as a contribution | CacheBack, SnapKV-style. Usable only as a *baseline or component* inside C1's budgeted mode |

---

## E. Recommended primary direction (technical)

**Paper shape:**

| Section | Content |
|---|---|
| 1 | Corrected audit (C2): what relays carry and how to test it validly |
| 2 | Method (C1): risk-aware relay control, with C3 as its "how to drop" component |
| 3 | Systems evaluation |

### Formalisation (operational)

For input x and action a ∈ A = {skip, text, KV-full, KV-budget(b),
KV-full + w ∈ W}:

  J(a | x) = Û(a | s(x)) − λ_c · C(a) − λ_r · R̂(a | s(x))

- **s(x):** features available at the decision point.
  - Pre-transmission:
    - receiver evidence indicator;
    - receiver no-relay confidence (margin and entropy of p_m at the
      first k answer tokens; needed anyway if the receiver may answer
      alone);
    - sender answer confidence;
    - prompt and cache lengths.
  - Post-transmission: everything above, plus:
    - JSD(p_r, p_m);
    - H(p_r);
    - agreement of the top-1 tokens of p_r and p_m;
    - attention mass on the relay span in the probe layers.
- **Û(a | s):** calibrated P(correct | action, features). A logistic model
  per action, or one model with action interactions. It is fitted on a
  **development split** where every action's outcome is observed: all
  actions are cheap to run on the same item because they share the
  sender's cache.
- **C(a):**
  - measured bytes and measured added latency (§VI), normalised;
  - λ_c sets the accuracy–cost operating point and traces the Pareto
    frontier.
- **R̂(a | s):** the predicted probability that action a is wrong *while*
  the no-relay action is right, i.e. relay-induced harm. Used for the
  worst-case and abstention analysis. λ_r = 0 recovers expected-utility
  maximisation.
- **Decision:** a* = argmax J. **Abstention** means the receiver answers
  without the relay (w = 0), or the sender never sends.

### Baselines

1. Always no relay (single agent / dropped, under neutral prompts).
2. Always text: last response, and full transcript.
3. Always KV-full.
4. Fixed compression (int8, KIVI-int4).
5. Static layer selection (KVComm-style, top-k by attention, our `D`), each
   with zeros vs mask.
6. Static token selection (SnapKV / CacheBack-style budget).
7. AdaCAD on the text transcript, and AdaCAD-style w on KV.
8. Ours with no abstention.
9. Ours, full.
10. Oracle (upper bound).

### Metrics

- Accuracy / EM / F1.
- **Relay-harm rate**: right without the relay, wrong with it.
- Worst-case accuracy over failure regimes.
- Bytes and measured end-to-end latency.
- Pareto frontier.

### Ablations (brief §3.3), each removed independently

- receiver-state features;
- sender-confidence features;
- post-transmission counterfactual features;
- risk term (λ_r = 0);
- abstention option;
- layer-selection option;
- token-selection option;
- quantisation option;
- integration mode (bias vs logit mix);
- masking vs zeros in reduced relays.

### Failure regimes in evaluation (natural before synthetic)

1. Upstream agent wrong. Natural: stratify items by Reasoner/Verifier
   correctness.
2. Compression damage (D-zeros, aggressive int4 per-head) as a "bad relay"
   source.
3. Mismatched-natural donor (synthetic).
4. Passages present vs hidden (whether the receiver needs the relay at
   all).

### Why this matters

This turns the paper's central observation (relays sometimes hurt, and the
receiver cannot tell) into a mechanism that uses that observation. It
answers the novelty criticism with something none of the compared works
does, and it can be evaluated against strong and fair baselines.

---

## F. Experimental roadmap (staged; nothing runs without approval)

| Stage | ID | What | Hypothesis | Gate to the next stage |
|---|---|---|---|---|
| 0 | E0 | CPU: stats audit of every claim in v9 (McNemar tables, Holm, TOST) | — | corrected tables |
| 1 | S1 | **Sanity on GPU**, n=20, Qwen2.5:<br>• Phase 1 pilot P1–P4 (spec §9)<br>• masked ≡ no-cache-at-same-positions on 7B bf16<br>• `real_manual_decode` ≡ real<br>• transcript arms render correctly<br>• nibble packing round-trip in the pipeline | the infrastructure behaves at 7B as on CPU | integrity checks pass (`analyze_phase1.py` exit 0) |
| 1 | E3a | `C/C_mask/D/D_mask`, Qwen2.5 + Mistral, n=100 | masking recovers part of Mistral's layer-selection loss | — (informs C3) |
| 2 | E1 | Corrected ladder: real / masked / dropped(neutral) / zero-tail / pos-gap / mismatched-natural ×3 donors; passages × {visible, hidden}; Qwen2.5 | wrong-cache harm ≈ 0 when the receiver has the passages; > 0 when the relay is the sole route | power simulation on pilot moments sets n |
| 2 | E2 | Content-matched factorial (§2.2): same donors, same items | is harm from *information* or from *representation*? | — |
| 2 | E4 | Merge-operator isolation (§2.4) | operator / order effects with child content fixed | — |
| 3 | E5a | C1 development: compute every action's outcome on a dev split (HotpotQA train, n≈300), Qwen2.5; fit the policy; coarse threshold sweep | the gate beats the best fixed policy by ≥3 pts | **kill criterion** |
| 4 | E5b | Refine on dev only; freeze | — | frozen config hash |
| 5 | E5c | Held-out test (HotpotQA validation, n set by power; ≥300), 3 models; seeds for decoding-sensitivity runs | — | — |
| 5 | E6 | Systems profiling (§VI) on the final policy and all baselines | — | — |
| 6 | E7 | Generalisation:<br>• 2Wiki (multi-hop) or MuSiQue (harder multi-hop; pick one)<br>• GSM8K (reasoning relay, not evidence relay)<br>• Qwen3 thinking mode<br>• Llama-3.1-8B or another family<br>• Qwen2.5-3B (scale) | — | — |
| 6 | E8 | Corrected C2C arms | — | — |

### §2.2 content-matched factorial (E2)

The same item and **the same scheduled donor** are used in every arm.

| Arm | Representation | Information carried | Config |
|---|---|---|---|
| A | KV, legacy resize | donor passages + reasoning (resized) | `A_audit_mismatched` (historical; kept as a reference only) |
| B | text | donor's last response | `text_agent_audit_mismatched` |
| C | text | donor transcript: passages + all responses | `text_transcript_audit_mismatched` (**built**) |
| D | KV, natural length | donor passages + reasoning | `A_audit_mismatched_natural` |
| E | real-content matches | KV real vs text transcript real | `A`, `text_transcript` |
| F | same misleading content, other representation | donor reasoning only, as KV | **design**: segment-mask the donor KV's `reasoner_prompt`, so it carries reasoning only (≈ arm B in KV form) |

**Contrasts:**
- **Q1, does wrong information hurt?** Each arm against its own no-relay
  arm, with neutral prompts.
- **Q2, does representation matter?** The difference in differences
  (D − dropped_KV) − (C − dropped_text), and (F − dropped_KV) −
  (B − dropped_text).

**Residual confounds, disclosed:**
- KV includes system prompts and chat-template tokens that text does not.
- KV hidden states of later segments absorbed earlier segments.
- Text token counts differ from KV slot counts. Token and information
  budgets are matched only at the content level. We report the token
  counts.

### §2.4 merge-operator isolation (E4)

**Design:**
- Compute each child's cache **once per item**, store it, and reuse it in
  every operator, so child content is identical by construction.
- Factors:
  - operator: shifted concatenation in order 1→2, in order 2→1,
    BagMerge-style (all children at position 0), CanonicalMerge,
    text consolidation (children's answers and transcripts), single child,
    no merge (aggregator alone);
  - number of children (2, 3);
  - evidence split (bridge facts split across children vs co-located).
- The aggregator prompt is neutral and fixed across operators.

**New code:**
- a child-cache cache;
- the BagMerge and CanonicalMerge operators (≈1 day).

### §2.3 prompts

- `PROMPT_MANIFEST.md` holds the claim-truth table.
- The neutral set is built.
- To add: a complete per-condition prompt matrix rendered from code for
  every new arm (extend `print_prompt_manifest.py`), checked by a unit test
  that no prompt asserts content its condition lacks.

### §2.5 statistics (applies everywhere)

- **Inference:**
  - exact McNemar per pair, with full 2×2 tables;
  - paired bootstrap CIs;
  - item×donor two-way bootstrap for donor arms;
  - Holm within each prespecified family;
  - TOST (±5 points for "near-zero-cost" claims, ±10 for audit
    equivalence; justified in the spec) whenever equivalence is claimed.
- **Variance sources, kept separate:**
  - items (bootstrap);
  - donors (3 replicates);
  - decoding: greedy is deterministic, so variation is assessed in a
    separate sampled run (T=0.7, 3 seeds) on the final comparisons only.

---

## G. Staged hyperparameter registry

**Principle:** sweep only what tests a hypothesis. Everything else is held
fixed and recorded. (Machine-readable version: `registry/hparams.yaml`, to
be created with Stage 1.)

| Parameter | Values | Stage | Rationale | Fixed default |
|---|---|---|---|---|
| Decoding | greedy; separately T=0.7, top-p 0.9, 3 seeds | 1 / 5 | deterministic primary; sensitivity separate | greedy, repetition_penalty 1.05 (verify honoured: Stage 1 check) |
| max_new_tokens | intermediate 512, final 64 | fixed | existing; check the token-cap hit rate | as is |
| Attention implementation | sdpa (eager only for attention-mass probes) | fixed | both are unit-tested with the mask | sdpa |
| KV dtype | bf16 | fixed | — | bf16 |
| Models | Qwen2.5-7B, Mistral-7B-v0.3, Qwen3-8B (non-thinking, thinking), + Llama-3.1-8B or Gemma, + Qwen2.5-3B | 2 / 6 | architecture and scale; thinking is separated from architecture by running Qwen3 both ways | revisions pinned from the HF cache hash |
| Chain depth | 3 (primary), 2 | 2 | a 4-agent chain adds little but cost; justify if a reviewer asks | 3 |
| Fan-in degree | 2, 3 | 2 | 4 only if 3 shows a trend | 2 |
| Quantisation | bf16, int8, KIVI-int4 | fixed (reuse) | int6/int3 and group sizes are not hypothesis-bearing for this paper | — |
| Layer retention (static baseline and gate option) | 100, 75, 50, 30% | 3 | the Pareto points for C1/C3 | — |
| Layer choice | attention-importance (KVComm-style), first, last, uniform | 3 | baselines for C3 and C1 | — |
| Token retention | 100, 50, 25% (CacheBack-style) | 3 | budget baseline and gate option | — |
| Reduced-relay fill | zeros vs mask | 1 | C3 | mask (if E3a holds) |
| Gate features | pre-transmission set; + post-transmission set | 3 | C1 ablation | — |
| Gate k (first answer tokens) | 1, 3, 5 | 3 | cost vs signal | — |
| Integration | bias β ∈ {−∞, −2, −1, 0, +1}; logit w ∈ {0, 0.5, 1, 1.5, 2} | 3 | coarse, then refine on dev | — |
| λ_c, λ_r | traced (Pareto), not tuned to test | 4 | operating points | — |
| Donor replicates | 3 per item | 2 | donor variance | 3 |
| Pool size | ≥ n_items (balanced) | 2 | donor reuse | power-set |
| n per arm | pilot → power simulation (provisional 200–300) | 2 / 5 | precision target: 95% CI half-width ≤ 6 pts on paired differences | — |

**Explicitly not swept** (with reason):
- clipping percentiles: the int4 failure is RoPE/axis, not clipping;
- symmetric vs asymmetric quantisation and group sizes: the KIVI result
  already decides it;
- 4-agent chains;
- MATH-500 and ARC: they do not test evidence relay. GSM8K stays as the
  one reasoning task.

---

## H. Resource and feasibility estimate

The hardware is one RTX 4090 (24 GB), bf16 7–8B. Per-item wall-clock
figures come from past runs [R] and are approximate:
- chain ≈ 8–10 s (Qwen2.5);
- text chain ≈ 7 s;
- RLM ≈ 30–60 s.

| Stage | Main cost | GPU-hours (approx.) |
|---|---|---|
| S1 pilot + E3a | 4 pilot runs + 2×(5 configs × 100) | 3 + 3 |
| E1 + E2 (Qwen2.5, n≈250, ~14 arms incl. donor replicates, 2 passage settings) | 250×14×2×9 s | ~18 |
| E1 + E2 on Mistral and Qwen3 non-thinking | ×2 | ~36 |
| E4 merge isolation (2 models, n=250, ~8 operators, children cached) | — | ~8 |
| E5a–c gate: dev (n=300 × ~12 actions on shared caches) + test (n≥300 × ~10 policies × 3 models) | — | ~30–40 |
| E6 systems profiling | repeated timed runs on a subset | ~5 |
| E7 generalisation (1 dataset × 2 models, Qwen3 thinking ≈ 3–5× tokens, one new family, one smaller scale) | — | ~40–60 |
| **Total** | | **~145–175 GPU-hours** (≈ 6–8 days of continuous 4090 time) |

Engineering (my side, CPU):

| Item | Effort |
|---|---|
| Latency profiler | 1 day |
| Merge operators + child-cache store | 1 day |
| Gate (dual-stream final-hop decoder, features, policy fit/eval, configs) | 2–3 days |
| Segment-mask F arm + sweep runner | 1 day |
| YAML experiment registry + run IDs | 0.5 day |
| Prompt-matrix tests | 0.5 day |

**Feasibility risks:**
- Qwen3 thinking-mode token budgets.
- Llama-3.1 access (still gated).
- A 4-agent or 4-child fan-in may not fit 24 GB at HotpotQA lengths
  (not planned).

---

## I. Decisions that need your approval

| ID | Decision | My recommendation |
|---|---|---|
| D-1 | Commit today's work to a new branch (`feat/reassessment-phase1`), separate from the parallel session's `kt/` work | yes, before any GPU run |
| D-2 | Primary direction: C1 (risk-aware relay control), with C2 as the foundation and C3 as a component; pre-registered kill criterion | yes |
| D-3 | Run S1 (pilot P1–P4) + E3a (mask vs zeros, Qwen2.5 + Mistral): ~6 GPU-hours | yes; the next step after D-1 |
| D-4 | Scope cuts in §G: no int6/int3/group-size sweeps; chain depth ≤3; fan-in ≤3; no MATH-500/ARC | yes; each is justified above |
| D-5 | Extra benchmark: 2Wiki (cheaper, already supported) **or** MuSiQue (harder, new loader) | MuSiQue if time allows; 2Wiki otherwise |
| D-6 | Extra model family: Llama-3.1-8B (gated; request access now) or Gemma-2-9B | request Llama access now |
| D-7 | Dev/test split: tune on HotpotQA *train* items (dev), evaluate on *validation* (test); never mix | yes |
| D-8 | Install `statsmodels` (GLMM sensitivity analysis) | yes |
| D-9 | Put the review text in the repo for exact attribution | please |
| D-10 | Paper retitle: drop "Worse Than Silence" (that claim is withdrawn) | yes; wording after E1 |
