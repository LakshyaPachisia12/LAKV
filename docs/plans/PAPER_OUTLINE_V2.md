# Paper outline v2 (ARR resubmission, deadline 4 Jan 2027)

Written 7 Dec 2026. Built around the recommended thesis in `THESIS_DECISION_DEC7.md` §8. Numbers marked **[pending]**
depend on queue 2's X1–X4 runs (predictions in RESULTS_LOG R-022). Write the method, related work and setup now; they do
not depend on those runs.

---

## Working title

**"Absent Is Not Zero: How Relayed KV Caches Fail Between LLM Agents, and Training-Free Fixes"**

Alternatives:
- "Where Relayed KV Caches Go Wrong: Attention Allocation and Value Mismatch in Multi-Agent LLMs"
- "Mask, Don't Zero: …" (only if the paper narrows to thesis C)

## One-sentence pitch

Relaying KV caches between agents matches text when the cache carries the same content, and it fails in two distinct
ways that we can predict and fix: misplaced attention (fixable for free at the softmax) or values computed in the wrong
context (needs that context or text).

## Abstract (draft; bracketed parts are pending)

> Multi-agent LLM systems increasingly pass key–value (KV) caches instead of text, but audits of such relays disagree on
> whether and why they fail. We study a three-agent chain, a two-child fan-in and a model-driven delegation, on
> multi-hop QA, with paired causal audits.
> (1) With a content-matched text control, a relayed cache gives the same answers as text (within ±2 points on 4
> settings) while the receiver re-reads 13–22× fewer tokens.
> (2) Zero-filling missing cache entries, a common "no information" control, is not neutral. It scales each attention
> head's output by Z/(Z+m), so its harm is set by where 0 falls among the head's logits. Measured on [15] models from
> [8] families, models without QK-norm give zero slots 2–4× their normal attention and collapse, while models with
> QK-norm ignore them. [A pre-registered prediction on 8 unseen models held on N/8.] Masking is the exact fix.
> (3) In fan-in, the aggregator under-reads the child cache farther from it in position. Aligning the children's ends
> recovers 13 points with no recomputation [and the loss grows with distance, not competition].
> (4) In delegation, an answer spliced without its context is misread (−17 vs text) [and restoring the context closes the
> gap].
> We distil these into a training-free relay protocol.

## Contributions (as the intro will list them)

1. **A fair comparison.** The content-matched control resolves the reviewers' confound. The cache ties text on content
   and costs far less re-reading. Answers why earlier "latent beats text" reports (e.g. When Latent Agents Lie) compare
   unequal evidence.
2. **The zero-fill mechanism** (headline). The exact damping form; the per-head log-partition measurement; the
   architecture law with a prospective test; the reconciliation of Cheng et al. and 2605.30574; masking as the correct
   null and the correct fix.
3. **An attention-allocation account of fan-in**, with a free fix (shared-end alignment) and a distance test.
4. **A two-type taxonomy** (allocation vs value error) and the relay protocol that follows from it.

## Section plan (8 pages, ACL long)

| § | Content | Figures and tables | Source |
|---|---|---|---|
| 1 Intro (1 p) | Problem, why audits disagree, the 4 contributions | **Fig 1:** the two failure types on one diagram (chain / fan-in / delegation, each marked "allocation" or "value") | new |
| 2 Related work (0.6 p) | KV relay (KVCOMM, KVComm, C2C, LatentMAS); audits (Cheng et al., Latent Agents Lie, 2605.30574); parallel encoding (APE, PCW, Parallel-Synthesis); sinks and QK-norm (Gu et al., ValueDiff, gated attention); ablation practice (Zhang & Nanda; Geva knockout) | — | THESIS_DECISION §4–5 |
| 3 Setup (1 p) | Topologies; arms (real / none / wrong / zeroed / masked / text / same-content text); protocol v2 (frozen settings, neutral prompts, length-matched donors); stats (exact McNemar, bootstrap, Holm, TOST); models and data | **Table 1:** arms and what each tests | PROTOCOL_V2, R-009 |
| 4 Relay vs text (1 p) | Causal audit (real ≫ none ≈ wrong); same-content tie; cost | **Fig 2:** accuracy vs receiver prefill (Pareto, 4 settings); **Table 2:** audit + TOST | R-009, R-011, R-019, R-021 (thinking) |
| 5 Zero-fill (2 p) | Derivation (one line, cite softmax-off-by-one); measured capture vs intact; log Z per head; QK-norm split on all models; prospective test; zeroed = none on QK-norm models (behavioural); masking recovers +19/+27; dose curve | **Fig 3:** zeroed ÷ intact per model, coloured by QK-norm, pre-registered models marked; **Fig 4:** accuracy vs predicted damping (dose grids) | R-004–R-007, R-017, R-019 obs. 1, X1, X2, c1 grids |
| 6 Fan-in (1 p) | The loss; abstention signature; right-aligned / bias / re-encode; distance test; per-block attention; Mistral no-harm; Qwen3 | **Fig 5:** accuracy by gold-child group per merge; block attention | R-013, R-016, X3, F3 |
| 7 Delegation (0.6 p) | Used (+26) but misread (−17); error types; prefix-kept and bare-text arms | small table | R-020, X4 |
| 8 Protocol and discussion (0.6 p) | The three rules; when to relay a cache vs text (cost); limits | **Table 3:** naive vs protocol vs text per topology | all |
| Limitations | 7–8B, same model across agents, QA tasks, one seed (greedy), QK-norm correlational, EM strictness, equivalence margin set after 4 of 6 cells | | |

**Appendix:** full per-cell tables, prompts (export_prompts), per-layer attention, the withdrawn claims and why
(zero-padding artifact), MuSiQue / GSM8K / template robustness, timing (medians only).

## What to cut from the old draft

- The "wrong is worse than none" section and every number from the old protocol (`acl_latex.tex` §4.1).
- Compression appendices (int4, KIVI, rotation, nibble packing). At most one sentence.
- RLM nondeterminism, the C2C appendix, the timeout-rate signal.
- Layer-selection Mistral detail. Keep only the masked-vs-zeroed result.

## Reviewer response letter (map each point)

| Reviewer point | Response |
|---|---|
| Novelty vs Cheng et al. / Zhang & Emu / CanonicalMerge | §5 explains Cheng et al.'s unexplained zero-arm split and gives a predictive mechanism; §6 adds a training-free fan-in fix that their merge taxonomy lacks; §8 protocol. |
| Content confound (wrong cache had passages, wrong text didn't) | Content-matched arms (§4): tied on 4/4 settings, wrong ≈ wrong@text. |
| Prompts mention content that isn't there | Protocol v2 neutral wording, true in every arm (§3, appendix prompt audit). |
| Timeout statistics error | Withdrawn; Holm throughout. |
| Coverage: topologies only on Qwen2.5, only 7–8B, Qwen3 non-thinking | Chain on 3 models and 2 datasets (+MuSiQue); fan-in on 3 models; delegation on 2; mechanism on [15] models, 1.2B–8B; thinking mode (R-021). |
| Withdrawn headline | State openly: found by our own audit (zero padding), and it led to §5. |

## Writing schedule

| Dates | Write |
|---|---|
| 8–10 Dec | §3 setup, §2 related work, §5 derivation, response-letter skeleton |
| 11–14 Dec | §4 (data complete), §6 once X3 lands, figure scripts |
| 15–18 Dec | §5 results (X1/X2/dose grids), §7 (X4), §8 |
| 19–24 Dec | Intro and abstract last; limitations; appendix |
| 26 Dec–2 Jan | Full read, `make_tables.py`, consistency pass, the guide's review |
| 3 Jan | Submit (one day of slack) |
