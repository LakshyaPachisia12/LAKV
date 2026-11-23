# Ablations inside the causal audit (hidden setting `A_nopass`, Qwen2.5-7B, n=100)

Design only. No GPU, no code, no commit. Written 2026-11-17 on `exp/fanin-and-malformed`. Baselines to reuse, not rerun: `results/run_20261011_122408` (same idx): real `A_nopass` **52.0%**, `A_nopass_audit_dropped` **20.0%**, old padded mismatched 7.0%. Per-arm time about 8-10 s/question (measured 7.8-9.1 s/q for length-matched arms, 8-11 s/q for corruption arms), so **about 14-17 min per arm at n=100**. Items marked **[estimate]** are not measured.

## 1. (a) Layer ablation: relay only the first / middle / last third of the layers

### Does `LayerSelector` support it?
Yes for the selection itself, no for composing it with `A_nopass`.

- `LayerSelector._from_custom_indices(keep_indices, n_layers)` (`lakv/layer_selector.py:53-84`) builds a selector that keeps exactly the given indices (tier 1 = kept, tier 3 = dropped); `select()` (`:86-125`) returns only kept layers; `reconstruct()` (`:127-`) refills dropped layers (`zeros` / `nearest` / `interpolate`, `_zeros_like` `:169`).
- The pipeline picks it up through `PipelineConfig._custom_layer_indices` (`lakv/pipeline.py:276`) and the constructor (`:373-376`); reconstruction happens at the relay (`:485-488`).
- The evaluator only exposes four fixed presets, `C_random_20_s0/1/2`, `C_top20`, `C_bottom20` (`ABLATION_CONFIGS`, `lakv/evaluator.py:301-309`; resolved by `resolve_ablation_indices` `:312-331`, supporting only `random_select` and `fixed_select` with `side` first/last). **No contiguous-third or middle-third spec exists.**
- **Composition gap:** `_build_pipeline` handles `cfg_name in ABLATION_CONFIGS` first (`:509-530`) and returns before the `parse_audit_config_name` branch (`:532`) that sets `receiver_sees_passages` (`nopass`) and the audit mode. So an ablation config cannot currently be run hidden, and cannot be combined with `_audit_*`.

### Code change needed (small, additive)
1. Add a `range_select` spec type (start, stop) to `resolve_ablation_indices`, plus three presets. On the 28-layer Qwen2.5: first third = layers 0-8, middle = 9-18, last = 19-27 (9 / 10 / 9 layers). Layer counts come from the loaded model config as the existing function requires.
2. Let an ablation name carry the `nopass` setting. Either parse a `_nopass` suffix before the `ABLATION_CONFIGS` lookup, or move the `receiver_sees_passages` assignment ahead of that branch. Existing configs must keep their behavior (a regression test on `C_top20` / `C_bottom20` names, plus the usual 20-question regression for `A_nopass`).
3. Config names: `A_nopass_layers_first3`, `A_nopass_layers_mid3`, `A_nopass_layers_last3` (relay only those layers, rest reconstructed as zeros, matching what `C`/`D` do in the paper).

### Risk specific to this ablation (important)
With `reconstruction_strategy="zeros"` the dropped layers are **filled with zero K/V at every position, which stay in the attention mask**. Overnight 5/6 showed that zero-filled positions receive 0.39-0.44 of the last prompt position's attention mass (`zeromass_*`) and are what damages accuracy; hiding them restored most of it. So a layer ablation done the paper's way measures "this third present, other two thirds as zero positions attended to", not "this third present, rest absent". A real "rest absent" arm needs a **per-layer** hidden mask, which this code cannot express: HF takes one 2D `attention_mask` for all layers (the `_maskzero` flag, `lakv/pipeline.py` `_apply_hidden_mask`, masks the same positions in every layer). Options, in order of cost:
- **(i) Run it the paper's way** (zeros) and say so. Comparable to the existing `C`/`D`, cheap, but conflated with the zero-attention effect.
- **(ii) Zero-free variant:** feed only the kept layers' cache and let the other layers have a zero-length cache. Needs a model-side change (layers with no cache) and is not guaranteed to be supported by the cache classes; I did not check. Likely invasive.
- Recommendation: (i), with the zero-mass caveat written into the result, plus the existing random-20 and `C_top20/bottom20` as sanity anchors only if the new arms look odd.

### Arms, baselines, GPU time
Arms: the three above (n=100, same idx). Optional 4th: `A_nopass_layers_mid3_audit_dropped`-style combinations are not needed because dropped = no cache at all. Time: 3 x about 15 min = **about 45 min** (+ coding and CPU tests).

### Pre-registration (real = 52.0%, dropped = 20.0%; a third has 9-10 of 28 layers)
| Outcome (per third) | Reading |
|---|---|
| a third reaches >= ~45% (within about 7pp of real) | that depth band carries most of the usable content |
| a third is between ~25% and ~45% | partial content in that band |
| a third is <= ~22% (at dropped level) | that band alone gives nothing over no cache |
| a third falls below dropped (<= ~12%) | the zero-filled other layers hurt (the zero-attention effect), not missing content: do not read as "this band is harmful" |
| first / middle / last differ by < 8pp | no depth localisation at n=100; report as such |
| ordering last > middle > first (or the reverse) | localisation, but needs a replicate on Mistral before generalising |

At n=100 an exact McNemar needs roughly 12+ discordant pairs to reach p<0.05; two thirds within about 10pp of each other will not be separable, say so.

## 2. (b) Region ablation: relay only the passage-region or only the reasoning-region positions

### How regions are identified in the cache
Cache layout in the hidden chain (`A_nopass`; Reasoner sees passages, later hops do not):

- hop-1 transmitted cache = `[Reasoner prompt tokens][Reasoner generated tokens]`. The Reasoner prompt is the chat template of `system` + user message `"Context:\n[Title] sentences...\n\n...Question: <q>"` + assistant header (`_build_prompt`, `lakv/pipeline.py:~1375`; `_question_only` strips the Context block for later hops, `:1358`).
- hop-2 transmitted cache = hop-1 cache + `[Verifier prompt: system, question only, header][Verifier generated tokens]`.
- `LAKVPipeline._run_trace[agent_idx]` already records `prompt_ids`, `gen_ids` and `cache_gen_len` per hop (`lakv/pipeline.py:569-573`), so the **boundaries between prompt and generated tokens are known exactly** for every hop, from existing data.
- The **passage span inside the Reasoner prompt** is not stored but is computable on CPU: tokenise the template up to the character offset of `"Context:\n"` and of `"\n\nQuestion: "` (the marker `_question_only` already relies on, `:1363`) using the tokenizer's offset mapping; the span in between is the passage region. System-prompt tokens and the question tokens are separate small regions.

Regions then: **passage region** = Reasoner prompt tokens between the Context markers (about 1,000-1,500 of the roughly 1,534 hop-1 positions; q0 example); **reasoning region** = generated tokens of each hop; remainder = system / question / template tokens.

### Code change needed
1. A new corruption-style operator (alongside `trunc/pad/fill/fillhead` in `lakv/cache_corruption.py`) that takes a position set and either **drops everything outside it** or **hides everything outside it**, keeping positions of the survivors. The existing opt-in mask path (`_maskzero`, `hidden_mask_from_log`) already supports "hide these positions, RoPE positions unchanged" for chain hops and is the right mechanism: masking outside-the-region positions ≡ relaying only the region with true positions, which is exactly "relay only X". (Verified equivalent to key deletion on a tiny model, `tests/test_maskzero.py`.)
2. Region boundaries passed into the audit hook from `_run_trace` (prompt lengths, generated lengths) and the passage span from a tokenizer offset-mapping helper.
3. CPU tests: region masks partition the cache exactly, per hop, including hop 2's carried hop-1 regions; default off bit-identical.
Config names: `A_nopass_audit_real_region_passages`, `A_nopass_audit_real_region_reasoning` (each = "relay only this region, hide the rest").

### Risks
- **Contiguity:** hiding by mask keeps true positions (good) but the receiver's learned notion of an intact prefix is violated; the arm's meaning is "attends only to this region", not "model trained on this region alone".
- **Hop 2 composition:** the Finalizer gets hop-1 plus hop-2 content; define the region per hop and state whether "reasoning" means Reasoner only or both hops' generations. Pre-register the choice (recommend: both hops' generations).
- **Passage region may carry nearly all the information** and the reasoning region nearly none (or reverse); neither is a priori known. A three-way version (system+question only) is a cheap sanity floor: if "question tokens only" already scores near dropped, the design is working.
- Leaves open that the mask also removes attention sinks (first token); keep the first few tokens visible in every arm to avoid a confound (pre-register: always keep positions 0-3).

### Arms, baselines, GPU time
Arms: `region_passages`, `region_reasoning`, plus floor `region_question_only` (keep only system+question tokens). Baselines real 52.0 / dropped 20.0 reused. Time: 3 x about 15 min = **about 45 min** (same speed as the masked arms, 7.9-8.2 s/q measured).

### Pre-registration
| Outcome | Reading |
|---|---|
| `region_passages` >= ~45% and `region_reasoning` <= ~25% | information the receiver uses sits mostly in the (re-readable) passage region: relay value is largely the passages |
| `region_reasoning` >= ~45% and `region_passages` <= ~25% | the generated reasoning carries the usable content |
| both >= ~40% | redundancy: either region suffices |
| both <= ~25% | information is spread over both (or needs the template/question context): not separable by this cut |
| `region_question_only` ~ dropped (<= ~22%) | floor behaves as expected; the design is trustworthy |
| `region_question_only` well above dropped | the question/template tokens alone carry content: re-think the regions |

## 3. Switches already tested (no new runs needed)

| Switch | Levels already covered | Where |
|---|---|---|
| Cache content | real; zeroed; random; old padded mismatched; length-matched wrong (no padding); self-replay; dropped (no cache) | v9 results; `final_report.txt` Part B; session 1 logs (visible chain: LM 55.4% vs real 54.3%, dropped 57.6%; hidden: LM 19.6%). `matched_passages` / `matched_wrong_answer` arms exist but only smoke-tested (10 questions, `distractor_failed` skips): not tested at scale |
| Cache integrity | pad / fill / trunc doses (Qwen, hidden, n=100); attention-mask the modified positions (`_maskzero`) | `final_report5.txt`, `final_report6.txt` |
| Passage visibility | A vs `A_nopass`; gold-passage hiding at 0 / 1 / 2 / all hidden (real vs dropped gap -3 / +8 / +18 / +32pp) | `final_report2.txt` Part E; fan-in with-pass run |
| Topology | sequential chain; static fan-in (real 37 / dropped 25 / LM 11.6); delegation (RLM+KV) incl. LM | `final_report4.txt` |
| Model | Qwen2.5 (all arms); Mistral (visible LM, real/dropped/padded; hidden mask replication this session); Qwen3-8B (v9 audit, no dedicated length-matched or corruption arms) | `final_report2.txt` Part D; this session's Step 2 |
| Compression | A / B_int8 / B_int4_kivi / C / D under the padded audit | v9 audit tables; **these are superseded wherever they use the padded mismatched arm** |

**Not tested at all** (candidates, need new runs): any layer-band restriction, any region restriction, Qwen3-8B length-matched / dose arms, Mistral dose-response, fan-in dose-response.

## 4. Decisions I need from you

1. Layer ablation: accept running it the paper's way (zero-filled other layers, zero-attention caveat stated), or hold until a per-layer mask exists?
2. Region ablation: does "reasoning region" mean both hops' generations (recommended) or Reasoner only?
3. OK to keep positions 0-3 visible in every region arm as a fixed rule?
4. Order: I would run region ablation first (reuses the existing mask mechanism, no zero-attention conflation), layer ablation second. Agree?
