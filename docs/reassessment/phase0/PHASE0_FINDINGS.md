# LAKV Phase 0: findings (CPU only, 2026-11-25)

Labels: [code] means verified by reading source. [data] means reproduced from saved results. [exploratory] means a post-hoc subgroup analysis. [lit] means read from a paper.

All scripts are in this folder. Each reads `results/` only and modifies no repository files.

## 1. How the substitution actually works [code]

**Chain** (`lakv/pipeline.py` `run`, `_generate`, `_generate_intermediate_with_hidden`)
- Receiver prompt positions start at the physical length of the injected tensor (`position_start = cache_seq_len + position_offset`). Every audit config uses offset 0.
- The attention mask is all ones over the whole cache.
- The chain never re-applies RoPE.
- The cache keeps whatever positions were baked in when it was computed.
- At hop 2, the substitution replaces the entire cumulative cache, including the scored question's own Verifier output. The final answer therefore depends only on the hop-2 substitute, so in the chain "mismatched" means one substitution at the Finalizer.

**Mismatched construction** (`lakv/causal_audit.py` `_match_seq_len`)
- The donor is truncated, or zero-padded at the end, to the real cache's length.
- Padded case: the donor sits at positions 0..Ld-1, followed by Z zero slots, then the receiver starting at Ld+Z. That is two perturbations at once:
  - (a) Z keys with logit exactly 0 and value 0, adjacent to the receiver;
  - (b) a relative-position gap of Z between the donor's end and the receiver.
- Truncated case: positions are consistent, but the donor's tail (end of its Verifier output) is cut, possibly mid-turn.

**Fan-in** (`lakv/recursive_pipeline.py` `run` and `merge_child_kv`)
- Each child donor is resized to the real child's length, and then child 2 is RoPE-shifted by child 1's resized length.
- Zeros can therefore sit in the middle of the merged cache and at its end.

**RLM+KV** (`lakv/rlm_repl_kv.py` `splice_child_kv`)
- The full donor child cache is resized, then sliced from the REAL child's `prompt_len`.
- The spliced segment is an arbitrary window of the donor (prompt framing, part of the answer, and/or zeros). It is not the donor's answer.

**Natural-length substitution**
- In the chain it needs no positional work. Removing the resize is enough, because receiver positions already follow the tensor length.
- In the fan-in, the cumulative shift already uses actual lengths.
- In RLM+KV, the pool must also store the donor's own `prompt_len`.

## 2. Resize audit [data]

Exact lengths come from `hop_stats.original_mb` divided by the bytes per token per layer (always an exact integer).
- n=50 runs: donor lengths are exact (items 50–69 were scored elsewhere).
- n=100 runs: donor lengths are bounded using the tokenizer prompt length plus a generation length in [observed min, 512+512]. The method was validated on scored items.

Resize counts:
- Every chain mismatched run (A, B_int8, B_int4_kivi, C, D; Qwen2.5, Mistral, Qwen3): about 46–54% padded and 46–54% truncated. 1 natural-length hop in about 1,000.
- Median pad about 500 tokens; maximum 3,000–4,000 tokens.

## 3. Headline decomposition [data, exploratory]

Qwen2.5 chain, n=100:

| Group | No cache → wrong KV |
|---|---|
| Surely padded (n=22) | 68% → 0% |
| Surely truncated (n=31) | 48% → 42%, p=0.5 |

Mistral chain, n=100:

| Group | No cache → wrong KV |
|---|---|
| Padded (n=21) | 38% → 0% |
| Truncated (n=34) | 38% → 41% |

Qwen3: no effect in any group.

Fan-in shows the same pattern: wherever any child was padded, wrong-cache accuracy is 2%.

Text relay uses the SAME donors (replay validated in 28/28 runs). Wrong-text harm is roughly flat across groups (+18 / +9 / +13 points), while wrong-KV harm goes +68 / +28 / +6. So the paper's "the cache amplifies harm" claim is an artifact.

Real vs mismatched in the truncated subset: +10 points (Qwen2.5) and +6 points (Mistral), neither significant. Content-specificity in the redundant-route chain is weak once zeros are removed.

## 4. Statistics [data]

- All Table 2 and Table 3 p-values reproduce exactly from the raw data.
- Donor-clustered bootstrap (20 donors) leaves the headline CIs excluding zero. Inference is not the problem; construct validity is.
- W4 confirmed: zeroed vs random timeouts b=0, c=2, p=0.50.

## 5. Literature [lit]

- **Cheng et al. 2608.04893:** uses a fixed within-batch derangement and claims every arm has "identical geometry incl. sequence length". In the synthetic cells, length is equal by construction. In the natural cells, padding is not stated. On Qwen3 they find deranged ≈ true (TOST-equivalent) and deranged ≥ no-relay. No K/V, layer or attention analysis; no gating; no misrouting scenario.
- **Zhang & Emu 2607.26773:** K=4 "approximately length-matched" donors; ∅ no-message baseline. The other-message effect is small and mixed in sign (−6 to +8 points) on Qwen3 4B/8B with thinking on. A K/V and layer attribution metric is defined but no results are shown.
- **Baquero & Brito 2607.01308 v2:** BagMerge/CanonicalMerge ordering; attention-mass analysis of prefix vs tail slots; HotpotQA bridge results. No substitution controls.
- **Brito & Baquero 2606.28958:** HMAC transport integrity. A learned/statistical detector of adversarial caches reaches only 0.354 recall at 5% FPR. Wrong-but-well-formed caches are explicitly out of scope.
- **Repair is covered:**
  - RelayCaching (ICML'26): recomputes mismatched positions in middle layers.
  - LatentRemedy (2610.18014): learned latent tokens after reused KV under a conflicting task; direct reuse can drop up to 90%.
  - SemShareKV: semantic reuse with an L2-deviation signal and selective recompute.
  - KVShareArena (2609.10266): benchmark of repairs across contexts and checkpoints.
  - None of these predicts harm per cache with accept/reject and AUROC.

## 6. CPU mechanistic probe for H4 [exploratory: Qwen2.5-1.5B, 8 items, no-generation cache]

`zero_pad_cpu.py`. Metric: KL from real to each condition on the next-token distribution at the end of the receiver prompt. Output: `zp_qwen25_1p5b.log`.

| Condition | KL | Zero-block attention mass | Outputs identical to real |
|---|---|---|---|
| Dropped (no cache) | 2.13 | n/a | 1/8 |
| Zero tail Z=64 | 1.8 | 0.38 | 0/8 |
| Zero tail Z=512 | 5.3–5.4 | 0.55 | 0/8 |
| Zero tail Z=2048 | 8.2–8.3 | 0.65 | 0/8 |
| Position gap only, Z=64 / 512 / 2048 | 0.42 / 0.53 / 0.44 | n/a | 5/8, 3/8, 4/8 |

The "zero tail" rows cover both variants, with and without the position gap; they come out almost identical.

**Reading:** the zero block, not the position gap, causes the damage. 64 zero keys already take 38% of the final token's attention (mean over layers and heads) and perturb the output about as much as removing the cache entirely. 512 or more zeros perturb it 2.5–4× more than removing the cache.

**Not yet run:** Qwen3-8B (QK-norm) and Mistral-7B contrasts. The permission check blocked the long CPU run.
