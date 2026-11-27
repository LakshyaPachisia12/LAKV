# Donor-pool disk: sizes of the planned v2 cells and ways to cut them

Read-only analysis, 2026-11-27. Nothing here is implemented. Arithmetic is shown so each number can be redone; the
three measured anchors are marked **measured**, everything else is derived from them and is an estimate.

## 1. What a pool is, and what decides which donor is chosen

- The length-matched ("wrong") arm needs a pool of **100 held-out chains** (`--length_matched_pool_size 100`). Each chain
  stores two caches on disk: the cache handed to the Verifier (hop 1) and the cache handed to the Finalizer (hop 2),
  `lakv/causal_audit.py::DiskKVAuditPool`. The pool is 100 chains whatever n is, so **the size does not depend on n**:
  an n=100 cell and an n=300 cell build the same size of pool (from different held-out questions, `dataset[n:n+100]`).
- All arms of one run share one pool already (only the wrong arm and the `lm_*` corruption arms read it). It is rebuilt
  unless it is marked complete and has 100 donors per hop (`_build_donor_sources`); that check does not look at the
  model, penalty, prompts or switches.
- **The chosen donor is `rng.choice(eligible)`**: `eligible` = pool entries within +/-5% of the target length, taken from
  `index.json` (key, length, order), and `rng` is one `random.Random(audit_donor_seed)` shared by the whole run. So the
  choice depends on the index and the rng stream, **not on the tensors in the `.pt` files**. Any option that keeps
  `index.json` (same entries, same order, same lengths) and the draw order leaves every donor choice unchanged. The
  hop-2 target length depends on what the Verifier generated, so the choices cannot be listed before the run.
- Only the uncompressed chain `A` (and `A_nopass`) has a pool of this kind (`AUDIT_NEW_MODE_BASES`).

## 2. Size per cell type (100 donors)

KV bytes per token = layers x 2 (K and V) x KV heads x head dim x 2 bytes (bf16): Qwen2.5-7B 28x2x4x128x2 = 57,344;
Mistral-7B-v0.3 and Llama-3.1-8B 32x2x8x128x2 = 131,072; Qwen3-8B and Qwen3-4B 36x2x8x128x2 = 147,456. Tokens per chain
= mean hop-1 plus hop-2 cache length in the saved wrong-arm cells (`configs/headline_cells.json`; HotpotQA 3,523 to
3,794, 2Wiki 2,651 to 2,794). Anchors, **measured**: the saved n=300 Qwen2.5 pool was 18.9 GB for 100 chains (189 MB per
chain); the smoke run was 2.26 GB for 10 chains (226 MB per chain); the formula gives 205 MB, between the two.

| Cell type | Tokens per chain | MB per chain | Pool of 100 (GB) | Fits in the 27 GB now free? |
|---|---|---|---|---|
| Chain, Qwen2.5-7B, HotpotQA (n=100 and n=300 alike) | 3,573 | 205 | 20.5 (measured 18.9; smoke would give 22.6) | yes, 6 GB left |
| Chain, Qwen2.5-7B, 2Wiki | 2,689 | 154 | 15.4 | yes |
| Chain, Mistral-7B or Llama-3.1-8B, HotpotQA | 3,794 | 497 | 49.7 | **no** |
| Chain, Mistral-7B or Llama-3.1-8B, 2Wiki | 2,794 | 366 | 36.6 | **no** |
| Chain, Qwen3-8B or Qwen3-4B, HotpotQA | 3,523 | 519 | 51.9 | **no** |
| Chain, Qwen3-8B or Qwen3-4B, 2Wiki | 2,651 | 391 | 39.1 | **no** |
| Fan-in, Qwen2.5-7B, HotpotQA | (two children) | 113 (measured: 11.34 GB / 100) | 11.3 | yes |
| Fan-in, Qwen2.5-7B, 2Wiki (x 2,689 / 3,573) | | 85 | 8.5 | yes |
| Fan-in, Mistral-7B / Llama-3.1-8B (x 2.29) | | 259 | 25.8 (HotpotQA), 19.4 (2Wiki) | marginal, alone |
| Fan-in, Qwen3-8B (x 2.57) | | 291 | 29.1 (HotpotQA), 21.9 (2Wiki) | HotpotQA no |
| RLM probes, Qwen2.5-7B | answer region only | 1.95 per entry (measured: 41 MB / 21) | about 0.8 for 420 entries (n=300, about 1.4 calls per question, assumed) | yes |
| RLM probes, Mistral-7B (x 2.29) | | 4.5 per entry | about 1.9 | yes |

What the table says: **a Qwen2.5-7B chain pool fits, one at a time, with 6 to 12 GB to spare. No Mistral, Llama or Qwen3
chain pool fits on this drive**, and two pools at once never do. Fan-in is half the size of a chain pool per model. RLM
pools are negligible. The 2Wiki and RLM-count figures are less certain than the HotpotQA ones (2Wiki tokens per chain
come from the saved cells, but its pool has not been built; RLM entries per question are an assumption).

Not counted: `matched_passages` / `matched_wrong_answer` traces are token ids only (kilobytes), and the result
folders (26 MB per n=300 run). Rebuilding a pool costs 100 chains x 10.03 s = 17 min on the Qwen2.5-7B
(`logs/GPU_RUN_PLAN.md`, measured on A1; other models not measured).

## 3. Options (donor choice unchanged in every one except where marked)

| # | Option | Disk saved | Extra GPU time | Risk to byte-identity | Files that change |
|---|---|---|---|---|---|
| 1 | **Store the hop-2 cache only; slice the hop-1 cache out of it.** The hop-2 cache starts with exactly the hop-1 cache (the Verifier continues the cache it was handed). Checked on the tiny CPU models, fp32 and bf16, Qwen-style and Mistral-style, with and without D3 and D1: bit-for-bit equal. Not yet checked on a real pool file. | 47.6% of every chain pool (hop 1 is 0.476 of the tokens in the saved n=300 cell): Qwen2.5 HotpotQA 20.5 to 10.7 GB, Mistral 49.7 to 26.0, Qwen3-8B 51.9 to 27.2, 2Wiki Qwen3-8B 39.1 to 20.5. Not applicable to fan-in (the two children are independent caches). | none (loading a slice with `mmap` costs nothing worth measuring) | **none**: a slice of identical tensors is identical; index lengths and order unchanged. Needs a test that asserts bit equality on the tiny models, and a pool-format version number so an old pool is rebuilt, not misread. | `lakv/causal_audit.py` (`DiskKVAuditPool.add`, `select_length_matched`, index format), tests |
| 2 | **Delete a pool when its cell finishes** (`--delete_pool_after_cell`). Delete only after the arm's summary is `completed` and saved. | the whole pool, 15 to 52 GB, at once. The peak while the cell runs is unchanged. | 17 min for each later run that needs the same pool again (a repeat, or the next pilot step) | none for the results; a crash before completion keeps the pool, so resume works. Cost is only a rebuild, which is deterministic under greedy decoding. | `lakv/evaluator.py` (`_build_donor_sources` and the end of a cell), `scripts/rep_penalty_rerun.py` |
| 3 | **Share one pool across the steps of one cell family.** D2, D11 and D9 do not change any chain's tokens, so pilots 4 to 6 (D2 filler, D11, D9) can reuse the pool built for pilot 3 in the same model, dataset and penalty. Needs a fingerprint file in the pool directory (model, dataset, penalty, the switches that change content: D3, D1, D4, held-out slice, commit) and a refusal to reuse on a mismatch. Today a pool is reused on size alone, so a stale pool could be picked up silently after D1, D3 or D4. | one pool instead of one per step (saves one 15 to 52 GB pool per extra step if the pools were kept), and 17 min per step | **minus** 17 min per step | none if the fingerprint is right; **a correctness risk without it** (silent reuse of a pool from other code). Pools are NOT shareable between v1 and v2 (D3, D4, D1 change the cached tokens), between penalty 1.0 and 1.05, or between models. | `lakv/evaluator.py`, `lakv/causal_audit.py` (fingerprint), tests |
| 4 | **Rebuild donors on the fly from token traces.** Store each held-out chain's token ids only (kilobytes) and prefill the chosen donor's caches when it is picked. The machinery exists (`TraceStore`, `TraceReplaySource`, `rebuild_cache` in `lakv/donor_traces.py`, used for `matched_passages`). | about 100%: 15 to 52 GB to under 10 MB | the donor pre-pass (100 chains, 17 min) still runs once to get the tokens; each substitution adds a prefill of 1.6 to 2 k tokens: about 0.15 to 0.4 s each (**estimate, not measured**), so 2 x 300 = 600 substitutions is about 2 to 4 min | **donor choice: none** (lengths come from the same pre-pass). **Tensor values: yes.** A cache built by one prefill is not bit-equal to one built by prefill plus incremental decode (bf16 rounding), so recipients can generate differently on some questions. Cells run this way are internally reproducible but not bit-comparable with a stored-cache pool. | `lakv/causal_audit.py` or a new pool class, `lakv/donor_traces.py`, `lakv/evaluator.py`, tests |
| 5 | Keep only the donors that were chosen (prune after the cell). | about 37% at n=100 and about 5% at n=300 (each donor is eligible for about 18% of the questions; share never chosen = 0.99^n = 0.366 and 0.049) | none | the run needs the whole pool anyway (hop-2 targets depend on generation), so the peak is unchanged; a rerun of the pruned cell cannot choose a donor that was pruned. **Not recommended.** | `lakv/causal_audit.py`, `lakv/evaluator.py` |
| 6 | Put the pool on another drive (`--donor_pool_dir`). | all of it from this drive | read speed only | none | none (a path) if a drive with 50 GB free exists |
| 7 | Share one pool across n=100 and n=300 cells by fixing the held-out slice. | one pool per (model, dataset) instead of one per cell | none | **changes which donors exist, so changes which donor is chosen.** Excluded by the constraint; listed so the option is not rediscovered. | evaluator |
| 8 | Lossless compression of the `.pt` files. | about 10% (bf16 KV does not compress well; estimate) | CPU time per load | none | `causal_audit.py` |

## 4. Recommendation

1. **Do option 1 first** (hop-2 file only, hop 1 sliced from it): it removes 47.6% of every chain pool, costs no GPU
   time, and cannot change a donor choice or a tensor; prove it with a bit-equality test on the tiny models before any
   real run, and version the pool format.
2. **Add option 2 with the option-3 fingerprint**: delete a pool when its cell family is done, keep it across pilot steps
   4 to 6 of the same cell, and refuse to reuse a pool whose fingerprint differs.
3. Even after 1 and 2, Mistral, Llama and Qwen3 HotpotQA chain pools are 26 to 27 GB, as big as the free space: run those
   one at a time, or point `--donor_pool_dir` at another drive (option 6) if one exists.
4. **Use option 4 only if a model's pool still does not fit**, and only with a printed check on 20 questions (rebuilt vs
   stored cache difference, and how many substitutions change the recipient's answer); mark such cells as "rebuilt donors".
5. Do not implement options 5, 7 or 8; and the pilots of steps 1 to 3 (D3, D1, D4) each need their own pool, so delete
   those after their cell.

Not verified: the real-model prefix property (only tiny models), the per-substitution prefill time, 2Wiki and RLM entry
counts, and the free-space figure (27 GB was the figure on 2026-11-26 and the drive is shared).

## 5. Status (2026-11-27)

Option 1 is implemented as `--pool_hop2_only` (run.py): `DiskKVAuditPool(hop2_only=True)`; the pool index gains
`"hop2_only": true` (a default pool's index is unchanged). Every chain's prefix property is checked bit for bit when it is
added, and hop 1 is stored on its own if it ever fails (counted in `n_hop2_only_fallbacks`). Tiny-model tests: sliced
donors bit-equal in fp32 and bf16, same index, same donor drawn for every draw. For real weights run
`scripts/check_pool_prefix.py` (5 chains, then deletes only its own two directories). Not run yet.
