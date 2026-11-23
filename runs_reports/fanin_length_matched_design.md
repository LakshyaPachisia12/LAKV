# Length-matched donors for fan-in and RLM+KV (design only, nothing implemented)

Written 2026-11-16. Based on `lakv/causal_audit.py`, `lakv/recursive_pipeline.py`, `lakv/rlm_repl_kv.py` at `feb66ac` and the chain's `length_matched` mode on `exp/matched-donor` (`lakv/donor_traces.py`, `LengthMatchedSource`, `DiskKVAuditPool`). No code was written or run for this document. Items marked **[estimate]** are not measured.

## 0. Why

Today every `mismatched` arm routes through `_match_seq_len` (`causal_audit.py:68-89`): the donor cache is tail-truncated or zero-padded to the target's length. In the chain with passages visible this padding alone separated the arm from real and dropped (stage 3.1: length-matched 55.4% vs old padded 28.3% on the same 92 questions); with passages hidden it still cost about 12 points (stage 3.2 and the three donor seeds: length-matched 19.6–20.7% vs padded 7.6%, p 0.004–0.013). The fan-in and delegation "wrong cache" numbers (8.0% and 10.0%) were measured only with padding. The chain mode does not carry over for free, because both topologies post-process the substituted cache.

## 1. What each topology receives (why the chain design does not transfer unchanged)

| | Chain (done) | Fan-in | RLM+KV |
|---|---|---|---|
| Substituted object | hop's whole transmitted cache | each targeted child's whole cache (`causal_audit_child_idx="all"` = both children) | one `llm_query` child's cache, but only its **answer region** reaches the root |
| Pool key | receiving hop index (1, 2) | child index (0, 1) (`recursive_pipeline.py:656-657`, `agent_idx=target_idx` at `:674`) | single key 0 (`rlm_repl_kv.py:479`) |
| What a length-match must equal | total cache length | each child's total cache length | the child's **answer length** (`total - prompt_len`), not its total length |
| Post-processing after substitution | none | `merge_child_kv` RoPE-shifts later children (`:400-447`) | `splice_child_kv` drops first `answer_only_from` positions, RoPE-shifts the rest (`:432-443`) |

## 2. Fan-in

### Pool
- Per held-out question, run the real fan-in children exactly as the scored run does (`record_audit_pool` already exists and is keyed by child index) and keep each child's **full** cache, its token length, and its question key and text.
- Held-out questions come from `dataset[n : n + pool_size]`, same rule as the chain (never a scored question).
- Disk-backed (like the chain's `DiskKVAuditPool`), because in RAM 100 questions x 2 children would not fit.

### Donor choice
- For each substituted child i with real length `L_i`, pick a donor from child-i's pool with length in `[0.95 L_i, 1.05 L_i]`, excluding the same question key, seeded draw among candidates (`--audit_donor_seed`).
- Injected **unmodified**: no padding, no truncation. The checker asserts `pad_positions == 0` and the ratio window, as for the chain.
- If any substituted child has no donor, the question is **skipped** (counted wrong in full-n, excluded from the paired subset), as in the chain.

### (a) RoPE shift in `merge_child_kv`
- `merge_child_kv` computes each later child's shift from the actual tensor length of the children placed before it (`cumulative_len += int(kv[0][0].shape[2])`). A length-matched donor with its own length `L_d` is therefore placed correctly **by construction**: its K is rotated for its own local positions `0..L_d-1`, and later children are shifted by `L_d`, not by the real child's `L_i`.
- Consequences to be explicit about:
  1. The merged cache is up to about 5% longer or shorter than the real merged cache, and the aggregator's question tokens start at the merged length (position ids come from `merged_kv[0][0].shape[2]` in `_generate_with_injected_kv`; confirm at implementation time).
  2. A later child sits at positions shifted by `L_d - L_i` (at most about 5% of one child, roughly under 100 tokens) relative to the real run. This is a small relative-position change, not a corruption. Under the old padded arm the merge saw `L_i` exactly, but with zero positions inside it.
  3. With both children substituted, each is matched independently; the two donors may come from different questions (as in the old arm).
- **Control to add (cheap): `shift_control`.** Inject the REAL children but add an artificial gap of `L_d - L_i` positions (RoPE-shift only, no content change), to show the up-to-5% position drift alone does not move accuracy. If it does, the length window must be tightened (or ratio-balanced) before the result is read.

### Config names (mirror the chain)
`kv_audit_length_matched` as a new channel in `scripts/recursive_poc_check.py`, plus `--length_matched_pool_size`, `--donor_pool_dir`, `--audit_donor_seed`. Report with `kv`, `kv_audit_dropped`, `kv_audit_mismatched`, and optionally `kv_audit_shift_control` (above). Both-children substitution first (`causal_audit_child_idx="all"`), single-child substitution as a follow-up.

### How many donors
- Chain at pool 100: 8% skip (measured). Fan-in needs a match for **both** children, so the skip rate is about `1 - (1-s)^2` where `s` is the per-child miss rate. If per-child miss is about 5–8% at pool 100, expect **about 10–16% skip [estimate]**. Flag at 25%.
- Start with **100 held-out questions** (200 child caches). If the Mistral run (Part D, pool 64) shows a much higher skip rate, lengths are widely spread and pool size should rise.
- Measure before building: tokenise each child prompt (question + its passage half) on CPU for the first 200 HotpotQA validation questions and simulate the window; it takes minutes and no GPU. Generated child text adds about 96 tokens on average (measured on `run_20261009_125426`, median 84, max 256), so prompt length dominates.

### Disk / memory
Qwen2.5-7B stores 57,344 bytes per token (28 layers x K,V x 4 KV heads x 128 x 2 bytes). A child is roughly 1,000–2,000 prompt tokens plus about 100 generated, i.e. about 60–120 MB per child, about 120–240 MB per question. **Pool of 100 questions: about 12–24 GB [estimate]**, the same order as the chain's 29.4 GB (design doc). Loaded one donor at a time onto the GPU, as in `DiskKVAuditPool`.

### GPU time [estimate]
- Pool build: 100 questions x 2 children generation (~100 tokens each), about 10–15 s per question = **about 20–25 min**.
- Scored run, n=100: `kv` + `kv_audit_dropped` + `kv_audit_length_matched` (+ `shift_control`): the repo's earlier fan-in runs did not log latency, so this is unmeasured; assume 10–15 s per question per channel = **about 20–25 min per channel**. Total about 1.5–2 h with all four channels. Reuse the saved `kv`/`dropped` only if reruns reproduce bit-identically (they did for the chain; verify with a 20-question regression first).

### Baselines to compare against (v9 paper, Qwen2.5-7B, HotpotQA)
- n=100 fan-in, question only: real 37.0 / dropped 25.0 / mismatched (padded) 8.0, in `results/recursive_poc_check/run_20261009_125426` (real vs dropped p=0.050, real vs mismatched p=8e-05). Same-idx comparison, non-skipped subset.
- n=50 fan-in ladder (zeroed/random/mismatched): `results/recursive_poc_check/run_20260917_102302`.
- With passages: `results/recursive_poc_check_withpass/run_20261011_132223` (mismatched 30.0%).
- Prediction to register: length-matched sits near dropped (25%) not near padded (8%), as in the chain. If it stays near 8% the fan-in has a real "wrong content is harmful" effect the chain lacks.

## 3. RLM+KV delegation

### What actually reaches the root
`splice_child_kv(root_kv, child_kv, theta, answer_only_from=prompt_len_real)` drops the child's first `prompt_len_real` positions and keeps the rest. For the real run that remainder is the child's **answer region**. For the old padded arm the donor was first fitted to the real child's **total** length, so the root received donor positions `[prompt_len_real : total_real]`. That is the donor's *tail* (a slice of its prompt and answer, or its answer followed by zeros), not its answer region. The existing mismatched number (10.0%) is therefore confounded twice: padding and an answer-region misalignment.

### How a clean donor must be chosen
1. **Pool entry** = the donor child's answer region only: its K/V for positions `[prompt_len_d : total_d]`, plus `prompt_len_d`, the answer length `A_d = total_d - prompt_len_d`, the question key and text. The pool hook `record_audit_pool.add(0, q_key, kv_tuple, ...)` at `rlm_repl_kv.py:479` currently keeps only the full cache and not `prompt_len` (which exists at `:467-470`), so the pool record must be extended to store it.
2. **Match on answer length**: for a real child call with answer length `A_real = total_real - prompt_len_real`, pick a donor with `A_d` within the tolerance window of `A_real`. Do **not** match on total length.
3. **Splice with the donor's own boundary**: call `splice_child_kv(..., answer_only_from=prompt_len_d)`. The function shifts by `root_len - answer_only_from`, so the donor's answer K lands at root positions `root_len ... root_len + A_d - 1`, contiguous with the root cache, exactly like a real answer region. No padding, no truncation.
4. The first `answer_only_from` drop then removes the donor's own prompt, so the root never sees a different question's prompt tokens (the real run drops its prompt too, so this is like for like).
5. Skip rule: if no donor of the right answer length exists for a call, mark the session skipped (counted wrong in full-n, excluded from the paired subset).

### Window size matters here
Answer regions are short. Measured on the saved transcripts of `run_20260916_203322` (`kv` channel): 69 child answers over 50 sessions, mean 39 tokens, median 37, p10/p90 16/69, max 95. A pure 5% window on a 37-token answer is under 2 tokens. CPU simulation (resampling those lengths, 4000 trials per cell) of the per-call miss rate:

| donor pool size | window = 5% only | max(5%, 4 tokens) | max(5%, 8 tokens) |
|---|---|---|---|
| 60 | 7.6% | 2.6% | 1.1% |
| 100 | 3.2% | 0.9% | 0.3% |
| 150 | 1.2% | 0.3% | 0% |

A donor of about 100 answer regions gives a few percent per-call miss even with a strict 5% window. **Decision for you**: strict 5% (cleanest, parallel to the chain) or max(5%, 4 tokens) (still within a couple of tokens of the target). A session makes about 1.4 calls on average (0 to 7), so session-level skip is a little above the per-call rate.

### Pool, disk, GPU
- Answer regions are about 39 tokens x 57,344 B, about **2 MB each**, so a 150-entry pool is about **0.3 GB** (negligible).
- But each entry comes from a held-out **RLM session** (up to 10 turns, about 1.4 calls per session, 17 of 50 sessions made zero calls). 100–150 usable answer regions need about **75–110 held-out sessions**. Session latency was not logged in the saved runs, so I can only estimate about 40–90 s per session **[estimate]**, which gives **about 1–2.75 h for the pool pre-pass**. Measure 10 sessions first.
- Scored run n=50: channels `kv` (needed for the trajectory reference; it is reproducible under the determinism fix), `kv_audit_length_matched`, optionally `kv_audit_dropped`: about 20–60 min per channel.
- Because the model's trajectory diverges after the first spliced call, the match is made online at each call against that call's real child answer length (the real child still runs), as the current audit already does.

### Baselines (v9 paper, Qwen2.5-7B, HotpotQA, n=50, `results/rlm_kv_check/run_20260916_203322`, reproduced bit-identically by `run_20260918_113108`)
text 22.0 / kv (real) 24.0 / zeroed 8.0 / random 6.0 / mismatched (padded + tail-misaligned) 10.0. `run_20260922_093855` has the delegated-and-completed rate (kv 54%, mismatched 34%, zeroed 4%, random 0%). The delegated-and-completed rate and timeout rate are the more sensitive outcomes here (accuracy legs were underpowered), so a length-matched arm should be judged on those as well as EM/F1.
- Prediction to register: if the old gap came from padding and the tail misalignment, length-matched (answer-region) delegation should look like dropped/real on completion rate (about 40–54%); if wrong content truly misleads the root, it should stay near mismatched (34%).

## 4. Caveats
- RLM cannot reuse the chain's pool class as-is; both topologies need a small pool-record extension (store lengths and, for RLM, `prompt_len`). That would be a code change on `exp/matched-donor` once you approve.
- Both topologies still have the open choice of whether the donor's own prompt content (a different question's passages inside a child) should be allowed to matter; the design above uses the donor as it is, which is the cleanest analogue of the chain's `length_matched`.
- `matched_passages` and `matched_wrong_answer` analogues are out of scope here.
- Nothing here changes how the existing v9 numbers were produced; this is for a follow-up arm.
