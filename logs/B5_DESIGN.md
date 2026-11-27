# B5: fan-in isolation (design only, nothing implemented)

Written 2026-11-27. PLAN.md, Phase 2: "B5 fan-in isolation. Replace one sender at a time with wrong or none, permute the order, match
total length, and run the shift control. Add an aggregator-only baseline." Numbers marked (est.) are estimates; "measured" names the
file. Builds on `lakv/recursive_pipeline.py`, `scripts/recursive_poc_check.py` and `/c/Users/Student5/Projects/LAKV_runs/fanin_length_matched_design.md`.

## 0. What the fan-in is, and what is already there

HotpotQA's ten passages are split into `n_children` groups (default 2, `i % n_children`, so each child reads five passages). Each child
reads its group plus the question and writes up to 256 tokens; its cache goes into the aggregator, RoPE-shifted and concatenated
(`merge_child_kv`: child 0 unshifted, each later child shifted by the cumulative length before it); the aggregator answers (<=128 tokens) with
no passages of its own (`aggregator_sees_passages=False`). Measured so far (Qwen2.5-7B, n=100, `results/recursive_poc_check/run_20261009_125426`):
real `kv` 37 %, all children dropped (`kv_audit_dropped`, question only) 25 %, padded mismatched 8 %. n=50: zeroed and random 0 %.

Already implemented in the pipeline and the script (untested on GPU where marked in the code): substitution of one child (`causal_audit_child_idx`
an int) or all (`"all"`); modes `zeroed`, `random`, `mismatched`, `dropped`, `length_matched` (a donor child cache from a per-child-index pool,
within 5 %), `shift_control` (the real children with the RoPE geometry a donor of another length would have given: content intact, positions moved),
`reverse_child_merge_order` (a boolean), the `text` return channel, `aggregator_sees_passages`.

## 1. Arms

Notation: children c0, c1 (n_children=2). "Wrong" = a length-matched donor child cache from another question, same child index. "Empty" = see 2.

| # | Arm | What changes | Existing? |
|---|---|---|---|
| 1 | real | nothing (`kv`) | yes |
| 2 | wrong c0 | c0 replaced by a length-matched donor; c1 real | mode and int index exist; the run has not been done one child at a time |
| 3 | wrong c1 | the same for c1 | same |
| 4 | wrong both | both replaced (`"all"`) | yes (`kv_audit_length_matched`, "UNTESTED ON GPU") |
| 5 | empty c0 | c0 removed, **length kept** by a neutral filler cache of c0's real length | new (fan-in analog of D2's none_filler) |
| 6 | empty c1 | the same for c1 | new |
| 7 | dropped c0 / dropped c1 | the child's cache removed, merged cache shorter (positions of c1 move) | `dropped` exists; with an int index it removes one child |
| 8 | reversed order | real children, merge order c1, c0 | yes (`reverse_child_merge_order`) |
| 9 | shift c0, shift c1 | real content, donor-length geometry for one child | `shift_control` exists, per child index |
| 10 | aggregator floor | no child cache: `dropped` for all, aggregator sees the question only | yes |
| 11 | aggregator ceiling | no child cache, aggregator sees all ten passages (`aggregator_sees_passages=True`) | flag exists, not combined with dropped-all in a run |
| 12 | text relay | `return_channel="text"` (the children's decoded text in the aggregator prompt) | yes; differs by design (D6) |

"Aggregator-only baseline" is two arms because it can mean two things: the floor (10) says what the aggregator can do alone from the question,
the ceiling (11) what it can do if it reads all the evidence itself, with no children. Fan-in's value lies between them.

## 2. Matching total length

Replacing a sender must not change the merged cache's length, or the later children's RoPE positions move and the replacement is confounded
with a shift (this is exactly what `shift_control` measures).
- **Wrong**: the donor is within +/-5 % of the real child's cache length (as the chain). The residual length difference (up to about 100 tokens) is
  moved by the shift control (arm 9), which shows whether it matters.
- **Empty**: a *filler cache of exactly the real child's length* (neutral filler tokens forwarded through the model, the construction of
  `lakv/filler.py`, BOS first for Mistral); exact length, no content. This is the "none that keeps positions". The plain `dropped` arm (7) is kept
  to show what removing a child *and* moving the later positions does.
- **Total length**: report the merged cache length per arm and question; the filler arms equal real exactly, the wrong arms within 5 % per child.
- Zeroed and random keep length too but are out-of-distribution (garbled outputs, `kv_audit_zeroed` 0 % at n=50); they are not "empty" and are not part of B5.

## 3. Merge order

With two children there are two orders; reversing is confounded with *which child leads* (the unshifted position, CanonicalMerge's "directionality
flaw"). To permute properly use **n_children=4** (five-passage groups become 2-3 passages): four cyclic rotations plus the reversal (5 orders) of the real
caches, and for each one-sender replacement the replaced child's position changes with the order. Needs a `merge_order` list in
`RecursivePipelineConfig` in place of the boolean (new). Keep n_children=2 for the headline numbers (it is what exists); n_children=4 is a secondary
experiment, n=100.

## 4. Position-shift control

Exists. Run it per child (arm 9) and for both children at once, next to the wrong arms, so that a wrong-minus-real drop is read against
"real content, wrong geometry". If the shift alone moves accuracy, tighten the donor window (the design doc's condition) before reading arms 2-4.

## 5. Analysis

- Which child is replaced matters through where the **gold passages** are: with `i % 2` splitting, gold passage titles fall in c0, c1 or both. Load
  `gold_titles` (`with_gold_titles=True`) and report every one-sender arm split by "the replaced child holds 0, 1 or 2 gold passages". Without the
  split, a drop (or none) averages over questions where the replaced child was irrelevant.
- Exact McNemar for: real vs each replacement arm; wrong vs empty for the same child (is a wrong cache worse than an absent one, given equal length?);
  c0 vs c1 effects; real vs reversed; real vs each shift; and the floor/ceiling for scale. Holm over the pre-declared family.
- Timeout and garbage-signature scan of raw outputs, as in every earlier audit.

## 6. What can be reused and what must be new

Reuse: `RecursiveKVPipeline` and all audit modes, `scripts/recursive_poc_check.py` channels, the per-child `DiskKVAuditPool` + `LengthMatchedSource`,
`lakv/filler.py` (token streams), `scripts/compare_runs.py`, `lakv.stats`, the `text` channel, `shift_control`.

New: (1) the **filler child cache** mode (`kv_audit_filler`, per child index, length taken from the real child in the same run: no cross-arm
lookup needed because the real child cache exists when the arm is built); (2) `merge_order` permutations (n_children=4); (3) the combination
`aggregator_sees_passages` + all dropped as a named arm; (4) gold-title loading and the split report; (5) the fan-in script switches: it has no
`--protocol`, no fingerprint, no `--pool_hop2_only` (children are independent caches, no prefix property, so that option does not apply), no
delete-after-cell: the fan-in pool code path (`DiskKVAuditPool` built directly in the script) must be wired to the fingerprint and delete options.

## 7. Tests

Tiny random-weight model, CPU, fp32 and bf16, fake tokenizers:
- the filler child cache has exactly the real child's length and equals a forward pass over the filler ids; the merged length of arm 5/6 equals real;
- the merged cache for a one-child replacement equals a hand-built merge (replaced child's tensors in place, the other child untouched, shifts correct): extends
  `tests/test_recursive_kv_merge.py`;
- a donor within 5 % is drawn per child index; the same donor in repeated runs (seeded per question and child); a question with no donor is skipped;
- a permutation of the merge order permutes the merged cache layers as expected and the RoPE shifts follow the *physical* order;
- `shift_control` leaves the content tensors unchanged and moves only K positions by the stated delta;
- the floor (all dropped) falls back to the no-KV path, the ceiling's prompt contains all ten passages;
- byte-identity with the switches off; the golden test passes; no test touches the GPU.

## 8. Size, disk and time (est.)

- **n:** pilot n=100 (existing fan-in numbers are at n=50/100); n=300 for the arms that matter after the pilot, with Holm over the family.
- **Pool:** one pool of 100 donor *sessions*, both children: measured 11.34 GB for 100 donors (`LAKV_runs/pools/fanin_lm2`, Qwen2.5-7B HotpotQA, 113 MB per
  donor); no option-1 saving. The old pool has no fingerprint and was built before D3/D1/D4: rebuild under the setting used. n_children=4 donors are 4 smaller
  caches per session, about the same total (est.).
- **GPU hours:** a fan-in question costs about 10 to 15 s per arm (est.; the earlier runs saved no latency, `fanin_length_matched_design.md`).
  Pool pre-pass 100 sessions x about 12 s = 0.3 to 0.4 h. Core set at n=100: arms 1, 2, 3, 4, 5, 6, 8, 9 (two), 10, 11 = 11 arms x 100 x 12.5 s = 3.8 h
  (est., range 3.1 to 4.6 h); with the dropped one-child arms and the text relay (14 arms): 4.9 h. At n=300 the core set is about 11.5 h: run only the arms the pilot
  says are interesting. The n_children=4 permutation study at n=100: 5 orders x (real + one replacement) = about 10 arms = 3.5 h.

## 9. Risks

- **Gold placement** (section 5) can make one-sender effects look absent or huge by chance of the split; always report the split.
- **Real fan-in is only 37 %** (n=100), so the floor of 25 % (all children dropped) leaves a narrow window; one-sender effects may be small against it. n=300 may be needed.
- **The aggregator prompt claims "findings from multiple sub-agents"** in every arm, false when children are absent or wrong (known caveat in the pipeline's comments). A neutral
  aggregator prompt (D4's analogue) is needed for B5 and changes every arm's numbers: compare only within the prompt set.
- **Filler vs wrong:** a filler child carries no information but a long run of neutral text may still pull the aggregator; arm 5/6 versus arm 7 shows how much of "none" is position.
- **Determinism:** the fan-in prototype's run-to-run reproducibility is not documented as it is for the chain; run `logs/NOISE_BASELINE.md`'s identical rerun on a 20-question fan-in first.
- **Merge-order confound at n_children=2** (section 3), and that donors come per child index (donors of c0 are caches of a first-half group: a donor's passages are another question's).
