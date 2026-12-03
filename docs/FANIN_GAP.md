# Why fan-in cache (35.3) is far below fan-in text (48.7) (written 2026-12-03; read-only, no model was run)

Data: `results/matrix/fanin_qwen25_hotpot` (n=300) and the full logs in `logs/run_condition/Qwen2.5-7B-Instruct_0311af/hotpotqa_fanin_*`
(matrix-runner, read by absolute path). Numbers come from `scripts/check_fanin_pairs.py` and `scripts/check_fanin_gap.py`.

## What the code does (`lakv/recursive_pipeline.py`, protocol v2 path)

- Each child runs alone: its own chat (system prompt + its 5 passages + question), decoded from an empty cache, then the stop token is fed
  (`_run_child_v2`, 764-779; `_with_stop_tail`). Child 0 and child 1 never see each other. Passages go round-robin (`split_passages`, 144).
- Positions: both child caches start at position 0. `merge_child_kv` (468-520) keeps child 0 as is and re-rotates only the KEYS of child 1 by
  `shift = len(child 0 cache)` (line 504 and 509, `AnchorTable._rope_shift_k`); V is not shifted. Then K and V are concatenated along the
  sequence axis (519). Child 1 therefore sits at L0..L0+L1-1, and the aggregator's own tokens continue at L0+L1
  (`_decode_primed`, `position_ids = arange(cache_len, cache_len+prompt_len)`, 719). Positions are continuous, no gap, no overlap.
- BOS: Qwen2.5 has no BOS token, so no child cache carries one. What each cache carries is its own `<|im_start|>system ... <|im_end|>` start.
  Both full chat transcripts are kept, nothing is cut. (For Mistral each child would carry a BOS and the merged cache would hold two. The
  aggregator's own leading BOS is removed, `_without_leading_bos`, 807-812 and 827. Not an issue for this Qwen cell.)
- Cache arm, what the aggregator reads (logged prompt of qid 0, 110 tokens): the neutral `b1_explicit` system prompt, then
  `Question: <question>` and the assistant tag. No passages, no child text. The two children exist only in the cache (824).
- Text arm (821-823): the same system prompt, then `Sub-agent 0: <text><|im_end|>\n\nSub-agent 1: <text><|im_end|>\n\nQuestion: ...`
  in one user message (qid 0: 279 tokens, no cache). The children's outputs are token for token the same in both arms (300 of 300).

## Was A1 (cache = text) run for fan-in? No

`scripts/a1_cache_equals_text.py` (docstring line 4, import `LAKVPipeline` line 61) and `scripts/a1_cache_equals_text_v2.py` run the
chain pipeline (`A_nopass`, `LAKVPipeline`) only. No file of `scripts/a1_*` or `harness/a1_*` mentions `RecursiveKVPipeline` or fan-in. The one
saved gate run is `logs/a1_20261201_102526`: Qwen2.5-7B, `A_nopass`, n=50, FAILED on answer agreement 0.92 < 0.95 (token-level checks passed).
`logs/ARM_PARITY.md` line 14 says the fan-in was "not audited". `tests/test_recursive_kv_merge.py` checks the RoPE shift algebra on random
tensors (`test_merge_child_kv_matches_direct_rotation_from_zero`), not a model's logits. So merged cache = same stream as text is unverified.

## The failures (52 questions where real@text is right and real is wrong)

- Not garbled: 0 of 52 have CJK or repeated-character output; 0 hit a token limit. The aggregator answers 6 to 10 tokens in both arms.
- 23 of 52 are refusals or "None" ("The information is not provided in the given passages", "None", "Not enough information").
  Over all 300: the cache arm refuses 54 times, the text arm 18, the none arm 3.
- The rest are wrong entities (qid 34: "Screaming Trees" for gold "Letters to Cleo"; qid 67: "Alicia Keys" for "Usher").
- In 41 of the 52 the gold string is written only in child 0's output, in 3 only in child 1's, in 6 by both (2 are yes/no). In nearly
  every case child 1 says "None of the provided passages mention ...", and the cache aggregator repeats that denial.
  Ten examples are printed by `python scripts\check_fanin_gap.py --examples 10` (qids 2, 12, 34, 44, 49, 50, 51, 63, 66, 67). Typical (qid 44,
  gold Nelson Rockefeller): child 0 quotes "secretary of New York Governor Nelson Rockefeller's Committee"; child 1 says it found nothing;
  cache answer "The information is not provided in the given passages"; text answer "Nelson Rockefeller."

## The decisive table: accuracy % by which child wrote the gold string

| arm | c0 only (92) | c1 only (74) | both (55) | neither (58) | yes/no (21) | all |
|---|---|---|---|---|---|---|
| none | 8 | 9 | 53 | 0 | 71 | 19.3 |
| real (cache) | **11** | 51 | 76 | 7 | 57 | 35.3 |
| real@text | **55** | 51 | 80 | 0 | 62 | 48.7 |
| reverse_merge (n=100 only) | 77 | **7** | 56 | 14 | 67 | 45.0 |
| one_child_none_c1 (only child 0 left, n=100) | 77 | 0 | 56 | 14 | 67 | 43.0 |
| one_child_none_c0 (only child 1 left, n=100) | 3 | 52 | 62 | 0 | 75 | 34.0 |

(`reverse_merge` and the one_child arms ran on qids 0 to 99 only. Groups are by the children's own text, so they apply to every arm.)

- Cache and text agree on c1-only (51 vs 51) and differ on c0-only (11 vs 55). The cache arm gets almost nothing from child 0 over the
  none arm (11 vs 8).
- Reversing the merge order flips it exactly: with child 1 first and child 0 shifted, c0-only goes 11 to 77 and c1-only goes 51 to 7. So the
  effect follows the position in the merged cache, not the child or its content. The block placed last is read, the block placed first is not.
- Child 0 alone (child 1 dropped) reaches 77 on c0-only, better than text (55), because child 1's denial is gone.
- `shift_control` (real content, key positions moved to a donor's geometry) is unchanged (36.8 vs 38.0, p=1.0), so distance alone is not it.

## Verdict: (b) mostly a genuine limit of this merge, with (c) for the exact mechanism; a bug in the shift is unlikely

For (a), an implementation problem in the merge:
- The shift is the code path most likely to break, and it breaks child 1, not child 0. Child 1 is the child the aggregator reads correctly
  (51 = text), and child 0 is unshifted and exact (a prefix of its own causal stream). A wrong shift would hurt child 1 first.
- No gap, no overlap in positions; the algebra is tested; shift_control changes nothing.
- Still open: nothing checks the merged cache against a model forward pass (no A1 for fan-in), and no code was run on GPU for this.

For (b), a limit of merging independent caches:
- Position-following, symmetric under order reversal, sharp (77 vs 11). The aggregator attends to the block next to its own prompt and
  largely skips the earlier block. Two full chat transcripts (each with its own system prompt) in a row, where the second one never
  attended to the first, is not a stream the model saw in training. A real concatenated stream would have the second child attending to the first.
- The chain does not show this because each hop there extends one causal history.

Smallest GPU experiment that separates them (about 0.3 h, n=100, one arm, no donor pool):
a new fan-in arm `real@stream`: give the aggregator the same token stream as text ids. That is child 0's prompt + output + stop token,
then child 1's, then the aggregator prompt, one `generate()` call, no cache, no shift. Same tokens, same positions as the merged cache, but child 1
attends to child 0 (as in text) and the model decides everything itself. Read it with the table above:
1. `real@stream` also fails on c0-only (about 10 to 20): the model itself reads only the last transcript. The cause is the two-transcript
   layout, not the cache. Fix the layout (one user turn per child, one system prompt), not the merge. Verdict (b)/format.
2. `real@stream` recovers c0-only (about 50 or more): the cache merge loses child 0 and the text of the same stream does not. The cause is
   the independence of the two caches or the shift. Then run a CPU/GPU logit check (A1-style teacher forcing of the aggregator on the merged
   cache vs the stream) on 20 questions to find which. Verdict (a) or (b)/independence.
This needs a small new arm (not written). `lakv/b1.py` `restream_ids` is the chain's version of the stream. A zero-cost check first: nothing.

## Task 3: the earlier b5 result (`b5_fanin_iso_qwen25`, n=100) and this one

`scripts/check_b5_children.py` (paired, same qids as `real`):

| arm (what is replaced) | n | real | arm | only-real / only-arm | p | diff [95% CI] |
|---|---|---|---|---|---|---|
| one_child_none_c0 (child 0 dropped, removed from the merge) | 100 | 38.0 | 34.0 | 5 / 1 | 0.219 | +4.0 [0.0, +9.0] |
| one_child_none_c1 (child 1 dropped) | 100 | 38.0 | 43.0 | 20 / 25 | 0.551 | -5.0 [-18.0, +8.0] |
| one_child_wrong_c0 (child 0 replaced by a length-matched donor) | 98 | 37.8 | 33.7 | 5 / 1 | 0.219 | +4.1 [0.0, +9.2] |
| one_child_wrong_c1 (child 1 replaced by a donor) | 96 | 38.5 | 38.5 | 22 / 22 | 1.000 | 0.0 [-13.5, +13.5] |

The full `wrong` arm here replaces BOTH children by donors (`KV_ARMS["wrong"] = ("length_matched", "all")`); `none` drops both, so the
aggregator has only its own prompt. The b5 arms touch one child; `real` still has the other.

They are consistent, and b5 is the same finding seen from the other side. If only the last-placed child is read, then:
- replacing or dropping child 0 should change little (and it does: 34 vs 38, p=0.22; the 5 / 1 split is the c1-only questions that lose nothing
  and a few both-group ones), because child 0 contributes about 3 points over none;
- replacing child 1 should change a lot, but here it does not move accuracy (38.5 vs 38.5, p=1.0): swapping child 1 for a donor loses the c1-only
  questions (51 to 0) and gains the c0-only questions (11 to 73), with the two exactly cancelling in a net of 22 vs 22 discordant pairs.
  The CI is wide (+/-13.5) because the discordant pairs are many and go both ways. A "no difference" in a count of correct answers hid
  a large change in WHICH questions are right. The paired test only sees the net.
- the full `wrong` arm here takes out both children's real content and also gives the aggregator two wrong cache blocks, which the
  aggregator then reads (13.0 vs none 19.3 on 284 paired, p=0.0125): wrong content hurts below having nothing.
So "real = one_child_wrong/none" does not mean the children are unused. It means the cache carries about one child, and which one depends on order.
