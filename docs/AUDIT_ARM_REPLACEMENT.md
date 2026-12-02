# What the zeroed, random, wrong and none arms replace (chain, HotpotQA, Qwen2.5-7B)

Read from the code only (2026-12-02, branch `exp/audit-checks`). No model was run.

## Where the receiver's own prompt lives

- The receiver's own prompt is never part of the relayed cache. `lakv/pipeline.py:748` builds it fresh for each hop with
  `_agent_input_ids` (system prompt, plus the user content). It is passed to `_generate` /
  `_generate_intermediate_with_hidden` as `input_ids`, next to the injected cache (`pipeline.py:~850-870`).
- Arm construction acts on `decompressed`, the cache the previous agent produced (`pipeline.py:~773-808`). The audit
  call is `apply_causal_audit(real_kv=decompressed, ...)` at `pipeline.py:798`.
- In the `A_nopass` configs of this matrix (`receiver_sees_passages=False`), `_agent_input_ids` gives hops 1 and 2 only
  the system prompt and `Question: <q>` (`pipeline.py:1046-1047`, `_question_only` at `:1703`). The passages reach the
  receiver only through the relayed cache.

## Table

| arm | what the receiver sees as its own prompt | what is replaced in the cache |
|---|---|---|
| real | its system prompt + question only (fresh `input_ids`) | nothing. The whole previous-agent cache is injected: the sender's system prompt, question and passages, its reasoning, and the stop token added by D3 |
| none | the same | the whole cache is dropped. `causal_audit_mode == "dropped"`: no injection, `pipeline.py:~815-824` and `_should_inject_kv` (`:689`) |
| zeroed | the same, unchanged | every K and V tensor of the relayed cache set to 0, same shape: `zero_kv`, `lakv/causal_audit.py:48-50`, called at `:564-565` |
| random | the same, unchanged | every K and V tensor of the relayed cache replaced by noise with the same mean and std: `moment_matched_random_kv`, `causal_audit.py:53-70`, called at `:567-570` |
| wrong | the same, unchanged | the whole relayed cache replaced by a real cache of another question, with cache and re-encoded text length within 5 %: `LengthMatched` donor via `causal_audit.py:588-594` and `lakv/b1.py:150-170` |

## Verdict

**No. In this pipeline the zeroed and random arms do not wipe the receiver's own prompt.** They replace only the relayed
cache, which is everything the previous agent had: its prompt, its question with the passages, its reasoning and the
stop token. The receiver's own prompt tokens are fed after the cache as normal input, at their normal positions
(`position_offset`), so the receiver can read its instruction and the question.

This is by code reading only. Finding 17 in `CLAUDE.md` is about the C2C audit (`C2C_external/lakv_pipeline_c2c_audit.py`),
where the receiver's own prompt does sit in the cache that was zeroed or randomised. That script is not in this
worktree and I did not read it. Its logic does not carry over here.

What the zeroed and random arms do remove, by design, is the sender's question and passages too. The receiver in
`A_nopass` has no other source for them, which is why the output is garbage. The 0.0 of those arms therefore says
"no usable relay gives no answer", and the output shows it (see `scripts/check_null_arms.py`). It is not evidence
about which part of the relayed content carries the answer. The `real_fill*` dose arms (`condition_plan.py:257`) are
the arms that vary this.

## If a segment-only perturbation were wanted

Not needed for the receiver's prompt, which is already untouched. If the aim were to perturb only the passage segment
and leave the sender's system prompt, question and reasoning intact, the smallest change would be to apply `zero_kv` /
`moment_matched_random_kv` to a slice along the sequence axis (dim 2) instead of to whole tensors, in
`apply_causal_audit` (`causal_audit.py:564-570`). `lakv/regions.py::region_ranges` already returns those ranges for
`mask_region`. This was not implemented.
