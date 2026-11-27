# B1: content-matched four-arm control (design only, nothing implemented)

Written 2026-11-27. PLAN.md, Phase 2: "B1 content-matched text control. Four arms: real text, real cache, wrong text, wrong cache.
The wrong donor evidence is the same, with the same length and the same format, in both channels." Numbers marked (est.) are
estimates; "measured" says where they come from. The re-tokenization property of `docs/PROTOCOL_V2.md`, section 6, point 10 is assumed.

## 0. The question, and why the existing arms do not answer it

The reviewers' question: is the harm of a wrong relayed cache specific to the cache channel, or is it ordinary distractor harm
that a wrong *text* would cause too? That needs the same wrong material delivered once as cache and once as text.

The existing arms differ in more than the channel:

| Existing arm | What the receiver gets | Problem for B1 |
|---|---|---|
| `A_nopass` (real cache) | a cache standing for the sender's whole stream: its system prompt, **its passages and question**, its reasoning, stop token | the reference |
| `A_nopass_audit_length_matched` (wrong cache) | the same, from a donor chain, within +/-5% of the real cache length | the reference |
| `text_agent_nopass` (real text) | the sender's **reasoning text only**, in a user message ("Reasoner's response: ...") | **no passages**: in the hidden-passage setting the receiver sees only a bare question, so this arm has strictly less evidence than the cache arm |
| `text_agent_nopass_audit_mismatched` (wrong text) | another held-out question's reasoning text, any length | no donor passages, no length match, a different donor draw than the wrong cache |

So today's real-text vs real-cache gap mixes channel with content (passages missing) and structure (user message vs continued chat,
D6). B1 must give both channels the same material in the same format.

## 1. The four arms and exactly what the donor material is

Setting: Qwen2.5-7B, HotpotQA, hidden-passage chain `A_nopass` (receivers see only the bare question), Reasoner -> Verifier -> Finalizer,
D3/D1/D4 on (the v2 stream), D2/D11/D9 as in the other v2 pilots.

The material relayed to a receiver is, in every arm, one **stream**: `[Reasoner system prompt][user: its passages + question][assistant:
its reasoning][stop token]`, and at hop 2 also `[Verifier prompt][Verifier turn][stop]`. This is what the cache arms already carry
(`relayed_turn_ids`, `lakv/protocol.py`).

| Arm | Stream | Channel |
|---|---|---|
| real cache | the question's own chain | the KV cache of that stream (as now) |
| real text | the question's own chain | **the same stream decoded to text** (special tokens written out), re-encoded, and given as the receiver's context |
| wrong cache | a donor chain's stream, same hop | the donor's stored cache (as now) |
| wrong text | **the same donor chain's stream**, same hop | the donor's stream decoded to text, re-encoded |

"Donor passages plus donor reasoning" is exactly the donor stream: its user message holds the donor's passages and question, its
assistant turn holds the donor's reasoning. The wrong text arm therefore carries the donor's passages as readable text, which the
existing wrong-text arm does not.

Format is the same in both channels because the text arm is the *decoded stream*, not a user-message wrapper: same chat template,
same role markers, same stop tokens, same position of the receiver's own prompt after it. (This is deliberately not `text_agent`'s
format; see section 5.)

Optional isolation arms (section 8): **text-ids**, where the stream is fed to the receiver as the very same token ids (A1 v2's
`run_text_chain_v2`), no decode and re-encode. Real text-ids vs real cache is A1 itself (same tokens, cache vs recomputation);
comparing text-ids with the decoded text arm isolates the re-tokenization effect.

## 2. How the donor is chosen; reuse of the length-matched pool

- **One donor per question and hop, shared by both channels.** The donor is drawn once (seeded, `audit_donor_seed`, crc32 per question
  and hop as the fan-in modes do, so a skipped question never shifts another's draw) and *recorded*; both the wrong cache and the wrong
  text arm read the record. A test asserts the same donor key in both arms for every question and hop.
- **Reuse the existing pool**, `DiskKVAuditPool` of 100 held-out chains (`dataset[n:n+100]`), `--pool_hop2_only` (10.7 GB for 100 chains
  at Qwen2.5-7B HotpotQA, est., from `logs/POOL_DISK_OPTIONS.md`), its fingerprint, delete-after-cell.
- **One addition to the pool: the donor's token ids.** Today an entry holds the cache and the question text, not the ids the cache
  stands for, and the text arm needs them. During the pre-pass the pipeline already has `prompt_ids`, `gen_ids` and the D3 tail per
  hop (`HopIds` records them in the tests). Store the hop-2 stream ids (hop 1's are its prefix, the same property that makes
  `--pool_hop2_only` exact) as a sidecar in the index entry: about 3.6k ints per chain, under 1 MB per pool (est.). The fingerprint
  gets a field saying the pool has ids; an old pool without them is refused for B1.
- **Eligibility is checked in both channels** (section 3), so a donor is only usable if its cache length *and* its text-arm token length
  are within tolerance.

## 3. Matching length between the channels, given re-tokenization

The cache arm's length is a count of cache positions (the donor stream). The text arm's length is the token count of the re-encoded
decoded stream, which may differ from the cache's by decode-encode drift (`docs/PROTOCOL_V2.md`, section 6, point 10).

Expectation, to be tested, not assumed: with the stream decoded as a whole (not wrapped in a user message), Qwen re-encodes to exactly
the same ids; for Mistral the first-token effect of point 10 came from the newline that precedes the text in `text_agent`'s message and
may vanish when `[/INST] The` is decoded and re-encoded in place. If it does not vanish, the difference is about one token per turn.

Either way it is tiny against a 5% window (about 150 tokens of 3.6k), so the rule is:
1. target lengths: the real arm's cache length `L_cache` and the real text-stream's token length `L_text`, both per hop, per question;
2. a donor is eligible if its cache length is within 5% of `L_cache` **and** its re-encoded text-stream length is within 5% of `L_text`;
3. the pool index stores both lengths per entry (the text length is computed once, on CPU, from the stored ids);
4. every question's report row carries `L_cache`, `L_text`, the donor's two lengths, and the per-turn token difference between channels;
   a summary line gives the distribution (mean, max) so "same length" is a measured statement, not a claim.

Skips: the length-matched arm skipped 12 of 300 at one-channel matching (measured, `results/v13_n300`). Matching in two channels can only
skip more; expect a few points more (est.) and report the paired n. The same skipped question is skipped in both wrong arms by construction.

## 4. Prompt template

The neutral set (D4, `PROMPT_SETS["hotpotqa_neutral"]`) for every hop and every arm, so no arm is told something false about its context.
One **known problem to fix before B1**: the neutral Verifier prompt says "Your context may or may not include earlier work **on this
question** by another agent". In a wrong arm the earlier work is on *another* question, so "on this question" is not true there
(true for "may or may not", but it still asserts what the work is about). That already holds for the existing wrong-cache arm. B1 needs
a wording true in all four arms ("earlier work by another agent"), with a test that checks every sentence of every receiver prompt
against every arm (the existing `false_claims_for_hop` check, extended to the wrong arms). This is a new prompt set
(`hotpotqa_neutral_b1`), compared only within itself, like every prompt set.

## 5. What can be reused and what must be new

Reuse unchanged: the chain pipeline and its arms (`A_nopass`, `_audit_length_matched`), D3/D1/D4/D2/D11/D9, `DiskKVAuditPool`
(`--pool_hop2_only`, fingerprint, delete-after-cell), `LengthMatchedSource`, the A1 v2 helpers (`relayed_stream`, `run_text_chain_v2`,
teacher-forced comparisons), `harness/d7_token_check.py` (find the same ids in both inputs), `lakv.stats`, `scripts/compare_runs.py`.

`text_agent` and `text_agent_matched` cannot be the B1 text arm: their relay is the sender's text in a user message with fresh
prompts (D6), no donor passages, and `text_agent_audit_mismatched` draws any held-out text of any length. They stay as a *secondary*
"message-style text relay" family (`--fix_d7`), useful as the realistic baseline the paper already reports.

New:
1. **Text-stream relay**: a pipeline or a mode of the chain pipeline whose receiver input is the re-encoded decoded stream followed by the
   receiver's own prompt, decoded with D1's generated-tokens-only scope (reuse `_generate_primed`). Config names, for example
   `A_nopass_text` and `A_nopass_text_audit_length_matched`.
2. **Pool ids sidecar** and the two-channel eligibility rule, plus a donor record shared by the two channels.
3. **The B1 prompt set** (section 4) and its truth test.
4. **A report**: per question both lengths, the shared donor key, per-turn token difference; a check script like `scripts/check_d7_tokens.py`
   that compares the cache arm's stream ids with the text arm's re-encoded ids for a few real questions.
5. Joint analysis: the four arms paired by question, exact McNemar for the three contrasts that matter (cache real vs wrong, text real vs
   wrong, and their difference: an interaction test, since "specific to the cache" is a claim about the *difference of the two drops*).

## 6. Tests

Tiny random-weight model, CPU, fp32 and bf16, fake Qwen-style and Mistral-style tokenizers:
- token identity: the text arm's re-encoded stream equals the cache arm's stream ids (fake char tokenizer: exact; a deliberately lossy
  fake: the difference is reported, not hidden);
- the donor key is the same in the wrong cache and wrong text arm for every question and hop; a skipped question is skipped in both;
- eligibility needs both lengths within tolerance (hand-made lengths);
- the pool sidecar round-trips, is sliced correctly with `--pool_hop2_only`, and an old pool without ids is refused;
- the text arm's generation uses the generated-tokens-only penalty scope and no BOS in the middle (Mistral style);
- the truth test of the B1 prompts for all four arms;
- byte-identity: with the B1 switch off nothing in existing outputs changes; the golden test passes.

Real tokenizers (Qwen2.5 and Mistral, cached locally, no weights; skipped if absent): decode and re-encode whole streams built from the
tokenizer's chat template, a saved question's passages and 50 saved reasoning texts (from `results/`): count streams whose ids change,
and where. Expected: Qwen none; Mistral: this is what decides whether point 10 matters for B1.
No test loads weights or touches the GPU (CLAUDE.md, rule 11).

## 7. Size, disk and time for Qwen2.5-7B HotpotQA, n=300 (est.)

- **n:** 300 scored questions; paired n for the wrong arms is smaller (about 280, est.). A pilot at n=100 first.
- **Pool:** 100 donors; 20.5 GB without and **10.7 GB with `--pool_hop2_only`** (est.; measured anchor 18.9 GB for the old pool); the ids
  sidecar adds under 1 MB. The text arms store nothing.
- **GPU hours** at the smoke figure of about 11 s per question per arm: 4 arms x 300 x 11 s = 3.7 h, pool pre-pass 100 chains x 11 s = 0.3 h,
  text arms' extra prefill of the 3.6k-token stream (a few tenths of a second per receiver hop, est.): **about 4.0 h** for the four arms,
  plus 0.9 h for a shared `none` reference arm, plus 1.8 h for the two optional text-ids arms: **about 6.7 h with everything**.
  The n=100 pilot of the four arms: 4 x 100 x 11 s + 0.3 h = 1.4 h.
- The real-cache and wrong-cache arms can come from the same run as the new arms only if all of them use the same switches and the same
  penalty; reusing the penalty-1.05 or 1.0 reruns' cache arms is only valid if the text arms run under the identical setting.

## 8. Order of the new arms

1. **real text-stream** (n=100): it must be close to the real cache; if the text channel alone is weaker or stronger, everything after is
   read against that. Also the first check of the token-identity test on real streams.
2. **wrong text-stream** (n=100), with the shared donor record, plus the two-channel eligibility report.
3. If both look sane: n=300 for all four arms (the cache arms rerun in the same run for matched settings).
4. Optional: **text-ids** real and wrong, to separate re-tokenization from channel.
Run the noise baseline (`logs/NOISE_BASELINE.md`) before reading any 4-arm difference: sdpa vs eager already flips about 20% of answers' correctness
in a text relay (measured on n=50, `logs/a1_noise_floor_20261126_111245`).

## 9. Risks

- **Numerics, not channel.** Cache vs recomputation on the same tokens disagreed at 7B bf16 (A1: answer agreement 0.92, `logs/A1_FOLLOWUP.md`)
  and the free-running chain amplifies tiny differences. Real text vs real cache will differ by that noise even with identical content; the
  interaction contrast needs the noise baseline to be read.
- **Re-tokenization** (point 10): may leave a ~1 token per turn difference for Mistral, or more if decode-encode is lossy on passages (rare
  unicode, whitespace). Measured by the check, reported, not hidden.
- **The wrong text is readable.** A readable wrong passage set can be actively obeyed or ignored in a way a cache cannot; that is the effect
  B1 measures, but it means "text wrong harm" is not a pure channel-free baseline. State it as such.
- **Prompt truth** (section 4) and the neutral wording's own effect (compare only within a prompt set).
- **Pool leakage:** the donor chains' own gold answers appear in their reasoning; the receiver can copy a wrong answer. Same in both channels,
  so it cancels in the interaction, but report how often the prediction equals the donor's answer.
- **Cost of two-channel eligibility:** more skipped questions; mitigated by pool 100 (or 150 if the skip rate passes 15%, flagged).
- **Scope:** one model and dataset first (PLAN asks for 3 models, n of 300 or more); Mistral and Qwen3 pools are 26 to 28 GB even with option 1
  (`logs/POOL_DISK_OPTIONS.md`) and need the disk decision first.

## 10. Step 1 as built (switch `--b1`, not in the v2 bundle)

Files: `lakv/b1.py` (new), `lakv/pipeline.py` (`PipelineConfig.b1`, `relay_channel`), `lakv/causal_audit.py` (pool id sidecar, single-entry reads),
`lakv/evaluator.py` (arm names, shared donor record, `b1_donors.json`), `lakv/protocol.py` (`--b1`), `lakv/pool_fingerprint.py`
(`b1_stream_ids`), `harness/b1_stream_check.py` and `scripts/check_b1_streams.py`. Switches off: nothing changes (golden test passes).

- **Arms:** `A_nopass_text` (real text stream) and `A_nopass_text_audit_length_matched` (wrong text stream); the cache arms are the old
  `A_nopass` and `A_nopass_audit_length_matched`. Text arms exist for the uncompressed chain only, and need `--b1 --fix_d3`.
- **Text stream:** receiver input = decode(stream, special tokens kept) -> encode -> the receiver's own prompt (BOS stripped). No cache is passed.
  The receivers use the repetition penalty over their own generated tokens only (as D1 does for the none arm).
- **Donors:** drawn once per question and hop into `b1_donors.json`, from the real CACHE arm's (cache length, re-encoded length); a donor
  must be within 5% in both. The wrong cache arm reads the record through `RecordedDonorSource`; the wrong text arm reads the donor's token ids
  from the pool sidecar. A question with no donor in both channels at some hop is skipped by both wrong arms. The real cache arm must run first
  (`check_b1_order`).
- **Pool:** with `--b1` each entry also stores its stream's token ids (small `.ids.json` next to the cache) and the re-encoded length; the
  fingerprint carries `b1_stream_ids`, so a pool built without ids is refused, not misread. `--pool_hop2_only` keeps working (hop 1 gets its own ids).
- **Token check (CPU, tokenizers only):** `python scripts/check_b1_streams.py`: synthetic Reasoner and Verifier turns (canonical tokenization,
  natural stop and capped), decode then encode: 20 of 20 streams came back identical on Qwen2.5 and Mistral (5 questions, lengths 1254-1969).
  This does NOT show that real generated ids are canonical (a model can emit a split the tokenizer would not produce from the text);
  the pilot's `b1_relay` fields (`cache_len` vs `text_len`) measure that on real streams.
- **Tests:** `tests/test_b1_streams.py`, `test_b1_pipeline.py`, `test_b1_experiment.py` (tiny model, fp32 and bf16), `test_b1_real_tokenizers.py`.
