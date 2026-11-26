# Prompt manifest

Verbatim prompts, rendered from the live code by
`phase1/print_prompt_manifest.py`, are in
[`phase1/prompt_manifest_rendered.md`](phase1/prompt_manifest_rendered.md).
This file records **which prompt claims are true or false under which
condition**, because a false claim is a confound that changes with the
audit condition.

## Claims in the original HotpotQA prompts (`PROMPT_SETS["hotpotqa"]`)

| Agent | Claim | real | dropped | mismatched | zeroed/random | passages hidden (`_nopass`) |
|---|---|---|---|---|---|---|
| Reasoner | "Read the given context passages" | true | true | true | true | true (the Reasoner always sees the passages) |
| Verifier | "You have access to a prior agent's draft answer and reasoning in your context" | true | **false** | true, but it is another question's | **false** (no readable content) | true |
| Verifier | "supported by the context passages given" | true | true | true | true | **false in its own prompt**; the passages exist only inside the relayed cache |
| Finalizer | "You have the full reasoning and verification in your context" | true | **false** | wrong question's | **false** | true |
| Finalizer | "short word or phrase copied from the context" | true | true | true | true | **no context in its own prompt** |
| Fan-in aggregator | "You have findings from multiple sub-agents" | true | **false** | wrong question's | **false** | (the aggregator never sees passages by default) |

The text relay uses the same system prompts, so the same claims apply to
text arms.

## Consequences for existing results

- **Every "dropped" result** (chain, text and fan-in) was measured with a
  prompt asserting content that is absent. The real-vs-dropped and
  dropped-vs-mismatched differences therefore vary the cache **and** the
  truth of the prompt together. The code comments disclose this, but the
  paper does not quantify it.
- **The passage-hidden (sole-route) runs** tell the Verifier and Finalizer
  to check against "the context passages given" and to copy from "the
  context". Neither has passages in its own prompt. They can only find the
  passages through the cache, or through relayed text that quotes them.
  This could favour cache arms over no-relay arms for reasons unrelated to
  cache content.

## Neutral prompt set (added 2026-11-25; an additional condition only)

`PROMPT_SETS["hotpotqa_neutral"]` and
`recursive_pipeline.AGGREGATOR_SYSTEM_PROMPT_NEUTRAL`:

- The Reasoner prompt is unchanged.
- The Verifier and Finalizer prompts say their context "may or may not
  include" earlier work, and make no claim about passages.
- The Finalizer drops "copied from the context".

These are true in every condition. A unit test asserts that none of the
condition-specific phrases above appear in them. Selected per config with
the `_neutral` tag (for example `A_neutral_nopass_audit_dropped`), or with
`--neutral_prompts` for the fan-in.

**Known cost.** The neutral wording is itself a cue: a receiver told its
context "may or may not" contain earlier work could weight a real cache
less. So:

- (a) arms are compared **within** a prompt set, never across;
- (b) neutral and original results are reported side by side;
- (c) if real-vs-dropped shrinks under neutral prompts, that is evidence
  the original prompt contributed. It does **not** show that the neutral
  number is the "true" effect.

The Finalizer format line changed, so exact-match rates under the two
prompt sets are not directly comparable either.

## Receiver user messages: formatting differences between channels

These come from the code, not from design intent. Historical conditions
are unchanged.

| Channel | Condition | Finalizer user message |
|---|---|---|
| KV | any | the question blob (`Context: ... Question: q`), or `Question: q` when passages are hidden |
| text | real / mismatched | `Question: ` + blob + `\n\nVerifier's response:\n<text>\n` |
| text | dropped | `Question: ` + blob + `\n\n` |

- The text relay prefixes `Question: ` to the whole blob. That gives
  `Question: Context: ...` with passages and `Question: Question: q`
  without.
- So **KV dropped and text dropped are not the same prompt**, although both
  mean "no relay". KV-vs-text comparisons are therefore made as a
  difference in differences, with each channel against its own dropped arm
  (contrast C7). Raw KV and text accuracies are not compared directly.
- Fixing the prefix would change every historical text condition, so it is
  left as it is and disclosed.
