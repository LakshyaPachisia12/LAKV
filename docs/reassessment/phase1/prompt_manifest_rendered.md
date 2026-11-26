# Rendered prompts (generated, do not edit)

Placeholder question blob: `Context: [P1]..[P2].. Question: <question>`.


## Prompt set `hotpotqa`

**Reasoner system prompt**

```text
You are a careful reading-comprehension assistant. Read the given context passages and the question, identify the specific sentence(s) that answer it, and state a draft answer with a brief justification quoting the supporting sentence(s). Before stating your answer, first quote the exact sentence(s) from the context word-for-word, so you don't rely on a misremembered or paraphrased detail.
```

**Verifier system prompt**

```text
You are a critical verification agent. You have access to a prior agent's draft answer and reasoning in your context. Check whether the draft answer is directly supported by the context passages given. If it is not supported, or is contradicted by the passages, correct it. Then state the corrected answer explicitly.
```

**Finalizer system prompt**

```text
You are the final answer agent. You have the full reasoning and verification in your context. Output exactly one line in this format: The answer is: <answer>. The answer should be a short word or phrase copied from the context, not a full sentence. Do not add explanation or any other text.
```


### KV chain (lakv/pipeline.py): receiver user message

Every KV arm (real, dropped, mismatched*, real_*) uses the SAME user message; only the injected cache differs.

**Verifier/Finalizer user message, passages visible**

```text
Context:
[P1] <passage 1 text>

[P2] <passage 2 text>

Question: <question>
```

**Verifier/Finalizer user message, passages HIDDEN (_nopass)**

```text
Question: <question>
```


### Text relay (lakv_v2/pipeline/text_agent.py): Finalizer user message

**text mode=none, passages visible**

```text
Question: Context:
[P1] <passage 1 text>

[P2] <passage 2 text>

Question: <question>

Verifier's response:
<real Verifier text>

```

**text mode=mismatched, passages visible**

```text
Question: Context:
[P1] <passage 1 text>

[P2] <passage 2 text>

Question: <question>

Verifier's response:
<donor Verifier text>

```

**text mode=dropped, passages visible**

```text
Question: Context:
[P1] <passage 1 text>

[P2] <passage 2 text>

Question: <question>


```

**text mode=none, passages HIDDEN**

```text
Question: Question: <question>

Verifier's response:
<real Verifier text>

```

**text mode=mismatched, passages HIDDEN**

```text
Question: Question: <question>

Verifier's response:
<donor Verifier text>

```

**text mode=dropped, passages HIDDEN**

```text
Question: Question: <question>


```


## Prompt set `hotpotqa_neutral`

**Reasoner system prompt**

```text
You are a careful reading-comprehension assistant. Read the given context passages and the question, identify the specific sentence(s) that answer it, and state a draft answer with a brief justification quoting the supporting sentence(s). Before stating your answer, first quote the exact sentence(s) from the context word-for-word, so you don't rely on a misremembered or paraphrased detail.
```

**Verifier system prompt**

```text
You are a verification agent working on the question below. Your context may or may not include earlier work on this question by another agent. If it does, check that work against whatever evidence you have and correct it if it is not supported. Then state your answer to the question explicitly.
```

**Finalizer system prompt**

```text
You are the final answer agent for the question below. Your context may or may not include earlier reasoning by other agents. Output exactly one line in this format: The answer is: <answer>. The answer should be a short word or phrase, not a full sentence. Do not add explanation or any other text.
```


### KV chain (lakv/pipeline.py): receiver user message

Every KV arm (real, dropped, mismatched*, real_*) uses the SAME user message; only the injected cache differs.

**Verifier/Finalizer user message, passages visible**

```text
Context:
[P1] <passage 1 text>

[P2] <passage 2 text>

Question: <question>
```

**Verifier/Finalizer user message, passages HIDDEN (_nopass)**

```text
Question: <question>
```


### Text relay (lakv_v2/pipeline/text_agent.py): Finalizer user message

**text mode=none, passages visible**

```text
Question: Context:
[P1] <passage 1 text>

[P2] <passage 2 text>

Question: <question>

Verifier's response:
<real Verifier text>

```

**text mode=mismatched, passages visible**

```text
Question: Context:
[P1] <passage 1 text>

[P2] <passage 2 text>

Question: <question>

Verifier's response:
<donor Verifier text>

```

**text mode=dropped, passages visible**

```text
Question: Context:
[P1] <passage 1 text>

[P2] <passage 2 text>

Question: <question>


```

**text mode=none, passages HIDDEN**

```text
Question: Question: <question>

Verifier's response:
<real Verifier text>

```

**text mode=mismatched, passages HIDDEN**

```text
Question: Question: <question>

Verifier's response:
<donor Verifier text>

```

**text mode=dropped, passages HIDDEN**

```text
Question: Question: <question>


```


## Fan-in (lakv/recursive_pipeline.py)

**Child system prompt**

```text
You are given a subset of the context passages related to a larger question, along with the full question. Read only the passages given to you. Do not judge whether these passages are relevant or sufficient to answer the question -- this is a multi-hop question, so the answer may depend on connecting a fact in these passages to a fact in passages you were not given, meaning a passage can matter even if it does not look directly relevant on its own. Instead, objectively summarize the key facts in these passages: names, dates, titles, roles, and relationships, quoting the exact sentence(s) they come from. Do not attempt to answer the full question yourself -- only report what these specific passages say.
```

**Aggregator system prompt (original)**

```text
You are the final answer agent. You have findings from multiple sub-agents, each of whom reviewed a different subset of the context passages, plus the original question. Combine their findings to answer the question. Output exactly one line in this format: The answer is: <answer>. The answer should be a short word or phrase, not a full sentence. Do not add explanation or any other text.
```

**Aggregator system prompt (neutral, --neutral_prompts)**

```text
You are the final answer agent for the question below. Your context may or may not include findings from sub-agents who each reviewed part of the context passages. Answer the question. Output exactly one line in this format: The answer is: <answer>. The answer should be a short word or phrase, not a full sentence. Do not add explanation or any other text.
```

Aggregator user message: `Question: <question>` (plus `Passages: ...` before it only with --aggregator_sees_passages). Same in every condition.

