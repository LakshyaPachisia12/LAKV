"""
LAKV-v2: Text-Relay Baseline

Same 3-agent role structure as Config A (Reasoner -> Verifier -> Finalizer,
reusing PipelineConfig.system_prompts so the roles are byte-for-byte
identical to A), but agents communicate by literally embedding the previous
agent's decoded text into the next agent's user message instead of injecting
KV cache. No manual decode loop, no AnchorTable - every agent calls
model.generate() on its own fresh, complete prompt, same as SingleAgentPipeline.

This exists to answer the question every KV-relay accuracy number this
project has produced so far could not answer: does relaying KV actually beat
the much simpler, much cheaper (in bytes) alternative of just relaying text?
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch

from lakv.pipeline import PipelineConfig, _REASONER_FEWSHOT_EXAMPLES


def _default_system_prompts(dataset: str = "gsm8k") -> List[str]:
    # Matches Config A's PipelineConfig exactly (see evaluator.py PRESETS["A"])
    # so the only variable between text_agent and A is the comms channel.
    return PipelineConfig(
        use_layer_selection=False, compression_mode="none",
        use_offset_correction=False, reconstruction_strategy="zeros",
        dataset=dataset,
    ).system_prompts


@dataclass
class TextAgentPipelineConfig:
    dataset: str = "gsm8k"
    system_prompts: Optional[List[str]] = None
    n_agents: int = 3
    # See PipelineConfig.intermediate_max_new_tokens (lakv/pipeline.py) — same
    # fix, same reasoning: 200 was truncating Reasoner/Verifier hops mid-
    # derivation on ~85-90% of questions, measured this session.
    intermediate_max_new_tokens: int = 512
    final_max_new_tokens: int = 1536
    # Greedy by default — see SingleAgentPipelineConfig / PipelineConfig for
    # rationale. temperature/top_p kept at Qwen's recommended values for when
    # sampling is turned back on (e.g. self-consistency).
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.8
    print_raw_outputs: bool = False
    # Off by default — same rationale as SingleAgentPipelineConfig.use_few_shot
    # and PipelineConfig.use_reasoner_few_shot. Applied only to the first
    # (Reasoner) hop, GSM8K only, when explicitly turned on.
    use_few_shot: bool = False
    few_shot_examples: List[Tuple[str, str]] = field(
        default_factory=lambda: list(_REASONER_FEWSHOT_EXAMPLES)
    )

    # Wrong-text control (paper: is the harm of a wrong relayed cache specific
    # to KV, or is it ordinary distractor harm?). Mirrors the KV pipeline's
    # causal-audit modes in the TEXT channel:
    #   "none"       -- relay the previous agent's real decoded text (default)
    #   "dropped"    -- the receiver gets no previous-agent text at all
    #   "mismatched" -- the previous agent's text is replaced by a different,
    #                   held-out question's text for the same hop (needs a
    #                   text_pool, see TextAgentPipeline)
    text_audit_mode: str = "none"
    # Passage-access ablation, same meaning as PipelineConfig.
    # receiver_sees_passages: when False, agents after the first see only the
    # bare question (no "Context:" passages), so relayed text is their only
    # route to the evidence.
    receiver_sees_passages: bool = True
    # Seed for the mismatched donor draw (0 = deterministic default).
    audit_donor_seed: int = 0
    # Protocol v2 (docs/PROTOCOL_V2.md). All off = exactly the old behaviour.
    # repetition_penalty: None = not passed to generate() (the model's own default); a number = passed.
    # fix_d7 (set with the penalty and budget by the evaluator): the penalty covers the generated tokens of the current
    #   turn only at every receiver, and at hop 0 when fix_d1_hop0 is on (D1's scope), instead of the whole prompt.
    # fix_d3 + fix_d7: every relayed turn is followed by the tokenizer's stop token (also a capped turn, D3's rule).
    repetition_penalty: Optional[float] = None
    fix_d7: bool = False
    fix_d3: bool = False
    fix_d1_hop0: bool = False
    # Qwen3 thinking mode (docs/PROTOCOL_V2.md, section 7). Off = the template closes the <think> block empty.
    enable_thinking: bool = False
    # Novelty wave (lakv/novelty_arms.py; same meaning as the PipelineConfig fields of the same names). None / empty =
    # the old behaviour. The sender is agent 0.
    agent0_max_new_tokens: Optional[int] = None
    agent0_task: Optional[str] = None
    agent0_system_suffix: str = ""

    def __post_init__(self):
        if self.system_prompts is None:
            self.system_prompts = _default_system_prompts(self.dataset)
        if self.text_audit_mode not in ("none", "dropped", "mismatched"):
            raise ValueError(
                f"text_audit_mode must be none/dropped/mismatched, got {self.text_audit_mode!r}"
            )


def question_only(question: str) -> str:
    """Strip the "Context:\n<passages>\n\n" block from a HotpotQA /
    2WikiMultihopQA question blob, keeping "Question: <q>". Blobs without the
    marker (e.g. GSM8K) are returned unchanged."""
    marker = "\n\nQuestion: "
    idx = question.rfind(marker)
    if idx == -1:
        return question
    return question[idx + 2:]


def receiver_user_content(question: str, prev_role: str, prev_text: Optional[str],
                          audit_mode: str, donor_text: Optional[str],
                          receiver_sees_passages: bool) -> str:
    """User message for an agent that follows another agent.

    "none": real previous text. "mismatched": donor_text in the same slot.
    "dropped": no previous-agent section at all. The receiver's own copy of
    the question (with or without passages) is identical across modes, so only
    the relayed text varies."""
    q = question if receiver_sees_passages else question_only(question)
    if audit_mode == "dropped":
        return f"Question: {q}\n\n"
    text = donor_text if audit_mode == "mismatched" else prev_text
    return f"Question: {q}\n\n{prev_role}'s response:\n{text}\n"


@dataclass
class TextAgentResult:
    answer: str
    hop_texts: List[str]          # decoded text per non-final agent (Reasoner, Verifier)
    hop_bytes: List[int]          # UTF-8 byte length of each inter-agent handoff
    total_bytes: int
    hop_latencies: List[float] = field(default_factory=list)  # wall-clock seconds per agent, index 0..n_agents-1 (Reasoner, Verifier, Finalizer)


class TextAgentPipeline:
    def __init__(self, model, tokenizer, config: TextAgentPipelineConfig = None, device: str = "cuda",
                 text_pool: Optional[dict] = None, record_text_pool: Optional[dict] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or TextAgentPipelineConfig()
        self.device = device
        # text_pool: {hop_idx: [donor texts]} built by a held-out pre-pass;
        # required when config.text_audit_mode == "mismatched".
        # record_text_pool: when given, this (plain) pipeline records every
        # hop's real decoded text into it instead of being scored.
        self.text_pool = text_pool
        self.record_text_pool = record_text_pool
        if self.config.text_audit_mode == "mismatched" and not text_pool:
            raise ValueError("text_audit_mode='mismatched' requires a non-empty text_pool")
        if record_text_pool is not None and self.config.text_audit_mode != "none":
            raise ValueError("record_text_pool is for the held-out pre-pass; text_audit_mode must be 'none'")
        import random as _random
        self._audit_rng = _random.Random(self.config.audit_donor_seed)
        self.last_run_audit_logs: List[dict] = []
        self.last_run_d3_log: List[dict] = []        # fix_d7 + fix_d3: one entry per relayed turn
        self.last_run_hop_records: List[dict] = []   # prompt ids, generated ids and capped flag of every hop
        self.last_run_hop_texts: List[str] = []      # decoded text of every non-final hop (what is relayed, before the stop)
        self._current_agent_idx = 0
        self._last_generation = {"prompt_ids": [], "gen_ids": [], "capped": False}

    def _stop_ids(self) -> set:
        """Every token id that ends a turn for this model (its generation config's and the tokenizer's)."""
        ids = set()
        configured = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if configured is not None:
            ids.update(configured if isinstance(configured, (list, tuple, set)) else [configured])
        if self.tokenizer.eos_token_id is not None:
            ids.add(self.tokenizer.eos_token_id)
        return ids

    def _stop_text(self) -> str:
        """The stop token as text, so it can be written into the next agent's user message (it tokenizes back to the id)."""
        return self.tokenizer.decode([self.tokenizer.eos_token_id])

    def _relays_stop_token(self) -> bool:
        """D7 with D3: relayed turns carry their stop token, as the kv arms' relayed caches do."""
        return self.config.fix_d7 and self.config.fix_d3

    def _relayed(self, text: str) -> str:
        """The text as it is put into the next agent's message."""
        if self._relays_stop_token():
            return text + self._stop_text()
        return text

    def _primed_scope(self) -> bool:
        """D7/D1: prime on the prompt, then decode with the penalty over generated tokens only."""
        if not self.config.fix_d7:
            return False
        return self._current_agent_idx > 0 or self.config.fix_d1_hop0

    def _generate_primed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, max_new_tokens: int) -> List[int]:
        """One forward pass over the prompt, the first token picked with nothing to penalise, then generate() on the
        generated tokens alone: the same decoding as a kv-arm hop that has a cache. Greedy only."""
        if self.config.do_sample:
            raise ValueError("fix_d7: the generated-tokens-only penalty scope is implemented for greedy decoding "
                             "(do_sample False) only")
        stop_ids = self._stop_ids()
        with torch.no_grad():
            primed = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        first_token = primed.logits[:, -1, :].argmax(-1, keepdim=True)
        first_id = int(first_token.item())
        if first_id in stop_ids:
            return []
        if max_new_tokens <= 1:
            return [first_id]
        handoff_mask = torch.ones((1, input_ids.shape[1] + 1), dtype=torch.long, device=self.device)
        generate_kwargs = dict(input_ids=first_token, past_key_values=primed.past_key_values,
                               attention_mask=handoff_mask, max_new_tokens=max_new_tokens - 1, do_sample=False,
                               num_beams=1, pad_token_id=self.tokenizer.eos_token_id, use_cache=True)
        if self.config.repetition_penalty is not None:
            generate_kwargs["repetition_penalty"] = self.config.repetition_penalty
        with torch.no_grad():
            output = self.model.generate(**generate_kwargs)
        return output[0].tolist()

    def _prompt_input_ids(self, system_prompt: str, user_content: str, include_few_shot: bool = False) -> torch.Tensor:
        """The token ids of one agent's whole prompt (chat template applied), exactly what _generate hands the model."""
        messages = [{"role": "system", "content": system_prompt}]
        if include_few_shot:
            for exemplar_q, exemplar_a in self.config.few_shot_examples:
                messages.append({"role": "user", "content": exemplar_q})
                messages.append({"role": "assistant", "content": exemplar_a})
        messages.append({"role": "user", "content": user_content})
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.config.enable_thinking
        )
        return self.tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)

    def _generate(self, system_prompt: str, user_content: str, max_new_tokens: int,
                   include_few_shot: bool = False) -> str:
        input_ids = self._prompt_input_ids(system_prompt, user_content, include_few_shot)
        if max_new_tokens == 0:   # Exp 3: the sender says nothing, so the text relay carries an empty message
            self._last_generation = {"prompt_ids": input_ids[0].tolist(), "gen_ids": [], "capped": False}
            return ""
        attention_mask = torch.ones_like(input_ids)

        gen_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=self.config.do_sample,
            num_beams=1,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if self.config.do_sample:
            gen_kwargs["temperature"] = self.config.temperature
            gen_kwargs["top_p"] = self.config.top_p
        if self.config.repetition_penalty is not None:
            gen_kwargs["repetition_penalty"] = self.config.repetition_penalty

        if self._primed_scope():
            new_ids = self._generate_primed(input_ids, attention_mask, max_new_tokens)
        else:
            with torch.no_grad():
                output_ids = self.model.generate(**gen_kwargs)
            new_ids = output_ids[0, input_ids.shape[1]:].tolist()

        stop_ids = self._stop_ids()
        capped = len(new_ids) >= max_new_tokens and (len(new_ids) == 0 or new_ids[-1] not in stop_ids)
        self._last_generation = {"prompt_ids": input_ids[0].tolist(), "gen_ids": list(new_ids), "capped": capped}
        return self.tokenizer.decode(new_ids, skip_special_tokens=True)

    def run(self, question: str) -> TextAgentResult:
        prompts = self.config.system_prompts
        n_agents = self.config.n_agents
        hop_texts: List[str] = []
        hop_bytes: List[int] = []
        hop_latencies: List[float] = []
        prev_text = None
        answer = ""
        self.last_run_audit_logs = []
        self.last_run_d3_log = []
        self.last_run_hop_records = []
        self.last_run_hop_texts = []

        role_names = ["Reasoner", "Verifier", "Finalizer"]

        for agent_idx in range(n_agents):
            self._current_agent_idx = agent_idx
            system_prompt = prompts[agent_idx] if agent_idx < len(prompts) else prompts[-1]
            is_last = (agent_idx == n_agents - 1)

            if prev_text is None:
                user_content = question
                if agent_idx == 0 and self.config.agent0_task is not None:
                    from lakv.novelty_arms import swap_question
                    user_content = swap_question(question, self.config.agent0_task)
            else:
                from lakv.novelty_arms import role_name
                prev_role = role_name(agent_idx - 1, n_agents)
                donor_text = None
                if self.config.text_audit_mode == "mismatched":
                    donors = self.text_pool.get(agent_idx - 1) or []
                    if not donors:
                        raise ValueError(f"text_pool has no donors for hop {agent_idx - 1}")
                    donor_text = self._relayed(self._audit_rng.choice(donors))
                if self.config.text_audit_mode != "none":
                    self.last_run_audit_logs.append(
                        {"agent_idx": agent_idx, "mode": self.config.text_audit_mode})
                user_content = receiver_user_content(
                    question, prev_role, prev_text, self.config.text_audit_mode,
                    donor_text, self.config.receiver_sees_passages)

            max_new = self.config.final_max_new_tokens if is_last else self.config.intermediate_max_new_tokens
            if agent_idx == 0 and self.config.agent0_max_new_tokens is not None:
                max_new = self.config.agent0_max_new_tokens
            if agent_idx == 0 and self.config.agent0_system_suffix:
                system_prompt = system_prompt + self.config.agent0_system_suffix
            include_few_shot = (agent_idx == 0 and self.config.use_few_shot and self.config.dataset == "gsm8k")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _t0 = time.perf_counter()
            text = self._generate(system_prompt, user_content, max_new, include_few_shot=include_few_shot)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            hop_latencies.append(time.perf_counter() - _t0)
            self.last_run_hop_records.append(dict(self._last_generation))

            if is_last:
                answer = text
            else:
                hop_texts.append(text)
                self.last_run_hop_texts.append(text)
                if self._relays_stop_token():
                    self.last_run_d3_log.append({"agent_idx": agent_idx, "capped": self._last_generation["capped"],
                                                 "appended_token_ids": [self.tokenizer.eos_token_id]})
                if self.record_text_pool is not None:
                    self.record_text_pool.setdefault(agent_idx, []).append(text)
                # Bytes charged to this hop = the handoff payload actually
                # transmitted to the NEXT agent, i.e. this agent's own
                # decoded text (what gets embedded in the next prompt).
                hop_bytes.append(len(text.encode("utf-8")))
                prev_text = self._relayed(text)

            if getattr(self.config, "print_raw_outputs", False):
                print(f"\n[RAW OUTPUT Text Agent {agent_idx}] {text}\n")

        total_bytes = sum(hop_bytes)
        return TextAgentResult(
            answer=answer,
            hop_texts=hop_texts,
            hop_bytes=hop_bytes,
            total_bytes=total_bytes,
            hop_latencies=hop_latencies,
        )
