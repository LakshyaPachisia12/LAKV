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
    # What the relay carries (2026-11-25, reviewer-requested content-matched
    # control). "last" (default, every historical run): only the previous
    # agent's response. "transcript": the whole upstream transcript -- the
    # Reasoner's question blob INCLUDING its passages, plus every earlier
    # agent's response -- i.e. the information a relayed KV cache holds.
    # Under "mismatched" the donor's transcript (donor passages + donor
    # reasoning) replaces it, matching what a mismatched cache carries.
    relay_content: str = "last"

    def __post_init__(self):
        if self.system_prompts is None:
            self.system_prompts = _default_system_prompts(self.dataset)
        if self.text_audit_mode not in ("none", "dropped", "mismatched"):
            raise ValueError(
                f"text_audit_mode must be none/dropped/mismatched, got {self.text_audit_mode!r}"
            )
        if self.relay_content not in ("last", "transcript"):
            raise ValueError(f"relay_content must be last/transcript, got {self.relay_content!r}")


def question_only(question: str) -> str:
    """Strip the "Context:\n<passages>\n\n" block from a HotpotQA /
    2WikiMultihopQA question blob, keeping "Question: <q>". Blobs without the
    marker (e.g. GSM8K) are returned unchanged."""
    marker = "\n\nQuestion: "
    idx = question.rfind(marker)
    if idx == -1:
        return question
    return question[idx + 2:]


ROLE_NAMES = ["Reasoner", "Verifier", "Finalizer"]


def format_transcript(question_blob: str, responses: List[str]) -> str:
    """Upstream transcript for relay_content="transcript": the first agent's
    full input (passages + question), then every earlier agent's response."""
    parts = [f"Input given to the Reasoner:\n{question_blob}"]
    for i, r in enumerate(responses):
        role = ROLE_NAMES[i] if i < len(ROLE_NAMES) else f"Agent {i}"
        parts.append(f"{role}'s response:\n{r}")
    return "\n\n".join(parts)


def receiver_user_content(question: str, prev_role: str, prev_text: Optional[str],
                          audit_mode: str, donor_text: Optional[str],
                          receiver_sees_passages: bool,
                          relay_content: str = "last") -> str:
    """User message for an agent that follows another agent.

    "none": real previous text. "mismatched": donor_text in the same slot.
    "dropped": no previous-agent section at all. The receiver's own copy of
    the question (with or without passages) is identical across modes, so only
    the relayed text varies."""
    q = question if receiver_sees_passages else question_only(question)
    if audit_mode == "dropped":
        return f"Question: {q}\n\n"
    text = donor_text if audit_mode == "mismatched" else prev_text
    if relay_content == "transcript":
        return f"Question: {q}\n\nEarlier agents' transcript:\n{text}\n"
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
                 text_pool: Optional[dict] = None, record_text_pool: Optional[dict] = None,
                 donor_schedule: Optional[dict] = None):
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
        # {scored question key: donor question key}, from
        # lakv.causal_audit.build_donor_schedule -- the SAME schedule the KV
        # conditions use, so text and KV arms get identical donors.
        self.donor_schedule = donor_schedule

    @staticmethod
    def _entry_text(entry, relay_content: str = "last") -> str:
        """Pool entries are dicts {text, question_key, question, held_out_index}
        since 2026-11-25 (plus "transcript" when recorded with
        relay_content="transcript"); plain strings (older pools, tests) still
        work for "last"."""
        if relay_content == "transcript":
            if not isinstance(entry, dict) or "transcript" not in entry:
                raise ValueError("relay_content='transcript' needs a pool recorded with transcripts")
            return entry["transcript"]
        return entry["text"] if isinstance(entry, dict) else entry

    def _pick_donor(self, donors: list, q_key: str):
        """Scheduled donor when a schedule is given, else the legacy rng draw
        (same RNG consumption as before, so historical runs reproduce)."""
        if self.donor_schedule is not None:
            want = self.donor_schedule.get(q_key)
            if want is None:
                raise KeyError("donor_schedule has no entry for this question")
            for e in donors:
                if isinstance(e, dict) and e.get("question_key") == want:
                    return e, "scheduled"
            raise KeyError(f"scheduled donor {want!r} not in text pool")
        return self._audit_rng.choice(donors), "legacy_rng"

    def _generate(self, system_prompt: str, user_content: str, max_new_tokens: int,
                   include_few_shot: bool = False) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        if include_few_shot:
            for exemplar_q, exemplar_a in self.config.few_shot_examples:
                messages.append({"role": "user", "content": exemplar_q})
                messages.append({"role": "assistant", "content": exemplar_a})
        messages.append({"role": "user", "content": user_content})
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        input_ids = self.tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.device)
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

        with torch.no_grad():
            output_ids = self.model.generate(**gen_kwargs)

        new_tokens = output_ids[0, input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def run(self, question: str) -> TextAgentResult:
        prompts = self.config.system_prompts
        n_agents = self.config.n_agents
        hop_texts: List[str] = []
        hop_bytes: List[int] = []
        hop_latencies: List[float] = []
        prev_text = None
        answer = ""
        self.last_run_audit_logs = []
        from lakv.anchor_table import question_key as _make_key
        q_key = _make_key(question)

        role_names = ROLE_NAMES
        relay = self.config.relay_content

        for agent_idx in range(n_agents):
            system_prompt = prompts[agent_idx] if agent_idx < len(prompts) else prompts[-1]
            is_last = (agent_idx == n_agents - 1)

            if prev_text is None:
                user_content = question
            else:
                prev_role = role_names[agent_idx - 1] if agent_idx - 1 < len(role_names) else f"Agent {agent_idx - 1}"
                relayed_real = (format_transcript(question, hop_texts) if relay == "transcript"
                                else prev_text)
                donor_text = None
                audit_log = {"agent_idx": agent_idx, "mode": self.config.text_audit_mode}
                if self.config.text_audit_mode == "mismatched":
                    donors = self.text_pool.get(agent_idx - 1) or []
                    if not donors:
                        raise ValueError(f"text_pool has no donors for hop {agent_idx - 1}")
                    entry, how = self._pick_donor(donors, q_key)
                    donor_text = self._entry_text(entry, relay)
                    audit_log.update({
                        "donor_assignment": how,
                        "donor_key": entry.get("question_key") if isinstance(entry, dict) else None,
                        "donor_held_out_index": entry.get("held_out_index") if isinstance(entry, dict) else None,
                        "donor_text_chars": len(donor_text), "real_text_chars": len(relayed_real),
                        "relay_content": relay,
                    })
                if self.config.text_audit_mode != "none":
                    self.last_run_audit_logs.append(audit_log)
                user_content = receiver_user_content(
                    question, prev_role, relayed_real, self.config.text_audit_mode,
                    donor_text, self.config.receiver_sees_passages, relay)

            max_new = self.config.final_max_new_tokens if is_last else self.config.intermediate_max_new_tokens
            include_few_shot = (agent_idx == 0 and self.config.use_few_shot and self.config.dataset == "gsm8k")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _t0 = time.perf_counter()
            text = self._generate(system_prompt, user_content, max_new, include_few_shot=include_few_shot)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            hop_latencies.append(time.perf_counter() - _t0)

            if is_last:
                answer = text
            else:
                hop_texts.append(text)
                if self.record_text_pool is not None:
                    hop_list = self.record_text_pool.setdefault(agent_idx, [])
                    hop_list.append({"text": text, "question_key": q_key,
                                     "question": question[-300:], "held_out_index": len(hop_list),
                                     # what the NEXT agent would receive under
                                     # relay_content="transcript"
                                     "transcript": format_transcript(question, hop_texts)})
                # Bytes charged to this hop = the handoff payload actually
                # transmitted to the NEXT agent: this agent's own decoded text
                # ("last"), or the whole upstream transcript ("transcript").
                payload = format_transcript(question, hop_texts) if relay == "transcript" else text
                hop_bytes.append(len(payload.encode("utf-8")))
                prev_text = text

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
