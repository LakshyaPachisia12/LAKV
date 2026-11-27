"""D7 token check: does the text relay, under --fix_d7 --fix_d3, put the same tokens after a sender's turn as the kv arms do?

The kv chain relays a cache that stands for [sender prompt][sender turn][stop token] (D3: a capped turn gets its last token fed
and a stop token appended); the receiver's own prompt follows. The text relay writes the sender's decoded text, followed by the
stop token as text, into the receiver's user message. The two receiver inputs differ in structure by design (D6: the text arm is
one fresh chat prompt, the cache arm a continued stream), so the check compares what the decision is about: the sender's turn
and its stop token, as token ids, in the cache arm's stream and inside the text arm's tokenized input.

No model weights are needed: the sender's turn is a synthetic text tokenized with the real tokenizer (a real generation would
produce its own ids; this checks the mechanism, not the model). Tested in tests/test_d7_real_tokenizers.py.
"""

from typing import Dict, List, Sequence

from lakv.protocol import relayed_turn_ids, strip_leading_bos
from lakv_v2.pipeline.text_agent import receiver_user_content


def find_sublist(haystack: Sequence[int], needle: Sequence[int]) -> List[int]:
    """Every start position of `needle` inside `haystack`."""
    n = len(needle)
    if n == 0:
        return []
    return [i for i in range(len(haystack) - n + 1) if list(haystack[i:i + n]) == list(needle)]


def sender_turn_ids(tokenizer, text: str, capped_at: int = 0, stop_id: int = 0) -> List[int]:
    """Generated ids of a synthetic sender turn: the text's tokens plus a stop token (stopped by itself), or the first
    `capped_at` tokens with no stop token (hit the token cap)."""
    ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    if capped_at > 0:
        return ids[:capped_at]
    return ids + [stop_id]


def cache_arm_stream(chain_pipe, question: str, gen_ids: Sequence[int], eos_ids: Sequence[int], stop_id: int) -> Dict[str, object]:
    """What the Verifier's cache plus its own prompt stand for under D3: [Reasoner prompt][turn][stop][Verifier prompt]."""
    prompt0 = chain_pipe._agent_input_ids(question, 0)[0].tolist()
    prompt1 = chain_pipe._agent_input_ids(question, 1)[0].tolist()
    prompt1 = strip_leading_bos(prompt1, chain_pipe.tokenizer.bos_token_id)
    relayed = relayed_turn_ids(prompt0, gen_ids, eos_ids, stop_id)
    return {"stream": relayed + prompt1, "sender_segment": relayed[len(prompt0):], "prompt0_len": len(prompt0),
            "prompt1_len": len(prompt1)}


def text_arm_input(text_pipe, question: str, gen_ids: Sequence[int]) -> Dict[str, object]:
    """The Verifier's whole tokenized prompt in the text relay, built by the pipeline's own functions."""
    tokenizer = text_pipe.tokenizer
    sender_text = tokenizer.decode(list(gen_ids), skip_special_tokens=True)
    user_content = receiver_user_content(question, "Reasoner", text_pipe._relayed(sender_text), "none", None,
                                         text_pipe.config.receiver_sees_passages)
    system_prompt = text_pipe.config.system_prompts[1]
    ids = text_pipe._prompt_input_ids(system_prompt, user_content)[0].tolist()
    return {"ids": ids, "sender_text": sender_text}


def check_turn(chain_pipe, text_pipe, question: str, gen_ids: Sequence[int]) -> Dict[str, object]:
    """Compare the sender's turn (with its stop token) in the cache arm's stream and in the text arm's input."""
    stop_id = chain_pipe.tokenizer.eos_token_id
    eos_ids = chain_pipe._eos_ids
    cache = cache_arm_stream(chain_pipe, question, gen_ids, eos_ids, stop_id)
    text = text_arm_input(text_pipe, question, gen_ids)
    segment = cache["sender_segment"]
    in_text_arm = find_sublist(text["ids"], segment)
    in_cache_arm = find_sublist(cache["stream"], segment)
    # A sentencepiece tokenizer (Mistral) turns the first word of a text standalone into "<space>word" but "word" right after a
    # newline, so the first id of the turn can differ while every other id, the stop token included, is the same.
    in_text_arm_after_first = find_sublist(text["ids"], segment[1:])
    first_difference = None
    if len(in_text_arm) == 0:
        first_difference = first_mismatch(segment, text["ids"])
    return {"cache_segment": list(segment), "cache_stream_len": len(cache["stream"]),
            "text_input_len": len(text["ids"]), "found_in_cache_stream": len(in_cache_arm) == 1,
            "found_in_text_input": len(in_text_arm) == 1, "text_input_positions": in_text_arm,
            "equal": len(in_text_arm) == 1 and len(in_cache_arm) == 1, "first_difference": first_difference,
            "equal_except_first_token": len(in_text_arm) == 0 and len(in_text_arm_after_first) == 1,
            "text_ids": text["ids"], "cache_stream": cache["stream"], "sender_text": text["sender_text"],
            "ends_with_stop": list(segment)[-1] == stop_id}


def first_mismatch(segment: Sequence[int], haystack: Sequence[int]) -> Dict[str, object]:
    """Where the longest matching prefix of `segment` inside `haystack` stops (for a readable failure message)."""
    best = {"matched_tokens": 0, "at": None}
    for start in range(len(haystack)):
        matched = 0
        while matched < len(segment) and start + matched < len(haystack) and haystack[start + matched] == segment[matched]:
            matched += 1
        if matched > best["matched_tokens"]:
            best = {"matched_tokens": matched, "at": start}
    return best
