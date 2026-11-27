"""B1 stream check: is decode-then-encode of a relayed stream the identity? (docs: logs/B1_DESIGN.md, section 3)

The text-stream arm gives the receiver the cache arm's token stream as text, encoded again. If decode then encode returns the
same ids, the two channels carry exactly the same tokens and only the form (cache or text) differs. If not, the text arm sees
slightly different tokens, and the report says where. No model weights are needed: the generated turns are synthetic texts
tokenized with the real tokenizer (a real generation could contain id sequences that are not the tokenizer's canonical split of
their text; that part needs a GPU run and is not checked here). Tested in tests/test_b1_streams.py.
"""

from typing import Dict, List, Sequence

from lakv.b1 import hop_stream_ids, restream_ids
from lakv.protocol import strip_leading_bos


def first_difference(left: Sequence[int], right: Sequence[int]) -> Dict[str, int]:
    """Where two id lists first differ: {"at": position, "matched": count}; at is -1 when they are equal."""
    matched = 0
    for left_id, right_id in zip(left, right):
        if left_id != right_id:
            return {"at": matched, "matched": matched}
        matched += 1
    if len(left) != len(right):
        return {"at": matched, "matched": matched}
    return {"at": -1, "matched": matched}


def check_stream(tokenizer, stream: Sequence[int]) -> Dict[str, object]:
    """Decode the stream to text, encode it again, and compare."""
    again = restream_ids(tokenizer, stream)
    difference = first_difference(stream, again)
    return {"cache_len": len(stream), "text_len": len(again), "length_difference": len(again) - len(stream),
            "identical": difference["at"] == -1, "first_difference": difference, "stream": list(stream), "again": again}


def synthetic_stream(chain_pipe, question: str, turn_texts: Sequence[str], capped: bool) -> List[int]:
    """The stream the LAST hop of the chain would be given, with each earlier hop's turn replaced by a synthetic text.

    A natural turn ends with the stop token (D3); a capped turn is cut at a few tokens and gets the stop token appended."""
    tokenizer = chain_pipe.tokenizer
    stop_id = tokenizer.eos_token_id
    trace = {}
    for hop, text in enumerate(turn_texts):
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        if capped:
            ids = ids[:12]
        else:
            ids = ids + [stop_id]
        prompt = chain_pipe._agent_input_ids(question, hop)[0].tolist()
        if hop > 0:
            prompt = strip_leading_bos(prompt, tokenizer.bos_token_id)   # D3: one BOS, at the start of the stream
        trace[hop] = {"prompt_ids": prompt, "gen_ids": ids}
    return hop_stream_ids(trace, len(turn_texts), chain_pipe._eos_ids, stop_id)
