"""A donor pool that keeps token ids instead of caches, and rebuilds one donor cache when it is needed.

A stored pool (DiskKVAuditPool) takes 10 to 50 GB. This one takes a few MB: for each donor it saves the forward calls
that built its cache, as token ids. Rebuilding repeats those calls one by one. A single prefill of the same tokens is
faster, but it is not bit-for-bit equal (tests/test_on_demand_pool.py).

Choosing a donor (lengths, order, random draw) is the same code as for the stored pool.

Each entry also keeps a checksum of the original cache (the first layer's keys and the last layer's values). Every
rebuild is compared with it and recorded in `rebuilds`. A mismatch prints a warning; it does not stop the run.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from lakv.cache_corruption import cache_checksum
from lakv.causal_audit import DiskKVAuditPool
from lakv.donor_traces import rebuild_cache
from lakv.protocol import relay_tail


def forward_calls(trace: Dict[int, dict], upto_hop: int, eos_ids: Sequence[int], stop_id: int) -> List[List[int]]:
    """The token ids of every forward call that built the cache handed to hop `upto_hop`, in order (D3 relay).

    Each earlier hop made one call for its prompt, one call per generated token except the last, and one call for the
    tail that D3 adds. `trace` is the pipeline's _run_trace."""
    calls: List[List[int]] = []
    for hop in range(upto_hop):
        prompt_ids = trace[hop]["prompt_ids"]
        gen_ids = trace[hop]["gen_ids"]
        tail, _capped = relay_tail(gen_ids, eos_ids, stop_id)
        calls.append(list(prompt_ids))
        for token in gen_ids[:-1]:
            calls.append([token])
        calls.append(tail)
    return calls


class OnDemandDonorPool(DiskKVAuditPool):
    """The same interface as DiskKVAuditPool, but the caches are rebuilt by `model` instead of read from disk."""

    records_forward_calls = True   # the pipeline passes forward_calls to add()

    def __init__(self, directory, hop2_only: bool = False, model=None):
        # hop2_only only shrinks stored caches. There are none here, so it is ignored.
        super().__init__(directory, hop2_only=False)
        self.model = model
        self.rebuilds: List[dict] = []
        self._calls_to_write: Optional[List[List[int]]] = None

    def add(self, agent_idx, question_key, kv, question_text="", stream_ids=None, text_len=None, forward_calls=None):
        if forward_calls is None:
            raise ValueError("an on-demand pool needs the forward calls of each donor, which need fix_d3 and fix_d1_hop0")
        n_tokens = sum(len(call) for call in forward_calls)
        cache_len = int(kv[0][0].shape[2])
        if n_tokens != cache_len:
            raise ValueError(f"the forward calls hold {n_tokens} tokens, but the cache has {cache_len} positions")
        self._calls_to_write = forward_calls
        super().add(agent_idx, question_key, kv, question_text, stream_ids=stream_ids, text_len=text_len)

    def _write_entry(self, agent_idx, question_key, cpu_kv, question_text, ids_info=None) -> str:
        order = self._next_entry_order(agent_idx)
        rel = f"hop{agent_idx}/{order:04d}_{question_key}.calls.json"
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._calls_to_write), encoding="utf-8")
        self._index.setdefault(agent_idx, []).append(
            {"key": question_key, "text": question_text, "len": int(cpu_kv[0][0].shape[2]), "order": order,
             "path": rel, "checksum": cache_checksum(cpu_kv),
             **self._ids_fields(agent_idx, order, question_key, ids_info)})
        return rel

    def _load_entry_kv(self, entry, device):
        calls = json.loads((Path(self.dir) / entry["path"]).read_text(encoding="utf-8"))
        kv = rebuild_cache(self.model, calls, device)
        matches = cache_checksum(kv) == entry["checksum"]
        self.rebuilds.append({"key": entry["key"], "order": entry["order"], "len": entry["len"],
                              "checksum_matches": matches})
        if not matches:
            print(f"[OnDemandDonorPool] WARNING: donor {entry['key']} was rebuilt with a different checksum")
        return kv
