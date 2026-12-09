"""scripts/profile_slow_hop.py: the forward-call counter (CPU only)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import profile_slow_hop as ps  # noqa: E402


class Tiny(torch.nn.Module):
    def forward(self, input_ids=None, **kwargs):
        return input_ids.sum()


def test_counter_counts_calls_and_tokens_and_undoes():
    model = Tiny()
    counter, undo = ps.count_forward_calls(model)
    model.forward(input_ids=torch.ones(1, 7, dtype=torch.long))
    model.forward(torch.ones(1, 1, dtype=torch.long))
    model.forward(input_ids=torch.ones(1, 1, dtype=torch.long))
    undo()
    model.forward(input_ids=torch.ones(1, 5, dtype=torch.long))   # not counted after undo
    s = ps.summarize_forward_calls(counter)
    assert s == {"forward_calls": 3, "multi_token_calls": 1, "tokens_fed_total": 9, "largest_call": 7}
