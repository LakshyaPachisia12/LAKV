"""_maskzero with D3 on: masking zeroed slots gives the same result as removing them. Tiny random model, fp32, CPU.

"Removed" keeps every other slot and every new token at its original position id. Closing the gap would also change
the positions, which is a different experiment.

The reference is computed outside the pipeline's decoding code: one plain forward pass over the hop's own tokens, on a
cache without the hidden slots."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from arm_parity_fakes import STOP_IDS, VOCAB, RoundTripTokenizer, fake_question  # noqa: E402
from harness.arm_parity import HopCaches, cache_difference, force_stop_at_step, make_tiny_model  # noqa: E402
from lakv.cache_corruption import hidden_mask_from_log  # noqa: E402
from lakv.evaluator import Evaluator  # noqa: E402
from lakv.protocol import relay_tail, resolve_switches  # noqa: E402

TOLERANCE = 1e-5
CLEARLY_DIFFERENT = 1e-3
CONFIG = "A_nopass_audit_real_fill20"
NATURAL_STOP_BUDGET = 12   # the model stops by itself at step 6
CAPPED_BUDGET = 5          # every sender hits its limit


class RelayRecorder(HopCaches):
    """HopCaches that also keeps each sender's cache after the D3 stop-token pass (`relayed`, by hop)."""

    def install(self):
        super().install()
        self.relayed = []
        original = self.pipe._relay_stop_token

        def record(kv_tuple, **kwargs):
            kv, entry = original(kv_tuple, **kwargs)
            self.relayed.append(kv)
            return kv, entry

        self.pipe._relay_stop_token = record


def run_chain(config_name, budget, style="qwen"):
    """Run one question and return the pipeline and its recorder."""
    model = make_tiny_model(VOCAB, STOP_IDS[style])
    force_stop_at_step(model, STOP_IDS[style][0], 6)
    evaluator = Evaluator(model, RoundTripTokenizer(style), device="cpu", switches=resolve_switches("v2", {}))
    pipe, _ = evaluator._build_pipeline(config_name, None, dataset="hotpotqa", greedy=True)
    pipe.config.intermediate_max_new_tokens = pipe.config.final_max_new_tokens = budget
    recorder = RelayRecorder(pipe)
    recorder.install()
    pipe.run(fake_question(3))
    return pipe, recorder


def hidden_masks(pipe, recorder):
    """The hidden cache positions of hops 1 and 2, rebuilt from the audit logs. Hop 1's stay hidden at hop 2."""
    logs = {log["agent_idx"]: log for log in pipe.last_run_audit_logs}
    first = hidden_mask_from_log(logs[1])
    carried = torch.zeros(recorder.relayed[1][0][0].shape[2], dtype=torch.bool)
    carried[:first.shape[0]] = first
    return {1: first, 2: hidden_mask_from_log(logs[2], carried=carried)}


def keep_positions(kv, keep):
    return tuple((k[:, :, keep, :], v[:, :, keep, :]) for k, v in kv)


def forward_without_slots(pipe, kv, hidden, ids):
    """One plain forward pass over `ids` on a cache without its hidden slots, at the original position ids."""
    start = int(hidden.shape[0])
    with torch.no_grad():
        return pipe.model(input_ids=torch.tensor([ids]),
                          past_key_values=pipe._to_dynamic_cache(keep_positions(kv, ~hidden)),
                          position_ids=torch.arange(start, start + len(ids)).unsqueeze(0), use_cache=True)


@pytest.mark.parametrize("budget", [NATURAL_STOP_BUDGET, CAPPED_BUDGET], ids=["natural_stop", "capped"])
@pytest.mark.parametrize("style", ["qwen", "mistral"])
def test_masked_verifier_turn_equals_removing_the_slots(style, budget):
    """Every key and value the Verifier relays, the D3 stop-token pass included."""
    pipe, recorder = run_chain(CONFIG + "_maskzero", budget, style)
    hidden = hidden_masks(pipe, recorder)[1]
    assert 0 < int(hidden.sum()) < len(hidden)

    hop = recorder.hops[1]
    tail, capped = relay_tail(hop["gen_ids"], pipe._eos_ids, pipe.tokenizer.eos_token_id)
    assert capped is (budget == CAPPED_BUDGET)
    turn = hop["prompt_ids"] + hop["gen_ids"][:-1] + tail
    out = forward_without_slots(pipe, recorder.injected[1], hidden, turn)

    n_kept = int((~hidden).sum())
    reference = tuple((k[:, :, n_kept:], v[:, :, n_kept:]) for k, v in pipe._to_tuple(out.past_key_values))
    relayed = tuple((k[:, :, len(hidden):], v[:, :, len(hidden):]) for k, v in recorder.relayed[1])
    assert relayed[0][0].shape == reference[0][0].shape
    assert cache_difference(relayed, reference) < TOLERANCE


@pytest.mark.parametrize("hop", [1, 2])
def test_masked_logits_equal_the_logits_without_the_slots_at_both_receivers(hop):
    pipe, recorder = run_chain(CONFIG + "_maskzero", NATURAL_STOP_BUDGET)
    hidden, kv = hidden_masks(pipe, recorder)[hop], recorder.injected[hop]
    prompt = recorder.hops[hop]["prompt_ids"]
    start = len(hidden)
    mask, _ = pipe._apply_hidden_mask(torch.ones((1, start + len(prompt)), dtype=torch.long), hidden, start, 0)
    with torch.no_grad():
        masked = pipe.model(input_ids=torch.tensor([prompt]), past_key_values=pipe._to_dynamic_cache(kv),
                            position_ids=torch.arange(start, start + len(prompt)).unsqueeze(0), attention_mask=mask)
    removed = forward_without_slots(pipe, kv, hidden, prompt)
    assert float((masked.logits - removed.logits).abs().max()) < TOLERANCE


def test_the_slots_masked_at_hop_1_stay_masked_at_hop_2():
    pipe, recorder = run_chain(CONFIG + "_maskzero", NATURAL_STOP_BUDGET)
    masks = hidden_masks(pipe, recorder)
    assert bool(masks[2][:len(masks[1])][masks[1]].all())
    logs = {log["agent_idx"]: log for log in pipe.last_run_audit_logs}
    for hop in (1, 2):
        assert logs[hop]["mask_n_hidden"] == int(masks[hop].sum())
        zeroed = recorder.injected[hop][0][0][:, :, masks[hop], :]
        assert float(zeroed.abs().max()) == 0.0


def test_without_the_mask_the_result_is_different():
    """The check above can fail: the same zeroed slots without a mask do change the turn."""
    pipe, recorder = run_chain(CONFIG, NATURAL_STOP_BUDGET)
    hidden = hidden_masks(pipe, recorder)[1]
    prompt = recorder.hops[1]["prompt_ids"]
    out = forward_without_slots(pipe, recorder.injected[1], hidden, prompt)
    n_kept, n_prompt = int((~hidden).sum()), len(prompt)
    reference = tuple((k[:, :, n_kept:], v[:, :, n_kept:]) for k, v in pipe._to_tuple(out.past_key_values))
    relayed = tuple((k[:, :, len(hidden):len(hidden) + n_prompt], v[:, :, len(hidden):len(hidden) + n_prompt])
                    for k, v in recorder.relayed[1])
    assert cache_difference(relayed, reference) > CLEARLY_DIFFERENT


def test_the_stop_token_pass_needs_the_mask():
    """Without the mask, only the stop-token positions would be wrong, so this checks that pass alone."""
    pipe, recorder = run_chain(CONFIG + "_maskzero", NATURAL_STOP_BUDGET)
    hidden = hidden_masks(pipe, recorder)[1]
    before = recorder.returned[1]
    pipe._last_generated_ids = list(recorder.hops[1]["gen_ids"])
    with_mask, entry = type(pipe)._relay_stop_token(pipe, before, hidden_positions=hidden)
    without_mask, _ = type(pipe)._relay_stop_token(pipe, before)
    n_tail = len(entry["appended_token_ids"])

    def tail_of(kv):
        return tuple((k[:, :, -n_tail:], v[:, :, -n_tail:]) for k, v in kv)

    assert cache_difference(tail_of(with_mask), tail_of(recorder.relayed[1])) == 0.0
    assert cache_difference(tail_of(with_mask), tail_of(without_mask)) > CLEARLY_DIFFERENT
