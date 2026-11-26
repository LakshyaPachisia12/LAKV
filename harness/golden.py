"""Deterministic snapshots of the chain pipeline, for the golden-file test (tests/test_golden_pipeline_v1.py).

The golden file tests/golden/pipeline_v1.json was captured from the pipeline BEFORE any protocol switch existed. With
every switch off the pipeline must reproduce it exactly: token ids, cache lengths, texts, rounded cache checksums and
the evaluator's saved per-sample records (timings removed).

Everything runs on the tiny random-weight model of harness/arm_parity.py in fp32 on the CPU, with the fake template
tokenizers of tests/arm_parity_fakes.py supplied by the caller.
"""

import json
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from harness.arm_parity import ARM_CONFIGS, build_probe_pipeline

SIGNIFICANT_DIGITS = 4
TIME_KEYS = {"latency_s", "finalizer_latency_s", "latency_seconds"}


def rounded_checksum(kv_tuple) -> float:
    """Sum of absolute values of every K and V, rounded to a few significant digits (robust to 1e-6 noise)."""
    total = 0.0
    for key, value in kv_tuple:
        total += float(key.float().abs().sum()) + float(value.float().abs().sum())
    return float(f"{total:.{SIGNIFICANT_DIGITS}g}")


def cache_length(kv_tuple) -> int:
    return 0 if kv_tuple is None else int(kv_tuple[0][0].shape[2])


class SnapshotRecorder:
    """Wraps the pipeline's two generation methods and records each hop's inputs and outputs."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.original_intermediate = pipe._generate_intermediate_with_hidden
        self.original_final = pipe._generate
        self.hops: List[dict] = []

    def install(self):
        self.pipe._generate_intermediate_with_hidden = self._intermediate
        self.pipe._generate = self._final

    def uninstall(self):
        self.pipe._generate_intermediate_with_hidden = self.original_intermediate
        self.pipe._generate = self.original_final

    def _intermediate(self, input_ids, injected_kv_tuple=None, max_new=None, position_offset=0,
                      receiver_prompt_len=None, hidden_positions=None):
        out_kv, last_hidden, text = self.original_intermediate(
            input_ids, injected_kv_tuple, max_new=max_new, position_offset=position_offset,
            receiver_prompt_len=receiver_prompt_len, hidden_positions=hidden_positions)
        self.hops.append({
            "kind": "intermediate", "prompt_ids": input_ids[0].tolist(),
            "gen_ids": list(self.pipe._last_generated_ids), "text": text,
            "injected_len": cache_length(injected_kv_tuple),
            "injected_checksum": rounded_checksum(injected_kv_tuple) if injected_kv_tuple is not None else None,
            "out_len": cache_length(out_kv), "out_checksum": rounded_checksum(out_kv)})
        return out_kv, last_hidden, text

    def _final(self, input_ids, injected_kv_tuple=None, max_new_tokens=None, position_offset=0,
               receiver_prompt_len=None, capture_confidence=False, hidden_positions=None):
        out = self.original_final(input_ids, injected_kv_tuple, max_new_tokens=max_new_tokens,
                                  position_offset=position_offset, receiver_prompt_len=receiver_prompt_len,
                                  capture_confidence=capture_confidence, hidden_positions=hidden_positions)
        self.hops.append({
            "kind": "final", "prompt_ids": input_ids[0].tolist(), "text": out[0],
            "injected_len": cache_length(injected_kv_tuple),
            "injected_checksum": rounded_checksum(injected_kv_tuple) if injected_kv_tuple is not None else None})
        return out


def snapshot_arm(model, tokenizer, config_name: str, questions: Sequence[str], audit_pool=None) -> List[dict]:
    """Run each question through one arm's pipeline; return one record per question."""
    records = []
    for question in questions:
        torch.manual_seed(0)
        pipe = build_probe_pipeline(model, tokenizer, config_name, audit_pool=audit_pool)
        recorder = SnapshotRecorder(pipe)
        recorder.install()
        try:
            result = pipe.run(question)
        finally:
            recorder.uninstall()
        records.append({"answer": result.answer, "hop_texts": list(result.hop_texts), "hops": recorder.hops,
                        "hop_stats": [{"agent_idx": h.agent_idx, "original_mb": round(h.original_mb, 6),
                                       "n_layers_transmitted": h.n_layers_transmitted} for h in result.hop_stats],
                        "audit_logs": [{k: v for k, v in log.items() if k != "donor_question"}
                                       for log in getattr(pipe, "last_run_audit_logs", [])]})
    return records


def build_padded_pool(model, tokenizer, donors: Sequence[str]):
    """A mismatched-arm donor pool recorded from real-arm runs of the donor questions."""
    from lakv.causal_audit import KVAuditPool

    pool = KVAuditPool(max_size_per_agent=max(20, len(donors) + 1))
    for donor in donors:
        pipe = build_probe_pipeline(model, tokenizer, ARM_CONFIGS["real"], record_pool=pool)
        pipe.run(donor)
    return pool


def strip_times(value):
    """Remove wall-clock fields so records can be compared exactly."""
    if isinstance(value, dict):
        return {k: strip_times(v) for k, v in value.items() if k not in TIME_KEYS}
    if isinstance(value, list):
        return [strip_times(v) for v in value]
    return value


def snapshot_evaluator_records(model, tokenizer, questions: Sequence[str]) -> Dict[str, List[dict]]:
    """The per-sample records Evaluator.run_experiment saves for the real and none arms (timings removed)."""
    from lakv.evaluator import Evaluator

    dataset = [{"question": q, "answer": "Paris"} for q in questions]
    configs = [ARM_CONFIGS["real"], ARM_CONFIGS["none"]]
    with tempfile.TemporaryDirectory() as out_dir:
        torch.manual_seed(0)
        Evaluator(model, tokenizer, device="cpu").run_experiment(
            dataset=dataset, profile_path="profiles/qwen_gsm8k.json", configs_to_run=configs,
            n_samples=len(dataset), output_dir=out_dir, dataset_name="hotpotqa", greedy=True)
        saved = json.loads((Path(out_dir) / "experiment_results.json").read_text(encoding="utf-8"))
    return {config: strip_times(saved[config]["per_sample"]) for config in configs}


def full_snapshot(model_factory, tokenizer, questions: Sequence[str], donors: Sequence[str]) -> dict:
    """Everything the golden file holds for one tokenizer style. model_factory() returns a fresh tiny model."""
    model = model_factory()
    snapshot = {"arms": {}}
    for arm in ("real", "none", "zeroed", "random"):
        snapshot["arms"][arm] = snapshot_arm(model, tokenizer, ARM_CONFIGS[arm], questions)
    pool = build_padded_pool(model, tokenizer, donors)
    snapshot["arms"]["padded"] = snapshot_arm(model, tokenizer, ARM_CONFIGS["padded"], questions, audit_pool=pool)
    snapshot["evaluator_records"] = snapshot_evaluator_records(model_factory(), tokenizer, questions)
    return json.loads(json.dumps(snapshot))
