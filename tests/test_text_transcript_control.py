"""Content-matched text control (relay_content="transcript", config base
"text_transcript"). CPU only; the generator is stubbed so no model is needed.

What it must guarantee: the receiver gets the upstream transcript (Reasoner
input WITH passages + every earlier response), under nopass too; under
"mismatched" it gets the DONOR's transcript (donor passages + donor
reasoning); historical "last" behaviour is unchanged.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lakv_v2.pipeline.text_agent import (TextAgentPipeline, TextAgentPipelineConfig,
                                         format_transcript, receiver_user_content)

Q = "Context:\n[A] Alpha was written by Bob.\n\nQuestion: Who wrote Alpha?"
QD = "Context:\n[Z] Zeta is a river.\n\nQuestion: What is Zeta?"


def _stub_pipe(cfg, **kw):
    pipe = TextAgentPipeline.__new__(TextAgentPipeline)
    TextAgentPipeline.__init__(pipe, model=None, tokenizer=None, config=cfg, device="cpu", **kw)
    seen = []

    def fake_generate(system_prompt, user_content, max_new_tokens, include_few_shot=False):
        seen.append(user_content)
        return f"R{len(seen)}"
    pipe._generate = fake_generate
    return pipe, seen


def test_format_transcript():
    t = format_transcript(Q, ["r0", "v1"])
    assert t.startswith("Input given to the Reasoner:\n" + Q)
    assert "Reasoner's response:\nr0" in t and "Verifier's response:\nv1" in t


def test_last_mode_unchanged():
    a = receiver_user_content(Q, "Verifier", "x", "none", None, True)
    b = receiver_user_content(Q, "Verifier", "x", "none", None, True, "last")
    assert a == b == f"Question: {Q}\n\nVerifier's response:\nx\n"


@pytest.mark.parametrize("sees", [True, False])
def test_transcript_relay_carries_passages_and_all_responses(sees):
    cfg = TextAgentPipelineConfig(dataset="hotpotqa", relay_content="transcript",
                                  receiver_sees_passages=sees)
    pipe, seen = _stub_pipe(cfg)
    res = pipe.run(Q)
    verifier_in, finalizer_in = seen[1], seen[2]
    assert "Earlier agents' transcript:" in finalizer_in
    # passages reach the finalizer through the relay even under nopass
    assert finalizer_in.count("[A] Alpha was written by Bob.") == (2 if sees else 1)
    assert "Reasoner's response:\nR1" in finalizer_in and "Verifier's response:\nR2" in finalizer_in
    assert "Reasoner's response:\nR1" in verifier_in and "Verifier's response" not in verifier_in
    assert res.hop_bytes[1] == len(format_transcript(Q, ["R1", "R2"]).encode())


def test_transcript_mismatched_uses_donor_transcript_and_logs():
    from lakv.anchor_table import question_key
    rec = {}
    cfg0 = TextAgentPipelineConfig(dataset="hotpotqa")
    p0, _ = _stub_pipe(cfg0, record_text_pool=rec)
    p0.run(QD)
    entry = rec[1][0]
    assert "[Z] Zeta is a river." in entry["transcript"]
    cfg = TextAgentPipelineConfig(dataset="hotpotqa", relay_content="transcript",
                                  text_audit_mode="mismatched", receiver_sees_passages=False)
    pipe, seen = _stub_pipe(cfg, text_pool=rec,
                            donor_schedule={question_key(Q): question_key(QD)})
    pipe.run(Q)
    fin = seen[2]
    assert "[Z] Zeta is a river." in fin and "[A] Alpha" not in fin
    log = pipe.last_run_audit_logs[-1]
    assert log["relay_content"] == "transcript" and log["donor_key"] == question_key(QD)
    assert log["donor_text_chars"] == len(entry["transcript"])


def test_transcript_mode_rejects_pool_without_transcripts():
    cfg = TextAgentPipelineConfig(dataset="hotpotqa", relay_content="transcript",
                                  text_audit_mode="mismatched")
    pipe, _ = _stub_pipe(cfg, text_pool={0: ["plain"], 1: ["plain"]})
    with pytest.raises(ValueError):
        pipe.run(Q)
    with pytest.raises(ValueError):
        TextAgentPipelineConfig(relay_content="everything")


def test_evaluator_builds_text_transcript():
    from lakv.evaluator import Evaluator, TEXT_BASES, parse_config_variants
    ev = Evaluator.__new__(Evaluator)
    ev.model, ev.tokenizer, ev.device = None, None, "cpu"
    assert TEXT_BASES["text_transcript"] == "transcript"
    p = parse_config_variants("text_transcript_nopass_audit_mismatched__d1")
    assert p["base"] == "text_transcript" and p["nopass"] and p["replicate"] == 1
    pipe, kind = ev._build_pipeline("text_transcript_nopass", None, dataset="hotpotqa")
    assert kind == "text" and pipe.config.relay_content == "transcript"
    assert not pipe.config.receiver_sees_passages
    pipe2, _ = ev._build_pipeline("text_agent", None, dataset="hotpotqa")
    assert pipe2.config.relay_content == "last"
