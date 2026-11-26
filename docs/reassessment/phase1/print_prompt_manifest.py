"""Render the exact system prompt + receiver user message every agent sees,
per audit condition, from the live code (no transcription). Output is the
appendix of PROMPT_MANIFEST.md.

    python docs/reassessment/phase1/print_prompt_manifest.py > docs/reassessment/phase1/prompt_manifest_rendered.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lakv.pipeline import PROMPT_SETS, LAKVPipeline  # noqa: E402
from lakv_v2.pipeline.text_agent import receiver_user_content  # noqa: E402
from lakv.recursive_pipeline import (  # noqa: E402
    AGGREGATOR_SYSTEM_PROMPT, AGGREGATOR_SYSTEM_PROMPT_NEUTRAL, CHILD_SYSTEM_PROMPT)

Q = "Context:\n[P1] <passage 1 text>\n\n[P2] <passage 2 text>\n\nQuestion: <question>"
ROLES = ["Reasoner", "Verifier", "Finalizer"]


def block(title, text):
    return f"**{title}**\n\n```text\n{text}\n```\n"


out = ["# Rendered prompts (generated, do not edit)\n",
       "Placeholder question blob: `Context: [P1]..[P2].. Question: <question>`.\n"]
for ps in ("hotpotqa", "hotpotqa_neutral"):
    out.append(f"\n## Prompt set `{ps}`\n")
    for i, role in enumerate(ROLES):
        out.append(block(f"{role} system prompt", PROMPT_SETS[ps][i]))
    out.append("\n### KV chain (lakv/pipeline.py): receiver user message\n")
    out.append("Every KV arm (real, dropped, mismatched*, real_*) uses the SAME user message; "
               "only the injected cache differs.\n")
    for nopass in (False, True):
        um = LAKVPipeline._question_only(Q) if nopass else Q
        out.append(block(f"Verifier/Finalizer user message, passages {'HIDDEN (_nopass)' if nopass else 'visible'}", um))
    out.append("\n### Text relay (lakv_v2/pipeline/text_agent.py): Finalizer user message\n")
    for nopass in (False, True):
        for mode in ("none", "mismatched", "dropped"):
            um = receiver_user_content(Q, "Verifier", "<real Verifier text>", mode, "<donor Verifier text>", not nopass)
            out.append(block(f"text mode={mode}, passages {'HIDDEN' if nopass else 'visible'}", um))
out.append("\n## Fan-in (lakv/recursive_pipeline.py)\n")
out.append(block("Child system prompt", CHILD_SYSTEM_PROMPT))
out.append(block("Aggregator system prompt (original)", AGGREGATOR_SYSTEM_PROMPT))
out.append(block("Aggregator system prompt (neutral, --neutral_prompts)", AGGREGATOR_SYSTEM_PROMPT_NEUTRAL))
out.append("Aggregator user message: `Question: <question>` (plus `Passages: ...` before it only with "
           "--aggregator_sees_passages). Same in every condition.\n")
print("\n".join(out))
