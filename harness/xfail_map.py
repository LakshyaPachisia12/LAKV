"""Maps every strict xfail in tests/test_arm_parity.py to a decision and a fix (tested in tests/test_xfail_map.py).

The test file is parsed, not imported, so the table cannot drift from the tests. The only hand-written part is
TEST_PLAN: what each test needs from the protocol-v2 fixes.

Outcomes:
  flips      passes once the fix is implemented and the test builds its pipelines with --protocol v2
  retarget   the decision does not make the test pass as written; the test must be rewritten against the new arm
  permanent  the decision keeps the difference on purpose; the test stays an expected failure (or becomes a label check)
"""

import ast
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FLIPS = "flips"
RETARGET = "retarget"
PERMANENT = "permanent"

TEST_PLAN: Dict[str, Tuple[str, str, str]] = {
    "test_repetition_penalty_covers_the_same_tokens_in_every_arm": (
        "Penalty applies to the current turn's generated tokens only, in every hop of every arm", FLIPS, ""),
    "test_first_generated_token_is_picked_under_the_same_processors_in_every_arm": (
        "Same scope for the first token in every arm", FLIPS,
        "The test counts the pipeline's own first-token picks, a mechanism. It flips only if the none arm takes the same "
        "prime-then-handoff path; otherwise rewrite it to compare the ids visible to the penalty at the first token."),
    "test_receiver_tokens_start_at_the_same_position_in_every_arm": (
        "Add the none_filler arm (same-length neutral filler in place of the cache)", RETARGET,
        "It compares real with the plain none arm, which is kept and still starts at position 0. Compare real with "
        "none_filler instead."),
    "test_every_relayed_sender_turn_ends_with_a_stop_token": (
        "Relay the sender's turn together with its stop token", FLIPS, ""),
    "test_no_bos_token_sits_in_the_middle_of_a_mistral_receiver_input": (
        "Encode later prompts without a second BOS (Mistral: BOS only at position 0)", FLIPS, ""),
    "test_every_sentence_in_the_receiver_prompt_is_true_for_every_arm": (
        "One neutral system prompt per hop, shared by all arms", FLIPS,
        "The fixture must read the system prompts from the v2 pipeline config."),
    "test_rlm_decision_cue_is_true_in_every_kv_arm": (
        "Run all RLM arms with --no_kv_decision_cue", RETARGET,
        "With the cue off there is no sentence left to be false. Rewrite to assert that no cue token is appended in "
        "any kv arm."),
    "test_rlm_text_and_kv_arms_append_the_same_kind_of_tokens": (
        "None. The text arm is flagged (D6) and reported", PERMANENT,
        "The channels differ by design (text versus cache)."),
    "test_text_relay_sets_the_same_repetition_penalty_as_the_kv_arms": (
        "text_agent gets the same penalty scope as the kv arms", FLIPS,
        "The test reads a repetition_penalty field on TextAgentPipelineConfig; give it that field."),
    "test_text_relay_final_token_budget_equals_the_kv_arms": (
        "text_agent gets the same 512-token budget", FLIPS, ""),
    "test_padded_arm_donor_needs_no_cutting_or_padding": (
        "None. The padded arm is kept only as a labelled legacy ablation", PERMANENT,
        "Convert to a check that the arm is labelled legacy."),
    "test_wrong_arm_cache_length_equals_the_real_cache_length": (
        "None. The tolerance stays at +/-5%", PERMANENT, "Convert to a check that the ratio stays within 5%."),
    "test_wrong_arm_covers_every_question": (
        "None. Skipped questions are reported per cell; analysis uses the matched subset", PERMANENT,
        "Convert to a check that the report lists the skipped questions."),
    "test_child_text_cannot_reach_the_final_answer_in_a_zeroed_kv_arm": (
        "llm_query returns a placeholder in the kv channels", FLIPS, ""),
    "test_random_arm_noise_is_reproducible": (
        "Seed the random arm per question", FLIPS,
        "The test calls apply_causal_audit directly with no generator, so the seed must be derived inside it."),
}


def xfail_reason(function: ast.FunctionDef) -> Optional[str]:
    """The reason string of a pytest.mark.xfail decorator on `function`, or None."""
    for decorator in function.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        func = decorator.func
        if not (isinstance(func, ast.Attribute) and func.attr == "xfail"):
            continue
        for keyword in decorator.keywords:
            if keyword.arg == "reason" and isinstance(keyword.value, ast.Constant):
                return str(keyword.value.value)
    return None


def collect_xfails(test_file: Path) -> List[dict]:
    """One row per xfail test: name, decision tag, number of runs (2 when it uses the per-model `chain` fixture)."""
    tree = ast.parse(test_file.read_text(encoding="utf-8"))
    rows = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
            continue
        reason = xfail_reason(node)
        if reason is None:
            continue
        match = re.match(r"(D\d+):", reason)
        uses_chain = any(argument.arg == "chain" for argument in node.args.args)
        rows.append({"test": node.name, "decision": match.group(1) if match else None,
                     "runs": 2 if uses_chain else 1, "reason": reason})
    rows.sort(key=lambda row: (decision_number(row["decision"]), row["test"]))
    return rows


def decision_number(decision: Optional[str]) -> int:
    if decision is None:
        return 10 ** 6
    return int(decision[1:])


def uncovered(rows: List[dict]) -> List[dict]:
    """xfails with no decision tag or no entry in TEST_PLAN."""
    return [row for row in rows if row["decision"] is None or row["test"] not in TEST_PLAN]


def outcome_totals(rows: List[dict]) -> Dict[str, int]:
    totals = {FLIPS: 0, RETARGET: 0, PERMANENT: 0}
    for row in rows:
        if row["test"] in TEST_PLAN:
            totals[TEST_PLAN[row["test"]][1]] += row["runs"]
    return totals


def render_table(rows: List[dict]) -> str:
    lines = ["| Test | Runs | Decision | Fix that should flip it | Outcome | Note |", "|---|---|---|---|---|---|"]
    for row in rows:
        fix, outcome, note = TEST_PLAN.get(row["test"], ("(no plan)", "-", ""))
        lines.append(f"| `{row['test']}` | {row['runs']} | {row['decision']} | {fix} | {outcome} | {note} |")
    totals = outcome_totals(rows)
    runs = sum(row["runs"] for row in rows)
    lines.append("")
    lines.append(f"Total {runs} strict xfail runs: {totals[FLIPS]} flip with the decisions as written, "
                 f"{totals[RETARGET]} need the test retargeted, {totals[PERMANENT]} stay expected failures by design.")
    return "\n".join(lines)
