# Two different "real_text" arms (written 2026-12-03, read-only check, no model run)

`chain_qwen25_hotpot` and `b1_qwen25` both have a `real_text` arm. They are different experiments.

## What `content_matched: true` changes (code)

| | `chain_qwen25_hotpot` `real@text` | `b1_qwen25` `real@text` (`content_matched: true`) |
|---|---|---|
| config name | `text_agent_nopass` (`harness/condition_plan.py:236`, `text_config_name`) | `A_nopass_text` (`harness/condition_plan.py:245`, `content_matched_config_name`) |
| pipeline | `lakv_v2/pipeline/text_agent.py`, `TextAgentPipeline` (`lakv/evaluator.py:790-828`) | the chain pipeline, `relay_channel = "text_stream"` (`lakv/evaluator.py:843-844`, `lakv/pipeline.py:564-607`) |
| what the receiver gets | the sender's decoded reasoning, written into a user message with fresh prompts | the whole stream the cache would hold (every earlier prompt, generated tokens, stop token), decoded to text and encoded again, then the receiver's own prompt (`lakv/b1.py:51-54`, `restream_ids`) |
| frozen settings | `text` entry | the `cache` entry (`scripts/run_matrix.py:131-136`, `settings_relay`) |
| wrong arm | not defined (`condition_plan.py:233-235`) | `A_nopass_text_audit_length_matched`: the same donor as the wrong cache arm (`lakv/b1.py:92-111`) |

For Qwen2.5 the two frozen entries hold the same template and budget (`configs/frozen/Qwen2.5-7B-Instruct.json`: `v2_neutral_c`,
448, no few-shot), so for this model the settings are not what differs. The relay format is. `logs/B1_DESIGN.md` (lines 18-21) says the
same: the older text arm mixes channel with format and content.

## Evidence they are different runs (this repository, results, same 300 questions)

| arm | accuracy | real vs real_text |
|---|---|---|
| `real` in `chain_qwen25_hotpot` | 56.7 | |
| `real` in `b1_qwen25` | 56.7 | 0 discordant of 300: the same experiment, bit for bit |
| `real_text` in `chain_qwen25_hotpot` | 52.7 | 24 only-real, 12 only-text, p = 0.065 |
| `real_text` in `b1_qwen25` | 56.3 | 3 only-real, 2 only-text, p = 1.0 |
| the two `real_text` arms against each other | | 13 vs 24 discordant, p = 0.099 |

## Which one is the main cache-versus-text comparison

The B1 one. In the B1 cell the two channels carry the same material in the same chat format and the receiver sees the same
prompt, so a gap can only come from the channel. The older `text_agent_nopass` arm also changes the format (a user message, fresh
prompts), so its gap to `real` (4.0 points, p = 0.065, CI [0.0, +8.0]) mixes channel with format. Report the older arm as the
"message-style text relay" baseline, as `logs/B1_DESIGN.md` line 102-104 already proposes.
