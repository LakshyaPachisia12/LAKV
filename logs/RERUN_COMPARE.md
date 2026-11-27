# Comparing the penalty-1.0 rerun with the saved penalty-1.05 run

Written 2026-11-27. **Nothing here was run on the new run** (it does not exist yet); the commands are for you to run when
`results/rep_penalty_h2/run_<timestamp>` is finished. The only number below that was computed is the old run's capped-hop
count, by `scripts/count_capped_hops.py` on the saved files (read-only, CPU, cached tokenizer).

- **Old (penalty 1.05):** `results/v13_n300` (commit `c0802cb`, n=300, Qwen2.5-7B, HotpotQA, hidden-passage chain). It holds all
  three arms in one file: `A_nopass` (real), `A_nopass_audit_dropped` (none), `A_nopass_audit_length_matched` (wrong).
- **New (penalty 1.0):** the run made by
  `python scripts/rep_penalty_rerun.py ... --repetition_penalty 1.0 --output_dir results/rep_penalty_h2 ... --pool_hop2_only`
  (command in the report of 2026-11-27). Its results are in `results/rep_penalty_h2/run_<timestamp>/experiment_results.json`
  (replace `<timestamp>` with the folder name that run created). Its prompt log is in `results/rep_penalty_h2/prompts_*.jsonl`.

Both runs need to be finished: `compare_runs.py` refuses a folder that only has `experiment_results.partial.json`.

## 1. Accuracy per arm, paired by question, discordant counts, exact McNemar

```
python scripts/compare_runs.py results/v13_n300 results/rep_penalty_h2/run_<timestamp> --arms real none wrong --output results/rep_penalty_h2/compare_vs_1p05.json
```

For each arm (real = `A_nopass`, none = `A_nopass_audit_dropped`, wrong = `A_nopass_audit_length_matched`) it prints:
the number of questions both runs scored (`paired`), accuracy of the old and the new run on those questions, the two discordant
counts (`old only` = correct at 1.05 and wrong at 1.0, `new only` = the reverse), the exact McNemar p, and mean F1 of each.
The JSON file also has `both_correct`, `both_wrong` and `n_discordant`.

Read it with these in mind:
- **Questions are matched by index, skipped ones leave out.** The wrong arm skips questions with no donor within 5%
  (the old run skipped 12 of 300, so its paired n is at most 288). At penalty 1.0 the donors' caches change, so the skipped
  set can differ; the paired n for `wrong` is the questions both runs scored.
- **Both runs are greedy, not sampled** (this corrects an earlier version of this file, which said they sample). `rep_penalty_rerun.py`
  passes `greedy=False` (lines 86 and 188), which only means "do not override the preset"; the preset's own
  `generation_kwargs["do_sample"]` is `False` (`lakv/pipeline.py:273`; the same line was 229 at commit `c0802cb`, the old run's
  commit). The saved run's metadata also records `greedy: False` (no override) and `global_seed: None` (no seed exists, none is
  needed). The "temperature/top_p not valid" warning is HF noticing temperature and top_p next to `do_sample=False`. So no
  question flips because of sampling. A flip between the runs comes from the penalty, from the wrong arm's different donors, and from
  small GPU numerics (bf16): see `logs/NOISE_BASELINE.md` for how big the last one is and how to measure it.
- **The old run's code is the same as the new run's** apart from the penalty value and the pool format (`logs/GPU_RUN_PLAN.md`,
  section 2), so this is a penalty comparison, not a protocol comparison (no v2 switch is on).

## 2. Capped turns in both runs

```
python scripts/count_capped_hops.py results/v13_n300 --configs A_nopass A_nopass_audit_dropped A_nopass_audit_length_matched --output results/rep_penalty_h2/capped_1p05.json
python scripts/count_capped_hops.py results/rep_penalty_h2/run_<timestamp> --output results/rep_penalty_h2/capped_1p0.json
```

Each prints, per arm, the number of turns that hit the 512-token cap, the share of turns, how many questions have at least one
capped turn, a "near the cap" count (504 to 511 tokens, not counted), the longest turn, and the capped turns by hop.

**How a capped turn is known.** It is inferred, not recorded: the saved results hold the decoded text of every turn but no token
count and no cap flag, so a turn is counted as capped when its saved text, re-tokenized with the Qwen2.5 tokenizer, has at least
512 tokens. The script prints this statement above its table. The inference can be off by a few tokens either way (hence the
"near the cap" line); a turn that stopped by itself at exactly 512 tokens would be miscounted (rare). Runs made with `--fix_d3`
also keep an exact flag for each intermediate turn, and the script then compares it with the inference; neither of these two runs
has those flags.

**The old run (measured 2026-11-27, `results/v13_n300`):** 0 capped turns in every arm (900 turns in real and none, 864 in wrong),
0 questions with a capped turn, 0 turns near the cap, longest turn 496 tokens. At penalty 1.05 no turn hit the cap, as far as
re-tokenizing can tell. So any capped turns in the 1.0 run are new, and their count is the number the v2 decision waits for
(`docs/PROTOCOL_V2.md`, section 6, point 8).

Penalty 1.0 can bring repetition loops back (the `_sample_next_token` docstring in `lakv/pipeline.py`); a loop runs to the cap, so
look at the per-hop split and at the raw text of a few capped turns in `prompts_*.jsonl` (`hop_outputs`) before reading accuracy.

## 3. Order

1. Section 2, the new run: if its capped count is high, accuracy differences are partly truncation, say so.
2. Section 1.
3. The decision of `docs/PROTOCOL_V2.md` section 6 point 8 (whether v2 uses penalty 1.0 in every arm) follows from section 2.
