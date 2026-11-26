# LAKV reassessment (2026-11-25)

Why this exists: the ARR reviews (scores 2/3/2), and the Phase 0 discovery
that the legacy `mismatched` audit truncated or zero-padded donor caches.
That artifact drove the paper's "wrong cache is worse than no cache"
headline. **The 30/23-point harm claim and the "KV amplifies harm vs text"
claim are withdrawn** (your decision, 2026-11-25).

| File | What |
|---|---|
| `phase0/PHASE0_FINDINGS.md` | Phase 0 results (CPU, from saved results only) |
| `phase0/*.py` | Phase 0 scripts (paths relative; byte-identical output to the originals) |
| `PHASE1_PILOT_SPEC.md` | conditions, position policies, predictions, analysis plan, pilot gates, **exact GPU commands** |
| `PROMPT_MANIFEST.md` (+ `phase1/prompt_manifest_rendered.md`) | which prompt claims are false under which condition; the neutral prompt set |
| `VERIFICATION_NOTES.md` | QK-norm architecture facts, C2C audit construction, how each code change was checked |
| `LITERATURE_COMPARISON.md` | paper by paper, with read-depth labels; provisional novelty table |
| `phase1/analyze_phase1.py` | integrity checks + prespecified contrasts + variance summaries |
| `phase1/power_sim.py` | sample-size simulation (crossed item × donor model) |
| `RESULTS_LOG.md` | **every verified result, paper-ready** (run directory, command, tables, statistics, checks, caveats) |
| `RESEARCH_LOG.md` | running log of discussions and decisions |
| `DELIVERABLE_1_AUDIT_AND_ROADMAP.md` | **start here**: audit, reviewer→action matrix, ranked contributions, primary direction, staged roadmap, registry, compute estimate, decisions |
| `../../lakv/relay_gate.py`, `../../scripts/fit_relay_gate.py` | relay gate (C1): dual-stream decode (`__rw<w>`, `__adacad` suffixes), CV gate, kill criterion |
| `../../scripts/zero_slot_attention.py` | N4: attention mass on zero-filled vs real vs masked relay slots |
| `NEW_DIRECTIONS.md` | mask-don't-zero (built), relay-contrastive decoding, gate, layer/segment/dose-response observations, transcript control (built), GPU commands |

## Reproduce Phase 0 (CPU; reads `results/` only)

```
python docs/reassessment/phase0/length_audit.py       # resize counts per run
python docs/reassessment/phase0/harm_by_resize.py     # n=50 exact-length groups
python docs/reassessment/phase0/bounds_n100.py        # n=100 tokenizer bounds
python docs/reassessment/phase0/text_vs_kv_by_group.py
python docs/reassessment/phase0/donor_replay.py       # text donors = KV donors (RNG replay)
python docs/reassessment/phase0/real_vs_mis_groups.py
python docs/reassessment/phase0/fanin_bounds.py
python docs/reassessment/phase0/claims_check.py       # Tables 2/3 + donor-clustered bootstrap
python docs/reassessment/phase0/zero_pad_cpu.py Qwen/Qwen2.5-1.5B-Instruct 8   # CPU probe, about 10 min
```

## Code changes in this phase (all additive; legacy modes unchanged)

- `lakv/causal_audit.py`:
  - new modes `mismatched_natural`, `real_zero_tail`, `real_pos_gap`,
    `real_manual_decode`;
  - `build_donor_schedule` (balanced, condition-invariant donors);
  - pool entries store `prompt_len` and a held-out index;
  - every log records lengths, resize operation and donor identity.
- `lakv/pipeline.py`:
  - Phase 1 modes act at the final hop only;
  - per-hop `last_run_hop_logs` (lengths, positions, decode path);
  - the `force_manual_decode` control;
  - the `hotpotqa_neutral` prompt set;
  - `donor_schedule`;
  - the cache-reliance measurement now uses the same position offset as
    generation.
- `lakv_v2/pipeline/text_agent.py`: keyed text pool entries, scheduled
  donors, donor logging.
- `lakv/evaluator.py` and `run.py`:
  - suffixes `_audit_<new mode>`, `_neutral`, `__d<r>`;
  - `--audit_pool_size --donor_assignment --n_donor_replicates
    --audit_pad_len --audit_gap_len`;
  - `audit_design.json` (parameters, git commit, schedules, pool
    manifests);
  - `hop_logs` saved per example; text arms now save `audit_logs`.
- `lakv/recursive_pipeline.py` + `scripts/recursive_poc_check.py`:
  `kv_audit_mismatched_natural`, `--neutral_prompts`,
  `AGGREGATOR_SYSTEM_PROMPT_NEUTRAL`, `merge_log`.
- `lakv/rlm_repl_kv.py` + `scripts/rlm_repl_kv_check.py`: the donor pool
  stores `prompt_len`; `kv_audit_mismatched_natural` splices the donor's
  own answer span.
- Tests: `tests/test_phase1_audit_modes.py` (30). Two assertions in
  `tests/test_passage_ablation_and_text_control.py` updated for the dict
  pool format. Full suite: 218 passed.

With default flags, every historical command reproduces the old behaviour:
legacy RNG donor draw, pool size 20, original prompts.

## Open decisions (for you)

| ID | Decision |
|---|---|
| D1 | Run the Phase 1 pilot: commands in `PHASE1_PILOT_SPEC.md` §9, about 2.5–3.5 GPU-hours |
| D2 | After the pilot: the confirmatory n and pool size, from `power_sim.py` (provisionally n of about 200–300, not 100) |
| D3 | Content-matched control (full donor transcript as text), not yet implemented |
| D4 | Install `statsmodels` for the GLMM sensitivity analysis |
| D5 | **Before committing to the route-dependence framing:** a full read of Cheng et al.'s calibrated-regime results and length/position appendix (web fetch, no GPU) |
| D6 | The C2C finding 17 correction (zeroed/random arms invalid) in any future write-up |
