# Fan-in: why does a clean wrong cache fall below no cache, when in the chain it equals no cache?

Design only. No GPU, no code, no commit. Written 2026-11-17 on `exp/fanin-and-malformed`. Everything marked **[estimate]** is not measured.

## 0. The puzzle, with the numbers (Qwen2.5-7B, HotpotQA, passages hidden from the receiver)

| Topology | real | dropped (no cache) | length-matched wrong cache (no padding) | old padded mismatched |
|---|---|---|---|---|
| Chain (`A_nopass`, 92 non-skipped, 3 donor seeds) | 51.1% | 19.6% | 19.6 / 19.6 / 20.7% (= dropped, p=1 each) | 7.6% |
| Fan-in (95 non-skipped, `results/fanin_lm`) | 37.9% | 23.2% | **11.6%** (vs dropped -11.6pp, p=0.0074, 13 vs 2 discordant) | 7.4% |

Source: `final_report.txt` Part B (chain), `final_report4.txt` Step 4 (fan-in). The fan-in has one donor draw (seed 0) only.

## 1. What the existing artifacts already rule out

| Candidate artifact | Ruled out by | Evidence |
|---|---|---|
| Zero padding / truncation of the donor | length-matched arm itself | checker PASS: 190 substitutions, 0 pad/trunc, length ratios 0.954-0.989 (`final_report4.txt` Step 2/4) |
| RoPE position drift from a donor of a slightly different length (up to 5%) | `shift_control` arm | real children with the same artificial gap: 40.0% vs real 37.9%, p=0.5 (0 / 2) |
| Skip bias (the 5 skipped questions driving the gap) | paired subset | all comparisons are on the 95 non-skipped; full-n with skips counted wrong is 11.0% |
| Fan-in-specific zero positions | fan-in LM has none | same as the first row |
| Donor draw (chain) | 3 seeds | 19.6-20.7%, so the chain's "= dropped" is not a lucky draw |

**Not** ruled out: the fan-in donor draw (one seed only), and everything in section 2 below.

## 2. Candidate explanations and the cheapest discriminating arm

A structural fact common to both topologies: a donor cache contains the donor's own question text and the donor's passages (in the chain the donor Reasoner cache includes both too, with `A_nopass`). So "a foreign question/passages sit inside the cache" is true in the chain as well and, by itself, cannot explain a difference between the topologies. Whatever explains it has to be something the fan-in has and the chain lacks. That sharpens H1-H4 below: they are tested for what they add *in the fan-in*, and a result is only an explanation of the gap if it also fails to occur in the chain.

| # | Hypothesis | What it predicts | Cheapest arm | Notes |
|---|---|---|---|---|
| H1 | Wrong **passages' facts** mislead the root (the aggregator reads donor child summaries as evidence about the question) | Wrong facts are harmful; removing the foreign facts but keeping the cache the same shape removes the damage | **`donor_same_question_swapped`**: rebuild the donor child's trace with the **real question text** in the prompt but the donor's passage half; length-match to the real child. Foreign passages, correct question | Needs a new donor builder (re-run the child on a hybrid prompt). |
| H2 | A **foreign question text** inside the donor child cache confuses the root (two questions in context) | Stripping the question makes the damage go away | **`donor_question_stripped`**: rebuild the donor child with the donor passages and **no question** in the prompt (child prompt currently = question + passage half, `CHILD_SYSTEM_PROMPT` at `lakv/recursive_pipeline.py:77`); length-match | Child generation may drift (the system prompt says "along with the full question"); read 5 outputs first. |
| H3 | **Two wrong children** are worse than one (chain hop 2 has one wrong cache; the fan-in corrupts both, `causal_audit_child_idx="all"`) | One wrong child is closer to dropped; two are below | **`lm_child0_only`, `lm_child1_only`** with the existing `causal_audit_child_idx` setting, reusing the length-matched donor machinery | Almost free in code: needs no new builder, only the index setting on the length-matched arm. Cleanest first test. |
| H4 | The root has **no other information source** (fan-in aggregator sees only the question; the chain's later hops also only see the question, but hop 2 additionally attends to the model's own hop-1 output) | If the root can also read the passages, a wrong cache stops being worse than none | **`kv_withpass` x {dropped, length_matched}**: passages visible to the aggregator (the `recursive_poc_check_withpass` setting; saved padded-mismatched there = 30.0%, `results/recursive_poc_check_withpass/run_20261011_132223`). Needs matching `dropped` and `length_matched` arms in that setting | The saved with-pass run only has real / dropped / padded mismatched; the clean arm is new. |
| H5 | The aggregator's prompt tells it the cache is "findings from sub-agents" (`AGGREGATOR_SYSTEM_PROMPT`, `recursive_pipeline.py:101`), so it **trusts** it; the chain receivers' prompts do not frame the cache that way | Wrong cache is followed instead of ignored | Free first, then an arm: (free) read the 95 `length_matched` outputs for donor-answer/entity echoes, using the logged donor question; (arm) `lm` with a neutral aggregator prompt | Only the free check fits in the pre-registration table below without a prompt change; the arm changes a prompt and must be labelled as such. |
| H6 | The `dropped` baseline in the fan-in is **not "no information"**: the aggregator with no children is a plain no-context QA call that reaches 23% from the model's parametric knowledge, while a wrong cache actively pulls it away | A wrong cache anchors the model on a wrong entity; the fan-in "dropped" is the ceiling of what parametric knowledge gives | covered by the same free check as H5 (does the wrong answer echo a donor entity?) | Same free check. |

## 3. Free check to run before any GPU arm (CPU, no new generation)

Archive `sendback\s3_fanin_lm.tgz` holds the 95 `length_matched` outputs with the logged donor questions. For each question where `length_matched` is wrong and `dropped` is right (13 of the discordant pairs), test whether the prediction contains a string from the donor question or the donor's answer (the same manual-plus-string check used for Finding 9). A high echo rate supports H1/H5/H6 (content is being followed); a low rate with generic garbage supports H2/H3. It costs no GPU and decides which of the arms below to run first.

## 4. GPU cost at n=100

Measured fan-in speed: about 5.4 s/question per arm (`final_report4.txt`: kv 5.4, length_matched 5.5, shift_control 5.4 s/q) = **about 9 min per arm** at n=100. The pool was deleted after archiving (11 GB for 100 held-out questions, built in about 20 min of the 46 min run), so any length-matched arm needs a **pool rebuild of about 20 min** unless the one-off pool is kept and reused by every arm in the same run. Pool 11 GB; free disk is about 65 GB.

| Arm | New code | Pool | Arm run | Sum with pool [estimate] |
|---|---|---|---|---|
| `lm_child0_only`, `lm_child1_only` (H3) | CLI/config only | rebuild 20 min once | 2 x 9 min | about 40 min |
| `kv_withpass` dropped + length_matched (H4) | none expected; check the with-pass flag exposes both | rebuild 20 min once | 2 x 9-12 min | about 45 min |
| `lm` seeds 1, 2 (donor-draw check, same pool) | none (`--audit_donor_seed`) | shared | 2 x 9 min | 18 min on top |
| `donor_question_stripped` (H2) | new builder | 20 min (rebuilt prompts) | 9 min | about 35 min + coding |
| `donor_same_question_swapped` (H1) | new builder | 20 min | 9 min | about 35 min + coding |
| neutral-aggregator-prompt (H5 arm) | prompt variant | shared | 9 min | 9 min on top |

Recommended order: free check, then **H3 (one pool, two arms) and the extra seeds in the same run (about 1 h total)**; H4 next; the builder arms (H1, H2) only if H3 and H4 leave the gap unexplained.

## 5. Pre-registration table (written before any run; real = 37.9%, dropped = 23.2%, lm = 11.6% on the 95 paired questions)

| Result | Reading |
|---|---|
| `lm_child*_only` both reach >= dropped (>= ~20%) and lm "all" stays at 11.6% | H3: damage needs both children wrong; one wrong child is harmless like the chain |
| `lm_child*_only` stay <= ~14% | H3 rejected; one wrong child is already enough |
| `kv_withpass` length_matched >= dropped (within ~3pp) | H4: the harm exists only when the root has no other source; the chain/fan-in difference is information availability |
| `kv_withpass` length_matched still > ~8pp below dropped | H4 rejected |
| `donor_question_stripped` >= dropped, and `donor_same_question_swapped` still low | H2 (foreign question text) is the cause |
| `donor_same_question_swapped` >= dropped, `donor_question_stripped` still low | H1 (foreign passage facts) is the cause |
| both builder arms stay low | the cause is not the content of the donor prompt at all (look at H3/H5 or structural effects of the merged cache) |
| donor-echo rate in the free check is high (e.g. >= 30% of the 13) | the aggregator follows the wrong content (H1/H5/H6 supported) |
| seeds 1, 2 of `lm` give 11.6 +/- 4pp | the single-draw fan-in number is stable (as the chain's was) |
| seeds differ by > 8pp | the fan-in "below dropped" is partly a donor-draw effect; do not cite 11.6% as a point value |

Caveat on every reading: n=100, one model, one dataset, exact McNemar on about 95 pairs. The fan-in LM-vs-dropped gap is p=0.0074 with 13 vs 2 discordant pairs; a null on a sub-arm would mean "not distinguishable from dropped at this n", not "equal".

## 6. Decisions I need from you

1. OK to spend about 1 GPU-hour on H3 + extra donor seeds first (needs no new donor-building code)?
2. Is a prompt-changing arm (H5) acceptable in the paper, or is every arm restricted to the existing prompts?
3. Keep the pool this time (11 GB) so the arms can be run in separate sessions?
