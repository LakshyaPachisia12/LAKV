"""Build claims_table_v5.md = claims_table_v4.md rows 1-51 byte-identical + section I (rows 52-67) + notes + coverage grid."""
V4 = open('C:/Users/Student5/Projects/LAKV_runs/claims_table_v4.md', encoding='utf-8').read().split('\n')
i_xref = next(i for i, l in enumerate(V4) if l.startswith('## Cross-references to older rows'))
head, tail = V4[:i_xref], V4[i_xref:]
head[0] = '# Claims table v5 (LAKV / "Worse Than Silence"), 2026-11-20'

def R(n, claim, model, setting, nn, effect, folder, cfg, padded, cav, status, ver):
    return f"| {n} | {claim} | {model} | {setting} | {nn} | {effect} | {folder} | {cfg} | {padded} | {cav} | {status} | {ver} |"

LMCFG = '`A_nopass_audit_length_matched` (reused saved `A_nopass`, `A_nopass_audit_dropped`)'
rows = []
rows.append('| **I. Added 2026-11-20 (overnight 13). Flags: [NEW CELL] = a model x dataset cell not run before; [POST-HOC] = chosen after seeing the data; [OBSERVATION] = not a finding. Reused real/dropped rows were checked: the first 20 `A_nopass` answers of a fresh run are identical to the saved run (20/20) in every Step 1 cell; Qwen2.5/HotpotQA n=300: first 100 identical (100/100). LM = clean length-matched wrong cache; pairs exclude questions with no donor within 5%.** |')
rows.append(R(52, '[NEW CELL] Hidden chain, Mistral, HotpotQA: a clean length-matched wrong cache is BELOW the no-cache arm (borderline) and far below real', 'Mistral-7B-v0.3', 'HotpotQA, hidden chain `A_nopass`', '100 (89 paired; 11 skipped = 11%)',
  'LM 14.6% vs real 50.6% -36.0pp p=1.9e-8 (34/2); vs dropped 23.6% -9.0pp p=0.077 (12/4)', '`sendback\\s4_v13_1a_mistral_hotpot.tgz`; reused `results/m7_mask` (real 51.0, dropped 23.0)', LMCFG, 'No', 'Single run; one donor draw (seed 0); pool 64 donors (floor((61-14)/0.715)=64); dropped-vs-LM not significant at 0.05', 'WEAK',
  'NEW (overnight 13). Identity 20/20; checker PASS (178 substitutions, length ratios 0.951-1.050, 0 violations); skip 11%.'))
rows.append(R(53, '[NEW CELL] Hidden chain, Qwen3-8B, HotpotQA: a clean wrong cache equals no cache', 'Qwen3-8B', 'HotpotQA, hidden chain `A_nopass`', '100 (87 paired; 13 skipped = 13%)',
  'LM 18.4% vs real 60.9% -42.5pp p=5.7e-8 (43/6); vs dropped 21.8% -3.4pp p=0.51 (6/3)', '`sendback\\s4_v13_1b_qwen3_hotpot.tgz`; reused `results/v9_q3_mask` (real 59.0, dropped 23.0)', LMCFG, 'No', 'Single run; pool 58 donors (floor((61-14)/0.80)=58; measured 0.48 GB/donor, so the pool was smaller than disk allowed)', 'WEAK',
  'NEW (overnight 13). Identity 20/20; checker PASS (179 substitutions, 0.950-1.049, 0 violations); skip 13%.'))
rows.append(R(54, '[NEW CELL] Hidden chain, Qwen2.5, 2Wiki: a clean wrong cache equals no cache (replicates row 17 on a second dataset)', 'Qwen2.5-7B', '2Wiki, hidden chain `A_nopass`', '100 (95 paired; 5 skipped = 5%)',
  'LM 24.2% vs real 45.3% -21.1pp p=8.8e-5 (23/3); vs dropped 25.3% -1.1pp p=1.0 (8/7)', '`sendback\\s4_v13_1c_q25_2wiki.tgz`; reused `results/v11_2wiki_q25` (real 45.0, dropped 24.0)', LMCFG, 'No', 'Single run; pool 100 donors (cap 100)', 'WEAK',
  'NEW (overnight 13). Identity 20/20; checker PASS (191 substitutions, 0.950-1.050, 0 violations); skip 5%.'))
rows.append(R(55, '[NEW CELL] Hidden chain, Mistral, 2Wiki: a clean wrong cache is below no cache (nominally significant, uncorrected)', 'Mistral-7B-v0.3', '2Wiki, hidden chain `A_nopass`', '100 (91 paired; 9 skipped = 9%)',
  'LM 15.4% vs real 35.2% -19.8pp p=0.0039 (27/9); vs dropped 26.4% -11.0pp p=0.0213 (13/3)', '`sendback\\s4_v13_1d_mistral_2wiki.tgz`; reused `results/v12_2wiki_mistral` (real 35.0, dropped 25.0)', LMCFG, 'No', 'Single run; p=0.021 is one of four Step 1 cells, uncorrected (does not survive Bonferroni x4); pool 64 donors', 'WEAK',
  'NEW (overnight 13). Identity 20/20; checker PASS (182 substitutions, 0 violations); skip 9%.'))
rows.append(R(56, '[POST-HOC grouping] Clean wrong cache vs no cache by model: Qwen2.5 and Qwen3 cells show no difference (-1.1, -3.4pp, and row 59 0.0pp), Mistral cells show a deficit (-9.0pp p=0.077, -11.0pp p=0.021)', 'Qwen2.5; Qwen3; Mistral', 'HotpotQA and 2Wiki, hidden chain', '100 per cell',
  'See rows 17, 52-55, 59. Mistral pooled over both datasets was NOT computed', 'assembled from rows 17, 52-55, 59 (no new run)', 'same', 'No', 'Grouping by model family chosen after seeing the cells; 6 cells, one run each; Mistral deficits individually borderline', 'WEAK',
  'NEW (overnight 13), post-hoc grouping. It is an observation that Mistral differs; no mechanism.'))
rows.append(R(57, 'Qwen2.5, HotpotQA, n=300 (100 saved + 200 new questions): a real cache beats no cache by 33pp', 'Qwen2.5-7B', 'HotpotQA, hidden chain `A_nopass`', '300',
  'real 51.7% vs dropped 18.7% +33.0pp p=3.0e-21 (111/12), bootstrap 95% CI [+26.7, +39.3]', '`sendback\\s4_v13_n300.tgz` (results/v13_n300)', '`A_nopass`, `A_nopass_audit_dropped`', 'No', 'One model, one dataset, one run (greedy); saved n=100 arms resumed from question 100 (checkpoint splice)', 'SUPPORTED',
  'NEW (overnight 13). Re-run of `A_nopass` on questions 0-99 identical to the saved run 100/100; questions identical across the six saved arms; first-100 subset of the merged file reproduces the saved numbers (52.0 / 20.0).'))
rows.append(R(58, 'Qwen2.5, HotpotQA, n=300: a clean length-matched wrong cache is -3.5pp from the no-cache arm (borderline, CI touches 0) and 36.8pp below real; not distinguishable from no cache but a small deficit is not excluded', 'Qwen2.5-7B', 'HotpotQA, hidden chain `A_nopass`', '300 (288 paired; 12 skipped = 4%)',
  'LM 13.9% vs dropped -3.5pp p=0.087 (9/19) CI [-6.9, 0.0]; vs real -36.8pp p=5.0e-24 (10/116) CI [-43.4, -30.6]; on the 288: real 50.7, dropped 17.4', '`sendback\\s4_v13_n300.tgz`', LMCFG.replace('(reused `A_nopass`, `A_nopass_audit_dropped`)', '(fresh over questions 0-299, donors from index 300+)'), 'No', 'LM arm re-run on all 300 with a new donor pool (100 donors from idx 300+; the n=100 LM run used idx 100-199), so it is not a splice; first-100 subset: -1.1pp p=1 (5/6)', 'WEAK',
  'NEW (overnight 13). Checker PASS (576 substitutions, 0 violations); pool 100 donors, 18.9 GB. Qualifies row 17 (see notes).'))
rows.append(R(59, '[NEW CELL] Hidden chain, Qwen3-8B, 2Wiki: a clean wrong cache equals no cache', 'Qwen3-8B', '2Wiki, hidden chain `A_nopass`', '100 (92 paired; 8 skipped = 8%)',
  'LM 21.7% vs dropped 21.7% 0.0pp p=1 (7/7); vs real (56.5% on these 92) -34.8pp p=4.7e-10 (0/32)', '`sendback\\s4_v13_s3.tgz`', LMCFG.replace('(reused `A_nopass`, `A_nopass_audit_dropped`)', '(same run as row 60)'), 'No', 'Single run; pool 46 donors (floor((51-14)/0.80)=46; free disk was 51 GB); run interrupted by a machine reboot and resumed from its checkpoint (see row 67)', 'WEAK',
  'NEW (overnight 13). Checker PASS (185 substitutions, 0 violations); skip 8%.'))
rows.append(R(60, '[NEW CELL] Qwen3-8B on 2Wiki: padding is harmless (masked or not) but 15% zero fill costs 20pp vs real and the attention mask does NOT repair it; this differs from Qwen3 on HotpotQA (row 42)', 'Qwen3-8B', '2Wiki, hidden chain `A_nopass`', '100',
  'real 54.0, dropped 20.0 (+34pp p=5.4e-9, 36/2); pad10 52.0 (vs real -2pp p=0.5; vs dropped +32pp); pad10 masked 53.0 (vs real -1pp p=1); fill15 34.0 (vs real -20pp p=1.8e-4, 4/24; vs dropped +14pp p=0.0125, 21/7); fill15 masked 36.0 (vs real -18pp p=0.0014, 6/24; vs dropped +16pp p=0.0037)', '`sendback\\s4_v13_s3.tgz`', '`A_nopass`, `A_nopass_audit_dropped`, `A_nopass_audit_real_pad10[_maskzero]`, `A_nopass_audit_real_fill15[_maskzero]`', 'No', 'Single run, n=100. No zero-attention gate on Qwen3/2Wiki, so "the damage is not through attention to the zero positions" is NOT established, only that masking those positions does not help. Row 43 (tiny attention on zero positions) was measured on HotpotQA only', 'WEAK',
  'NEW (overnight 13). Gate (20 q): A_nopass 14/20 fluent, dropped 4/20, 0 empty. Mechanism OPEN.'))
rows.append(R(61, '[NEW CELL] Need curve, Mistral, HotpotQA: the real-minus-dropped gap grows with the number of hidden passages (+4 / +16 / +20 / +28pp for visible / 1 gold / 2 gold / all hidden)', 'Mistral-7B-v0.3', 'HotpotQA, chain `A`, `A_hidegold1/2`, `A_nopass`', '100 per cell',
  'real 53/48/44/51, dropped 49/32/24/23; p=0.45 (10/6), 0.0015 (20/4), 8.2e-4 (27/7), 8.4e-6 (34/6)', '`sendback\\s4_v13_s4.tgz`; reused `results/mistral_lm` (visible real, 53%) and `results/m7_mask` (all hidden)', '`A_hidegold1/2` and `_audit_dropped`; new `A_audit_dropped`', 'No', 'One hide seed (0); visible-dropped row is new (no saved row existed); only the visible real row and the all-hidden rows are reused', 'WEAK',
  'NEW (overnight 13). Real and dropped hid identical passages for 100/100 questions at both gold levels (hide check). Same shape as Qwen2.5 on HotpotQA (row 21).'))
rows.append(R(62, '[NEW CELL] Need curve, Qwen3-8B, HotpotQA: the gap rises then flattens (+1 / +16 / +37 / +36pp); hiding 2 gold passages already gives the full gap', 'Qwen3-8B', 'HotpotQA, chain `A`, `A_hidegold1/2`, `A_nopass`', '100 per cell',
  'real 63/60/58/59, dropped 62/44/21/23; p=1.0 (12/11), 0.0090 (25/9), 2.5e-8 (42/5), 2.1e-7 (43/7)', '`sendback\\s4_v13_s4.tgz`; reused `results/v9_q3_mask` (all hidden)', '`A`, `A_audit_dropped`, `A_hidegold1/2` and `_audit_dropped`', 'No', 'One hide seed (0); visible rows are new (no saved n=100 Qwen3 visible run)', 'WEAK',
  'NEW (overnight 13). Hide check 100/100 identical at both levels. The real arm is flat (58-63) on Qwen3.'))
rows.append(R(63, '[OBSERVATION][POST-HOC] The non-monotone real accuracy of row 49 is model dependent: Mistral shows a smaller dip and rebound (53 / 48 / 44 / 51; all-hidden vs 2-gold +7pp p=0.17, not significant), Qwen3 shows none (63 / 60 / 58 / 59; +1pp p=1)', 'Mistral; Qwen3', 'HotpotQA, `A`, `A_hidegold1/2`, `A_nopass`', '100 per cell',
  'Mistral: all vs gold2 +7pp p=0.167 (13/6); all vs gold1 +3pp p=0.61; visible vs gold2 +9pp p=0.049 (13/4). Qwen3: all vs gold2 +1pp p=1 (6/5); visible vs gold2 +5pp p=0.23', '`sendback\\s4\\v13_nonmono_new.txt`', 'same as rows 61-62', 'No', 'Same contrasts as row 49 but only 3 of 6 reported; uncorrected; the one p<0.05 (visible vs gold2 on Mistral) is the opposite direction to a "rebound" test', 'OPEN',
  'NEW (overnight 13). Recomputed from saved JSON. Row 49 hypothesis (visible/cache mismatch) still untested; no arm rebuilds the cache from the reduced passage set.'))
rows.append(R(64, '[NEW DATASET] Region ablation, Qwen2.5, 2Wiki: passages-only relay drops to 31% (significantly below real, not significantly above no cache); reasoning-only keeps 40% (not significantly below real, clearly above no cache); on HotpotQA both regions were ~ real (row 41)', 'Qwen2.5-7B', '2Wiki, hidden chain `A_nopass`', '100',
  'passages-only 31.0%: vs real 45.0 -14pp p=0.0125 (21/7); vs dropped 24.0 +7pp p=0.19 (14/7). reasoning-only 40.0%: vs real -5pp p=0.18 (7/2); vs dropped +16pp p=0.0015 (20/4)', '`sendback\\s4_v13_s5.tgz`', '`A_nopass_region_passages_only`, `A_nopass_region_reasoning_only` (reused real/dropped from `results/v11_2wiki_q25`)', 'No', 'Single run; two arms, the contrasts were set by the plan but the reading "information sits in the reasoning region" is [POST-HOC]; mask-vs-delete bf16 caveat from row 41 applies', 'WEAK',
  'NEW (overnight 13). 0 skipped. No zero-attention gate run on 2Wiki.'))
rows.append(R(65, '[NEW CELL] Region ablation, Qwen3-8B, HotpotQA: both arms are ~ real and far above no cache (same pattern as row 41)', 'Qwen3-8B', 'HotpotQA, hidden chain `A_nopass`', '100',
  'passages-only 58.0%: vs real 59.0 -1pp p=1 (11/10); vs dropped 23.0 +35pp p=1.8e-7 (41/6). reasoning-only 63.0%: vs real +4pp p=0.125 (0/4... new-only 4); vs dropped +40pp p=4.2e-9 (45/5)', '`sendback\\s4_v13_s5.tgz`', '`A_nopass_region_passages_only`, `A_nopass_region_reasoning_only` (reused real/dropped from `results/v9_q3_mask`)', 'No', 'Single run; "neither region alone is needed" (redundancy) not "this region carries the information"', 'WEAK',
  'NEW (overnight 13). 0 skipped.'))
rows.append(R(66, 'HF cache inventory: the only non-Qwen, non-Mistral instruct LLM present is Phi-3.5-mini-instruct (32 layers, MHA, ~3.8B); no 7-8B model outside Qwen/Mistral is cached; query/key normalisation exists only in the Qwen3 modeling code (qwen2, mistral, phi3 have none)', '-', 'config.json and transformers 5.16.1 modeling files', '-',
  '9 models: Qwen2.5 0.5B/1.5B/3B/7B, Qwen3 1.7B/4B/8B, Mistral-7B-Instruct-v0.3, Phi-3.5-mini; plus C2C_Fuser and LaBSE (non-LLM)', '`step6_hf_cache.txt`', '-', 'No', 'Phi-3.5 parameter count (~3.8B) is from memory, not read from the config; nothing was run on any of these models', 'SUPPORTED',
  'NEW (overnight 13). CPU only; layer/head counts read from config.json; q_norm/k_norm presence checked by grep on the installed modeling files.'))
rows.append(R(67, 'Run integrity, overnight 13: all Step 1 cells and the Step 2 splice passed their identity gates; Step 3 was interrupted by a machine reboot and resumed from its checkpoint; no result file or source file was changed', '-', 'process', '-',
  'Reboot at 18:30:42 killed the job during Step 3 (A_nopass complete, dropped arm at question 3); resumed 21:11 from the checkpoint with the same donor pool (46 donors); about 2h40m of idle GPU; GPU wall time about 12.5 h (cap 18 h); all six LM donor checks PASS', '`overnight13_log.txt`, `progress13.txt`', '-', 'No', 'The dropped arm of Step 3 was re-run from its first question after the reboot (greedy, so identical by design); no check was made that the resumed arms equal a single uninterrupted run', 'SUPPORTED',
  'NEW (overnight 13). No source edits, no commits; git status clean, HEAD c0802cb == origin/exp/fanin-and-malformed.'))
rows.append(R(68, 'Qwen2.5, HotpotQA, n=300: unmasked pad10 equals no cache, unmasked fill15 is 10pp BELOW no cache (significant at n=300, borderline at n=100), and masking restores both to about real', 'Qwen2.5-7B', 'HotpotQA, hidden chain `A_nopass`', '300',
  'pad10 19.3% (vs dropped +0.7pp p=0.91 CI [-5.0,+6.3]; vs real -32.3pp p=1.4e-24); pad10 masked 55.0% (vs real +3.3pp p=0.076 (18/8) CI [0.0,+6.7]; vs dropped +36.3pp); fill15 8.7% (vs dropped -10.0pp p=7.3e-5 (13/43) CI [-15.0,-5.3]; vs real -43.0pp p=1.9e-35); fill15 masked 48.7% (vs real -3.0pp p=0.34 (30/39) CI [-8.3,+2.3]; vs dropped +30.0pp p=3.6e-18)', '`sendback\s4_v13_n300.tgz`', '`A_nopass_audit_real_pad10[_maskzero]`, `A_nopass_audit_real_fill15[_maskzero]`', 'No', 'One model, one dataset, one run; saved n=100 arms resumed from question 100; masked pad10 nominally above real (+3.3pp, CI touches 0), read as restored, not improved', 'SUPPORTED',
  'NEW (overnight 13). Same identity gate and splice as row 57. Table: `sendback/s4/v13_n300_after_g4_fill.txt`. 0 skipped.'))
# fix a typo-prone effect cell in row 65
rows = [r.replace('(0/4... new-only 4)', '(0/4)') for r in rows]

notes = '''
## Cross-references added in v5 (rows 1-51 left untouched, statuses unchanged)
- Row 17 (SUPPORTED, "LM equals no cache", Qwen2.5 HotpotQA n=100, p=1): at n=300 (row 58) the point estimate is -3.5pp, p=0.087, CI [-6.9, 0.0]. This does not overturn the row (not significant, the first-100 subset reproduces p=1) but a reader should say "not distinguishable from no cache; a deficit of a few pp is not excluded". Mistral cells (rows 52, 55) show LM below dropped; Qwen cells (rows 53, 54, 59) do not (row 56, post-hoc grouping).
- Rows 28-29 (SUPPORTED): confirmed at n=300 (row 68): pad10 masked 55.0% vs real +3.3pp p=0.076 CI [0.0, +6.7]; fill15 masked 48.7% vs real -3.0pp p=0.34 CI [-8.3, +2.3]. NEW at n=300: unmasked fill15 is significantly below the no-cache arm (8.7 vs 18.7, -10.0pp p=7.3e-5 CI [-15.0, -5.3]); at n=100 this was -9pp p=0.064. Unmasked pad10 is not below it (+0.7pp p=0.91). Numbers in the n=300 table in `sendback\\s4\\v13_n300_after_g4_fill.txt`.
- Row 21 (SUPPORTED, HotpotQA monotone gap): the rising gap now also appears on Mistral (+4/+16/+20/+28, row 61) and Qwen3 (+1/+16/+37/+36, flat after 2 gold, row 62). Row 21 remains a HotpotQA statement; the only 2Wiki curve is Qwen2.5 (row 48, not monotone).
- Row 41 (WEAK, region ablation, "neither region alone is needed"): Qwen3/HotpotQA agrees (row 65); Qwen2.5/2Wiki does not for the passages-only arm (row 64: 31% vs real 45%, p=0.0125). Row 41 is HotpotQA-only.
- Row 42 (WEAK, "Qwen3 is not hurt by pad or fill"): holds for pad on 2Wiki (row 60) but NOT for fill on 2Wiki (-20pp vs real, mask does not repair). The generalisation "Qwen3 is robust to zero positions" is therefore dataset dependent. Row 43's explanation (tiny attention on zero positions) was measured on HotpotQA and does not carry to this result.
- Row 49 (OPEN, non-monotone real accuracy): model dependent (row 63).
- Row 50 (WEAK, fill15 mask recovery): with Qwen2.5/HotpotQA at n=300 (-3.0pp, CI includes 0) and the new Qwen3/2Wiki cell (row 60, not repaired), full recovery is 1 of 6 model x dataset cells (Qwen2.5/HotpotQA), partial or none in the other five. Still a post-hoc grouping.
- Row 34 (OPEN): the hidden-chain LM control is now run on Mistral and Qwen3 (rows 52, 53, 55, 59); fan-in and delegation controls on Mistral/Qwen3 and any multi-dose sweep are still not run (row 44 stands).

## Which earlier WEAK rows are upgraded or overturned by overnight 13 (statuses NOT edited here; this is a recommendation for the author)
Upgrade candidates (more power, same direction): none of the WEAK rows is formally upgraded by this overnight; the n=300 run raises Qwen2.5/HotpotQA real-vs-dropped (new row 57) and the mask results for fill15 and pad10 (rows 28-29 are already SUPPORTED).
- Row 46 (WEAK, Qwen2.5 2Wiki mask replication): consistent with the n=300 HotpotQA numbers (row 68); still a single n=100 cell on 2Wiki. Stays WEAK.
- Row 47 (WEAK, Mistral 2Wiki): Step 1 cell 1d adds the LM control (row 55); no new mask data. Stays WEAK.
- Row 42 (WEAK, Qwen3 robust): partly overturned on 2Wiki for fill (row 60). Suggested wording: "Qwen3 is robust to padding on both datasets; robust to 15% fill on HotpotQA only".
- Row 41 (WEAK, region ablation): not overturned on HotpotQA (Qwen3 agrees), contradicted for one arm on 2Wiki (row 64). Suggested wording: HotpotQA only.
- Row 48 (WEAK, 2Wiki gap not monotone) and 49 (OPEN): unchanged; no other model has a 2Wiki curve.
- Row 50 (WEAK): the grouping weakens (1 of 6 cells recover fully).
- Row 36-38 (fan-in): not touched.
Overturned: none.

## Change list v5 (2026-11-20)
1. Rows 1-51 are copied verbatim from claims_table_v4.md; only the title line changed. v3 and v4 cross-references and change lists are kept below as history.
2. Added section I, rows 52-68 (overnight 13). Statuses: SUPPORTED 57, 66, 67, 68; WEAK 52, 53, 54, 55, 56, 58, 59, 60, 61, 62, 64, 65; OPEN 63. No existing status changed. Rows 57 and 68 are SUPPORTED (68: same basis) because n=300 with a tight bootstrap CI, single model/dataset/run; rows 66-67 are inventory/integrity, not scientific claims.
3. Post-hoc flags: row 56 (grouping by model), row 63 (observation, 3 of 6 contrasts reported), row 64 (reading of the result). Uncorrected multiple comparisons: row 55 (one of four Step 1 cells), row 63.
4. Row 58 is not a splice: the LM arm was re-run on all 300 questions with a new donor pool.
5. Reused baselines: Step 1 cells reuse saved real/dropped arms after a 20/20 identical-answer check; Step 4 reuses saved visible/all-hidden rows where they exist (Mistral visible real, both models all-hidden) and runs the missing visible rows (Mistral visible dropped; Qwen3 visible real and dropped).
6. Not verified in v5: everything v4 listed as unverified; zero-attention gates on 2Wiki and on Qwen3/2Wiki; seeds (one run per cell, one donor draw, one hide seed); the type mix of the 100 2Wiki questions; the numbers in rows 1-51 were not re-derived.
'''

coverage = '''
## Coverage grid (model x dataset x experiment), after overnight 13
Cell content = row(s) in this table with n. "-" = not run. "conf." = run but confounded (not usable). n=100 unless stated. Hidden-chain setting unless stated.

| model / dataset | real vs dropped | visible chain `A` | LM clean wrong cache | pad10 +mask | fill15 +mask | need curve (gold1/2) | region ablation | multi-dose sweep | layer band | fan-in |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5 / HotpotQA | rows 7, 57 (n=300) | row 18 | rows 17, 58 (n=300) | rows 28-29, 68 (n=300) | rows 28-29, 68 (n=300) | row 21 | row 41 | row 28 | row 40 (conf.) | rows 22, 24, 36-39 |
| Qwen2.5 / 2Wiki | row 46 | row 48 (A 48 vs dropped 34) | row 54 | row 46 | row 46 | row 48 | row 64 | - (two doses) | - | - |
| Mistral / HotpotQA | rows 8, 35 | row 20 | row 52 | row 35 | row 35 | row 61 | row 41 | - (row 44) | - | - |
| Mistral / 2Wiki | row 47 | - | row 55 | row 47 | row 47 | - | - | - | - | - |
| Qwen3-8B / HotpotQA | rows 12, 42 | row 62 (visible rows) | row 53 | row 42 | row 42 | row 62 | row 65 | - | - | - |
| Qwen3-8B / 2Wiki | row 60 | - | row 59 | row 60 | row 60 | - | - | - | - | - |

Filled by overnight 13: LM on Mistral/HotpotQA, Qwen3/HotpotQA, Qwen2.5/2Wiki, Mistral/2Wiki, Qwen3/2Wiki; Qwen3/2Wiki all arms; need curve on Mistral/HotpotQA and Qwen3/HotpotQA; region ablation on Qwen2.5/2Wiki and Qwen3/HotpotQA; Qwen2.5/HotpotQA at n=300.
Still empty: need curve on Mistral/2Wiki, Qwen3/2Wiki; region ablation on Mistral/2Wiki and Qwen3/2Wiki; visible chain on Mistral/2Wiki and Qwen3/2Wiki; fan-in on every cell except Qwen2.5/HotpotQA; any multi-dose sweep outside Qwen2.5/HotpotQA; layer band (confounded on its only cell); any other family (none cached; Phi-3.5-mini is 3.8B, row 66).
'''
out = head + rows + [''] + tail + notes.split('\n') + coverage.split('\n')
# rows go right after row 51: head ends with the blank line after row 51's row; place rows before that blank line
idx = max(i for i, l in enumerate(head) if l.startswith('| 51 |'))
new = head[:idx + 1] + rows + head[idx + 1:] + tail + notes.split('\n') + coverage.split('\n')
open('C:/Users/Student5/Projects/LAKV_runs/claims_table_v5.md', 'w', encoding='utf-8').write('\n'.join(new))
# verify rows 1-51 byte-identical
a = [l for l in V4 if l.startswith('| ') and l.split('|')[1].strip().isdigit() and int(l.split('|')[1]) <= 51]
b = [l for l in new if l.startswith('| ') and l.split('|')[1].strip().isdigit() and int(l.split('|')[1]) <= 51]
print('rows 1-51 identical:', a == b, len(a), len(b)); print('rows total:', sum(1 for l in new if l.startswith('| ') and l.split('|')[1].strip().isdigit()))
