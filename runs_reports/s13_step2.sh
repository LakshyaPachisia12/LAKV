source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
cd $MD
C="--model Qwen/Qwen2.5-7B-Instruct --dataset hotpotqa --profile_path $QPROF"
log "STEP 2 start; free $(free_gb) GB"
# identity: re-run A_nopass on questions 0-99 and compare to the saved run
python run.py --mode experiment $C --n_samples 100 --configs A_nopass --output_dir results/v13_s2_id > $OUT/logs/v13_s2_id.log 2>&1
SAVED=$(ls results/matched_nopass_lm/run_*/experiment_results.json | tail -n 1)
python -I -X utf8 $L/v13_ident.py "results/v13_s2_id/run_*/experiment_results.json" "$SAVED" A_nopass 100 > $OUT/s4/v13_s2_ident.txt 2>&1
rc=$?; cat $OUT/s4/v13_s2_ident.txt >> $L/overnight13_log.txt
if [ $rc -ne 0 ]; then log "STEP 2 GATE FAIL (first 100 answers not identical), skipped"; prog "STEP 2 | FAIL identity gate | skipped"; exit 0; fi
P=$(pool_size 0.115 100); log "STEP 2 LM pool size = floor(($(free_gb)-14)/0.115) cap 100 = $P"
grp(){ # name, configs...
  g=$1; shift; t0=$(date +%T)
  python run.py --mode experiment $C --resume_dir results/v13_n300 --n_samples 300 --length_matched_pool_size $P --donor_pool_dir $POOLS/p13_s2 --configs "$@" > $OUT/logs/v13_n300_$g.log 2>&1
  e=$?; F=results/v13_n300/experiment_results.json
  log "STEP 2 group $g exit=$e ($t0-$(date +%T))"
  python -I -X utf8 $L/v13_n300.py $F > $OUT/s4/v13_n300_after_$g.txt 2>&1; cat $OUT/s4/v13_n300_after_$g.txt >> $L/overnight13_log.txt
  prog "STEP 2 group $g | exit $e | $t0-$(date +%T)"
}
grp g1_real_dropped A_nopass A_nopass_audit_dropped
grp g2_lm A_nopass_audit_length_matched
PGB=$(du -sk $POOLS/p13_s2 2>/dev/null | awk '{printf "%.1f", $1/1048576}'); log "STEP 2 pool ${P} donors = ${PGB} GB"
python scripts/check_matched_donors.py results/v13_n300/experiment_results.json > $OUT/s4/v13_n300_checker.txt 2>&1; log "STEP 2 checker exit=$?"; tail -n 12 $OUT/s4/v13_n300_checker.txt >> $L/overnight13_log.txt
rm -rf $POOLS/p13_s2; log "STEP 2 pool deleted, free $(free_gb) GB"
grp g3_pad A_nopass_audit_real_pad10 A_nopass_audit_real_pad10_maskzero
grp g4_fill A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero
python -I -X utf8 $L/v13_n300.py results/v13_n300/experiment_results.json 100 > $OUT/s4/v13_n300_first100.txt 2>&1; log "STEP 2 first-100 subset (check vs saved n=100):"; cat $OUT/s4/v13_n300_first100.txt >> $L/overnight13_log.txt
tar czf $OUT/s4_v13_n300.tgz results/v13_n300 results/v13_s2_id 2>/dev/null; log "STEP 2 archived sendback/s4_v13_n300.tgz"; prog "STEP 2 done"
echo DONE2
