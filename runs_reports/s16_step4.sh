source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
LOG16=$L/overnight16_log.txt; log(){ echo "$(date '+%F %T') $*" >> $LOG16; }
W=/c/Users/Student5/Projects/LAKV_wt/matched-donor/results
cd $MD
REF=$(ls $W/m7_mask/run_*/experiment_results.json | tail -n 1)
P=$(pool_size 0.715 64); log "STEP 4 pool size = floor(($(free_gb)-14)/0.715) cap 64 = $P (donors idx 300+)"; t0=$(date +%T)
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset hotpotqa --profile_path $MPROF --n_samples 300 --length_matched_pool_size $P --donor_pool_dir $POOLS/p16_s4 --configs A_nopass A_nopass_audit_dropped A_nopass_audit_length_matched $(rd results/v16_s4) > $OUT/logs/v16_s4.log 2>&1
e=$?; F=$(ls -t results/v16_s4/run_*/experiment_results.json | head -n 1)
log "STEP 4 run exit=$e ($t0-$(date +%T)) pool=$P $(du -sk $POOLS/p16_s4 2>/dev/null | awk '{printf "%.1f GB", $1/1048576}')"
{ for c in A_nopass A_nopass_audit_dropped; do python -I -X utf8 $L/v13_ident.py "$F" "$REF" $c 100; done
  python scripts/check_matched_donors.py $F | tail -n 12
  python -I -X utf8 $L/v13_n300.py $F; } > $OUT/s4/v16_s4_table.txt 2>&1
cat $OUT/s4/v16_s4_table.txt >> $LOG16
tar czf $OUT/s4_v16_s4.tgz results/v16_s4 2>/dev/null; rm -rf $POOLS/p16_s4; log "STEP 4 archived, pool deleted, free $(free_gb) GB"; echo "STEP 4 | exit $e | pool $P | $t0-$(date +%T)" >> $L/progress16.txt; echo DONE4
