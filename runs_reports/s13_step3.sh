source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
cd $MD
A="--model Qwen/Qwen3-8B --dataset 2wikimultihopqa --profile_path $Q3PROF"
log "STEP 3 start (Qwen3-8B 2Wiki); free $(free_gb) GB"
python run.py --mode experiment $A --n_samples 20 --configs A_nopass A_nopass_audit_dropped --output_dir results/v13_s3_gate > $OUT/logs/v13_s3_gate.log 2>&1
python -I -X utf8 $L/v13_gate.py "results/v13_s3_gate/run_*/experiment_results.json" A_nopass 0.15 > $OUT/s4/v13_s3_gate.txt 2>&1; rc=$?
python -I -X utf8 $L/v13_gate.py "results/v13_s3_gate/run_*/experiment_results.json" A_nopass_audit_dropped 0.0 >> $OUT/s4/v13_s3_gate.txt 2>&1
cat $OUT/s4/v13_s3_gate.txt >> $L/overnight13_log.txt
if [ $rc -ne 0 ]; then log "STEP 3 GATE FAIL, skipped"; prog "STEP 3 | FAIL gate | skipped"; exit 0; fi
P=$(pool_size 0.80 64); log "STEP 3 pool size = floor(($(free_gb)-14)/0.80) cap 64 = $P"; t0=$(date +%T)
python run.py --mode experiment $A --n_samples 100 --length_matched_pool_size $P --donor_pool_dir $POOLS/p13_s3 --output_dir results/v13_s3 --configs A_nopass A_nopass_audit_dropped A_nopass_audit_length_matched A_nopass_audit_real_pad10 A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero > $OUT/logs/v13_s3.log 2>&1
e=$?; PGB=$(du -sk $POOLS/p13_s3 2>/dev/null | awk '{printf "%.1f", $1/1048576}'); log "STEP 3 run exit=$e pool=$P donors ${PGB} GB ($t0-$(date +%T))"
F="$(latest results/v13_s3)/experiment_results.json"
python scripts/check_matched_donors.py $F > $OUT/s4/v13_s3_checker.txt 2>&1; log "STEP 3 checker exit=$?"; tail -n 12 $OUT/s4/v13_s3_checker.txt >> $L/overnight13_log.txt
python -I -X utf8 $L/v13_n300.py $F > $OUT/s4/v13_s3_table.txt 2>&1; cat $OUT/s4/v13_s3_table.txt >> $L/overnight13_log.txt
tar czf $OUT/s4_v13_s3.tgz results/v13_s3 results/v13_s3_gate 2>/dev/null; rm -rf $POOLS/p13_s3
log "STEP 3 archived, pool deleted, free $(free_gb) GB"; prog "STEP 3 done | exit $e | pool $P | $t0-$(date +%T)"; echo DONE3
