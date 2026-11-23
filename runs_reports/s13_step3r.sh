source /c/Users/Student5/Projects/LAKV_runs/lib13.sh
cd $MD
A="--model Qwen/Qwen3-8B --dataset 2wikimultihopqa --profile_path $Q3PROF"
RD=$(ls -d results/v13_s3/run_* | tail -n 1)
log "STEP 3 RESUME after reboot at 18:30 (A_nopass complete, dropped at q3); resume_dir=$RD pool dir reused; free $(free_gb) GB"; t0=$(date +%T)
python run.py --mode experiment $A --resume_dir $RD --n_samples 100 --length_matched_pool_size 46 --donor_pool_dir $POOLS/p13_s3 --configs A_nopass A_nopass_audit_dropped A_nopass_audit_length_matched A_nopass_audit_real_pad10 A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero > $OUT/logs/v13_s3_resume.log 2>&1
e=$?; PGB=$(du -sk $POOLS/p13_s3 2>/dev/null | awk '{printf "%.1f", $1/1048576}'); log "STEP 3 resumed run exit=$e pool=46 donors ${PGB} GB ($t0-$(date +%T))"
F="$RD/experiment_results.json"
python scripts/check_matched_donors.py $F > $OUT/s4/v13_s3_checker.txt 2>&1; log "STEP 3 checker exit=$?"; tail -n 12 $OUT/s4/v13_s3_checker.txt >> $L/overnight13_log.txt
python -I -X utf8 $L/v13_n300.py $F > $OUT/s4/v13_s3_table.txt 2>&1; cat $OUT/s4/v13_s3_table.txt >> $L/overnight13_log.txt
tar czf $OUT/s4_v13_s3.tgz results/v13_s3 results/v13_s3_gate 2>/dev/null; rm -rf $POOLS/p13_s3
log "STEP 3 archived, pool deleted, free $(free_gb) GB"; prog "STEP 3 done (resumed after reboot) | exit $e | pool 46 | $t0-$(date +%T)"; echo DONE3
