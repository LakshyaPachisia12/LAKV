source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python scripts/recursive_poc_check.py --n 100 --channels kv kv_audit_dropped kv_audit_length_matched kv_audit_shift_control --length_matched_pool_size 100 --donor_pool_dir $POOLS/fanin_lm --output_dir results/fanin_lm > $OUT/logs/fanin_lm_full.log 2>&1
echo "STEP 4 | fan-in full run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress4.txt
touch /c/Users/Student5/Projects/LAKV_runs/step4.done
