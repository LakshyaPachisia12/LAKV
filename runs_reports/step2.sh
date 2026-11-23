source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python scripts/recursive_poc_check.py --n 5 --channels kv kv_audit_length_matched kv_audit_shift_control --length_matched_pool_size 20 --donor_pool_dir $POOLS/fanin_probe --output_dir results/fanin_probe > $OUT/logs/fanin_probe.log 2>&1
echo "STEP 2 | fan-in probe exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress4.txt
touch /c/Users/Student5/Projects/LAKV_runs/step2.done
