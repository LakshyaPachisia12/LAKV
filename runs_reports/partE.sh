source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd $NC
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 100 --output_dir results/necessity_gold --hide_seed 0 --configs A_hidegold1 A_hidegold1_audit_dropped A_hidegold2 A_hidegold2_audit_dropped > $OUT/logs/nc_gold.log 2>&1
echo "PART E | gold run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress2.txt
python scripts/check_hide_run.py $(latest results/necessity_gold)/experiment_results.json --expect_seed 0 > $OUT/s3/nc_gold_check.txt 2>&1; echo "PART E | check exit=$?" >> /c/Users/Student5/Projects/LAKV_runs/progress2.txt
touch /c/Users/Student5/Projects/LAKV_runs/partE.done
