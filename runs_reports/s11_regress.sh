source /c/Users/Student5/Projects/LAKV_runs/env.sh
mkdir -p $OUT/logs $OUT/s4
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
BASE=/c/Users/Student5/Projects/LAKV/results/run_20261011_122408/experiment_results.json
python run.py --mode experiment $COMMON --n_samples 20 --output_dir results/v11_regress --configs A_nopass A_nopass_audit_dropped > $OUT/logs/v11_regress.log 2>&1
echo "run exit=$?"
for c in A_nopass A_nopass_audit_dropped; do
  python scripts/check_regression_vs_baseline.py "$(latest results/v11_regress)/experiment_results.json" $BASE --config $c > $OUT/s4/v11_regress_check_$c.txt 2>&1
  echo "check $c exit=$?"
done
echo DONE
