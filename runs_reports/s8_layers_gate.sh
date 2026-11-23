source /c/Users/Student5/Projects/LAKV_runs/env.sh
LOGP=/c/Users/Student5/Projects/LAKV_runs/progress8.txt
until grep -q "STEP 3 | all fanin arms finished" $LOGP; do sleep 30; done
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 20 --output_dir results/s8_regress --configs A_nopass > $OUT/logs/s8_regress.log 2>&1
python scripts/check_regression_vs_baseline.py "$(latest results/s8_regress)/experiment_results.json" /c/Users/Student5/Projects/LAKV/results/run_20261011_122408/experiment_results.json --config A_nopass > $OUT/s3/s8_regress_check.txt 2>&1
echo "STEP 4 | regress A_nopass n=20 check_exit=$? | start $st end $(date +%T)" >> $LOGP
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 5 --output_dir results/s8_layers_sanity --configs A_nopass_layers_first3 A_nopass_layers_mid3 A_nopass_layers_last3 > $OUT/logs/s8_layers_sanity.log 2>&1
echo "STEP 4 | layers sanity n=5 exit=$? | start $st end $(date +%T)" >> $LOGP
