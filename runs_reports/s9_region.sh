source /c/Users/Student5/Projects/LAKV_runs/env.sh
LOGP=/c/Users/Student5/Projects/LAKV_runs/progress9.txt
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 20 --output_dir results/v9_regress --configs A_nopass > $OUT/logs/v9_regress.log 2>&1
python scripts/check_regression_vs_baseline.py "$(latest results/v9_regress)/experiment_results.json" /c/Users/Student5/Projects/LAKV/results/run_20261011_122408/experiment_results.json --config A_nopass > $OUT/s3/v9_regress_check.txt 2>&1
echo "STEP 2 | regress A_nopass n=20 check_exit=$? | start $st end $(date +%T)" >> $LOGP
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 100 --output_dir results/v9_region --configs A_nopass_region_passages_only A_nopass_region_reasoning_only > $OUT/logs/v9_region.log 2>&1
echo "STEP 2 | region n=100 qwen exit=$? | start $st end $(date +%T)" >> $LOGP
