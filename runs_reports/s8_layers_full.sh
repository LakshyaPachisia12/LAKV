source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
st=$(date +%T)
python run.py --mode experiment $COMMON --n_samples 100 --output_dir results/s8_layers --configs A_nopass_layers_last3 A_nopass_layers_mid3 A_nopass_layers_first3 > $OUT/logs/s8_layers.log 2>&1
echo "STEP 4 | layers n=100 exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress8.txt
