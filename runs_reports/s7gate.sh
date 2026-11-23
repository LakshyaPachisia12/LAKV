source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
P=/c/Users/Student5/Projects/LAKV/profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json
st=$(date +%T)
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset hotpotqa --profile_path $P --configs A --n_samples 20 --output_dir results/m7_gate > $OUT/logs/m7_gate.log 2>&1
echo "STEP 2 gate | A n=20 exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress7.txt
