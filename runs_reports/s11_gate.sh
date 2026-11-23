source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
python run.py --mode experiment --model Qwen/Qwen2.5-7B-Instruct --dataset 2wikimultihopqa --profile_path $PROFILE --n_samples 20 --output_dir results/v11_gate --configs A A_nopass A_nopass_audit_dropped > $OUT/logs/v11_gate.log 2>&1
echo "run exit=$?"; echo DONE
