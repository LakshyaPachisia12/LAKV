source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
P=/c/Users/Student5/Projects/LAKV/profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset 2wikimultihopqa --profile_path $P --n_samples 20 --output_dir results/v12_m_gate --configs A_nopass A_nopass_audit_dropped > $OUT/logs/v12_m_gate.log 2>&1
echo "run exit=$?"; echo DONE
