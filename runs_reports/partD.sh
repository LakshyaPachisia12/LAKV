source /c/Users/Student5/Projects/LAKV_runs/env.sh
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
P=/c/Users/Student5/Projects/LAKV/profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json
st=$(date +%T)
python run.py --mode experiment --model mistralai/Mistral-7B-Instruct-v0.3 --dataset hotpotqa --profile_path $P --configs A A_audit_length_matched --n_samples 100 --length_matched_pool_size 64 --donor_pool_dir $POOLS/lm_mistral --output_dir results/mistral_lm > /c/Users/Student5/Projects/LAKV_runs/sendback/logs/md_mistral_lm.log 2>&1
echo "PART D | mistral LM run exit=$? | start $st end $(date +%T)" >> /c/Users/Student5/Projects/LAKV_runs/progress2.txt
touch /c/Users/Student5/Projects/LAKV_runs/partD.done
