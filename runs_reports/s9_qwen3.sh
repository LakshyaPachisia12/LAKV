source /c/Users/Student5/Projects/LAKV_runs/env.sh
LOGP=/c/Users/Student5/Projects/LAKV_runs/progress9.txt
until grep -q "STEP 2 | region n=100 qwen exit" $LOGP; do sleep 30; done
cd /c/Users/Student5/Projects/LAKV_wt/matched-donor
Q3="--model Qwen/Qwen3-8B --dataset hotpotqa --profile_path /c/Users/Student5/Projects/LAKV/profiles/run_20260909_141104/qwen3-8b_hotpotqa.json"
st=$(date +%T)
python run.py --mode experiment $Q3 --n_samples 20 --output_dir results/v9_q3_gate --configs A A_nopass > $OUT/logs/v9_q3_gate.log 2>&1
echo "STEP 3 | qwen3 gate run (A, A_nopass n=20) exit=$? | start $st end $(date +%T)" >> $LOGP
python scripts/check_regression_vs_baseline.py "$(latest results/v9_q3_gate)/experiment_results.json" /c/Users/Student5/Projects/LAKV/results/run_20261011_221317/experiment_results.json --config A > $OUT/s3/v9_q3_gate_check.txt 2>&1
rc=$?
echo "STEP 3 | qwen3 gate: A n=20 vs saved run_20261011_221317 check_exit=$rc" >> $LOGP
if [ $rc -ne 0 ]; then echo "STEP 3 | GATE FAIL - stopping step 3" >> $LOGP; fi
if [ $rc -eq 0 ] && [ -f /c/Users/Student5/Projects/LAKV_runs/q3_go.flag ]; then
  st=$(date +%T)
  python run.py --mode experiment $Q3 --configs A_nopass A_nopass_audit_dropped A_nopass_audit_real_pad10 A_nopass_audit_real_pad10_maskzero A_nopass_audit_real_fill15 A_nopass_audit_real_fill15_maskzero --n_samples 100 --output_dir results/v9_q3_mask > $OUT/logs/v9_q3_mask.log 2>&1
  echo "STEP 3 | qwen3 mask n=100 exit=$? | start $st end $(date +%T)" >> $LOGP
fi
