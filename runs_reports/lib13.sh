source /c/Users/Student5/Projects/LAKV_runs/env.sh
L=/c/Users/Student5/Projects/LAKV_runs
log(){ echo "$(date '+%F %T') $*" >> $L/overnight13_log.txt; }
prog(){ echo "$*" >> $L/progress13.txt; }
free_gb(){ df -BG /c | awk 'NR==2{gsub("G","",$4);print $4}'; }
pool_size(){ python -c "print(min($2,int(($(free_gb)-14)/$1)))"; }   # GB_per_donor cap
MPROF=/c/Users/Student5/Projects/LAKV/profiles/run_20260907_121313/mistral-7b-instruct-v0_3_hotpotqa.json
Q3PROF=/c/Users/Student5/Projects/LAKV/profiles/run_20260909_141104/qwen3-8b_hotpotqa.json
QPROF=profiles/qwen_gsm8k.json

# lm_cell NAME MODEL DATASET PROFILE REF_JSON GB_PER_DONOR [CAP]
# 20-q identity check of A_nopass vs saved run, then A_nopass_audit_length_matched n=100, checker, table, archive, delete pool.
lm_cell(){
  local NAME=$1 MODEL=$2 DS=$3 PROF=$4 REF=$5 GBPD=$6 CAP=${7:-64}
  cd $MD
  local ARGS="--model $MODEL --dataset $DS --profile_path $PROF"
  local t0=$(date +%T)
  log "CELL $NAME start: identity check (A_nopass n=20)"
  python run.py --mode experiment $ARGS --n_samples 20 --configs A_nopass --output_dir results/v13_${NAME}_id > $OUT/logs/v13_${NAME}_id.log 2>&1
  python -I -X utf8 $L/v13_ident.py "results/v13_${NAME}_id/run_*/experiment_results.json" "$REF" A_nopass 20 > $OUT/s4/v13_${NAME}_ident.txt 2>&1
  local rc=$?; cat $OUT/s4/v13_${NAME}_ident.txt >> $L/overnight13_log.txt
  if [ $rc -ne 0 ]; then log "CELL $NAME GATE FAIL (identity), skipped"; prog "CELL $NAME | FAIL identity gate | skipped"; return 1; fi
  local P=$(pool_size $GBPD $CAP)
  log "CELL $NAME pool size = floor(($(free_gb)-14)/$GBPD) cap $CAP = $P"
  local t1=$(date +%T)
  python run.py --mode experiment $ARGS --n_samples 100 --configs A_nopass_audit_length_matched --length_matched_pool_size $P --donor_pool_dir $POOLS/p13_$NAME --output_dir results/v13_$NAME > $OUT/logs/v13_$NAME.log 2>&1
  local rc2=$?; local t2=$(date +%T)
  local R="$(latest results/v13_$NAME)/experiment_results.json"
  local PGB=$(du -sk $POOLS/p13_$NAME 2>/dev/null | awk '{printf "%.1f", $1/1048576}')
  log "CELL $NAME run exit=$rc2 pool=${P} donors, ${PGB} GB on disk ($t1-$t2)"
  python scripts/check_matched_donors.py $R > $OUT/s4/v13_${NAME}_checker.txt 2>&1; local crc=$?
  log "CELL $NAME checker exit=$crc"; tail -n 12 $OUT/s4/v13_${NAME}_checker.txt >> $L/overnight13_log.txt
  python -I -X utf8 $OUT/paired.py "results/v13_$NAME/run_*/experiment_results.json" A_nopass_audit_length_matched "$REF" A_nopass A_nopass_audit_dropped > $OUT/s4/v13_${NAME}_table.txt 2>&1
  python -I -X utf8 $OUT/summ.py "results/v13_$NAME/run_*/experiment_results.json" >> $OUT/s4/v13_${NAME}_table.txt 2>&1
  log "CELL $NAME TABLE (real vs LM, dropped vs LM; pairs exclude skipped):"; cat $OUT/s4/v13_${NAME}_table.txt >> $L/overnight13_log.txt
  tar czf $OUT/s4_v13_$NAME.tgz results/v13_$NAME results/v13_${NAME}_id 2>/dev/null
  rm -rf $POOLS/p13_$NAME
  log "CELL $NAME archived sendback/s4_v13_$NAME.tgz, pool deleted, free $(free_gb) GB"
  prog "CELL $NAME | run exit=$rc2 checker exit=$crc | pool $P | $t0-$(date +%T)"
}
# restart helpers: rd OUTDIR -> resume the newest unfinished run dir, else start fresh; run_done OUTDIR -> a finished run exists
rd(){ d=$(ls -dt $1/run_* 2>/dev/null | head -n 1); if [ -n "$d" ] && [ ! -f $d/experiment_results.json ]; then echo "--resume_dir $d"; else echo "--output_dir $1"; fi; }
run_done(){ d=$(ls -dt $1/run_* 2>/dev/null | head -n 1); [ -n "$d" ] && [ -f $d/experiment_results.json ]; }
