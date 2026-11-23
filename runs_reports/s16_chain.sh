cd /c/Users/Student5/Projects/LAKV_runs
until grep -q "STEP 3 done, archived" overnight16_log.txt; do sleep 60; done
bash s16_step4.sh > sendback/logs/s16_step4.out 2>&1
bash s16_step5.sh > sendback/logs/s16_step5.out 2>&1
echo "$(date '+%F %T') chain 4,5 finished" >> overnight16_log.txt; touch sendback/logs/s16_chain.done
