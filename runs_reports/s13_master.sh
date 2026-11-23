# waits for step 1, then runs steps 2-5 sequentially; GPU cap checked between steps
L=/c/Users/Student5/Projects/LAKV_runs
until grep -q DONE1 $L/sendback/logs/s13_step1.out; do sleep 60; done
for s in 2 3 4 5; do
  bash $L/s13_step$s.sh > $L/sendback/logs/s13_step$s.out 2>&1
done
echo ALLDONE > $L/sendback/logs/s13_master.done
