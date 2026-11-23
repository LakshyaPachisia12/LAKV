# relaunch the chain if no log under sendback/logs was written for 10 minutes (crash or reboot-then-restart), until s13_master.done exists
L=/c/Users/Student5/Projects/LAKV_runs
while [ ! -f $L/sendback/logs/s13_master.done ]; do
  sleep 120
  if ! find $L/sendback/logs -type f -mmin -10 | grep -q . ; then
    echo "$(date '+%F %T') WATCHDOG: no log activity for 10 min, relaunching s13_resume.sh" >> $L/overnight13_log.txt
    echo "WATCHDOG relaunch $(date +%T)" >> $L/progress13.txt
    nohup bash $L/s13_resume.sh > $L/sendback/logs/s13_resume.out 2>&1 &
    sleep 600
  fi
done
