#!/bin/bash
# D1 real run, resumable. Each GPU step holds gpu.lock then cpu.lock for <= 58 min (DEV_RULES 8/11/13): d1_run.py soft-stops (rc 4) at the
# first checkpoint boundary after 2100 s, then this driver re-queues for the locks. Hard cap per step: timeout --signal=KILL 3500 (inside the locks,
# so lock-wait time is not counted). After a reboot just run this script again: finished steps are skipped. Kill by PID only.
set -u
R=/home/user/research/lines/LOCAL-FT
PY=/home/user/flyproj/.venv/bin/python
OUT=$R/results/d1
LOCKS=/home/user/flyproj/.orchestra
mkdir -p $OUT; cd $R
echo "$(date '+%F %T') driver pid=$$ git=$(git rev-parse --short HEAD)" >> $OUT/launch.log
for i in 1 2 3 4 5 6 7 8; do
  echo "$(date '+%F %T') step $i waiting for locks, load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $OUT/launch.log
  flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL 3500 bash -c "echo \"\$(date '+%F %T') step $i HOLDING locks pid=\$\$ load=\$(cut -d' ' -f1-3 /proc/loadavg)\" >> $OUT/launch.log; exec $PY scripts/d1_run.py --out $OUT --device cuda --stop_after_s 2100 --micro_tokens 1024 >> $OUT/stdout.log 2>&1"
  rc=$?
  echo "$(date '+%F %T') step $i rc=$rc load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $OUT/launch.log
  [ $rc -eq 4 ] && continue
  [ $rc -eq 137 ] && continue   # hard-killed at the cap: resumable
  break
done
[ $rc -eq 0 ] || exit $rc
flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL 3000 bash -c "$PY scripts/d1_score.py $OUT $OUT/score.json > $OUT/score.log 2>&1 && $PY scripts/d1_ship.py $OUT $OUT/score.json $OUT/model_best > $OUT/ship.log 2>&1"
echo "$(date '+%F %T') driver finished rc=$?" >> $OUT/launch.log
