#!/bin/bash
# waits for run_step0.sh (PID in driver.pid) to end, then runs the post-hoc ctrl GPU step under the locks (Deviation D1)
cd /home/user/research/lines/LOCAL-FT/r1_step0
while kill -0 $(cat driver.pid) 2>/dev/null; do sleep 10; done
export PYTHONPATH=/home/user/research/lines/WSP-CPU/pylib HF_HUB_OFFLINE=1
O=/home/user/flyproj/.orchestra
[ -e cache/ctrl.done ] && exit 0
echo "$(date -Is) ctrl queued" >> run.log
flock $O/gpu.lock flock $O/cpu.lock bash -c 's=$(date +%s); timeout --signal=KILL 600 /home/user/flyproj/.venv/bin/python step0.py ctrl >> run.log 2>&1; rc=$?; echo "ctrl $(( $(date +%s)-s )) rc=$rc $(date -Is)" >> gpu_seconds.txt; [ $rc = 0 ] && touch cache/ctrl.done; exit $rc'
echo "$(date -Is) ctrl rc=$?" >> run.log
