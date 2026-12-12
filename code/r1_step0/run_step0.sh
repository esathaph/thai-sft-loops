#!/bin/bash
# EXPLORATORY R1 Step 0 driver. GPU steps: flock gpu.lock flock cpu.lock timeout --signal=KILL <s> (queues between D3c steps).
# Seconds held inside the locks are appended to gpu_seconds.txt; a step is skipped when cache/<step>.done exists; stops when > 3,600 GPU-s used.
cd /home/user/research/lines/LOCAL-FT/r1_step0
PY=/home/user/flyproj/.venv/bin/python
O=/home/user/flyproj/.orchestra
export PYTHONPATH=/home/user/research/lines/WSP-CPU/pylib HF_HUB_OFFLINE=1
used() { [ -e gpu_seconds.txt ] && awk '{s+=$2} END{print s+0}' gpu_seconds.txt || echo 0; }
for spec in "dev 1200" "act 600" "tf 900" "think 600"; do
  set -- $spec; st=$1; to=$2
  [ -e cache/$st.done ] && continue
  u=$(used); [ $(( u + to )) -gt 3900 ] && [ $st = think ] && { echo "$(date -Is) skip $st: budget (used $u)" >> run.log; continue; }
  [ $u -gt 3600 ] && { echo "$(date -Is) STOP budget used $u" >> run.log; exit 42; }
  echo "$(date -Is) $st queued" >> run.log
  flock $O/gpu.lock flock $O/cpu.lock bash -c 's=$(date +%s); timeout --signal=KILL '$to' '$PY' step0.py '$st' >> run.log 2>&1; rc=$?; echo "'$st' $(( $(date +%s)-s )) rc=$rc $(date -Is)" >> gpu_seconds.txt; [ $rc = 0 ] && touch cache/'$st'.done; exit $rc'
  rc=$?; echo "$(date -Is) $st rc=$rc" >> run.log
  [ $rc != 0 ] && exit $rc
done
echo "$(date -Is) all GPU steps done" >> run.log
