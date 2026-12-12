#!/bin/bash
# D1b (DEVIATIONS D2) driver, resumable: after a reboot just run it again; finished steps (results/d1b/<step>.done) are skipped.
# Each step is its own `flock gpu.lock flock cpu.lock timeout --signal=KILL <s>`; unit tests run first inside the locks.
# Cumulative cap CAP=10800 s (3 h) over ALL steps (incl. killed ones, from results/d1b/used.log, seconds measured INSIDE the locks):
# before each step we start only if CAP - used >= LONGEST (longest step hard-timeout, 1500 s), else STOP: exit 42.
# Exit codes: 0 all done, 42 STOP (cap), 1 exception / step failed or killed (seconds still logged). Never kill the driver by pattern; by PID only.
# Test hooks (CPU tests only): D1B_OUT, D1B_CAP, D1B_DRY=1 (no locks; each gen step runs `bash $D1B_DRY_CMD STEP OUT`; tests/verdict steps run `true`), D1B_PY.
set -u
R=/home/user/research/lines/LOCAL-FT
PY=${D1B_PY:-/home/user/flyproj/.venv/bin/python}
OUT=${D1B_OUT:-$R/results/d1b}
LOCKS=/home/user/flyproj/.orchestra
CAP=${D1B_CAP:-10800}
LONGEST=1500
STEPS="base lr0.0001_4M lr0.0001_1M lr0.0001_0.5M lr0.0004_1M lr0.0004_0.5M lr0.0004_4M"
mkdir -p "$OUT"; cd $R/scripts || exit 1
LOG=$OUT/launch.log; USED=$OUT/used.log; touch "$USED"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
used_s() { awk '{s+=$2} END{print s+0}' "$USED"; }

# run_step NAME TIMEOUT_S CMD...   -> returns the step rc; always appends "NAME seconds rc" to used.log
run_step() {
  local name=$1 to=$2; shift 2
  rm -f "$OUT/.start"
  local inner="date +%s > $OUT/.start; echo \"\$(date '+%F %T') $name HOLDING locks pid=\$\$ load=\$(cut -d' ' -f1-3 /proc/loadavg)\" >> $LOG; exec $* >> $OUT/stdout.log 2>&1"
  if [ "${D1B_DRY:-0}" = 1 ]; then
    timeout --signal=KILL "$to" bash -c "$inner" ; local rc=$?
  else
    flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL "$to" bash -c "$inner"; local rc=$?
  fi
  local end=$(date +%s) st; st=$(cat "$OUT/.start" 2>/dev/null || echo "$end")
  echo "$name $((end - st)) $rc" >> "$USED"
  log "step $name rc=$rc seconds=$((end - st)) used=$(used_s)/$CAP"
  return $rc
}
# before_step NAME: cap check, exit 42 if not enough budget left for the longest step
before_step() {
  local used; used=$(used_s)
  if [ $((CAP - used)) -lt $LONGEST ]; then log "STOP before $1: used=$used cap=$CAP left=$((CAP - used)) < longest=$LONGEST"; echo "STOP cap: used=$used"; exit 42; fi
}

log "driver pid=$$ cap=$CAP used=$(used_s) git=$(git rev-parse --short HEAD 2>/dev/null)"
if [ ! -f "$OUT/tests.done" ]; then
  before_step tests
  if [ "${D1B_DRY:-0}" = 1 ]; then run_step tests 300 true; else run_step tests 300 $PY -m unittest test_d1b test_ft; fi; rc=$?
  [ $rc -eq 0 ] || { log "tests failed rc=$rc"; exit 1; }
  date > "$OUT/tests.done"
fi
for s in $STEPS; do
  attempts=0
  while [ ! -f "$OUT/$s.done" ]; do
    attempts=$((attempts + 1)); [ $attempts -le 3 ] || { log "step $s not done after 3 attempts"; exit 1; }
    before_step "$s"
    if [ "${D1B_DRY:-0}" = 1 ]; then cmd="bash $D1B_DRY_CMD $s $OUT"; else cmd="$PY d1b_eval.py gen --step $s --budget_s 1400"; fi
    to=1500; [ "$s" = base ] && to=1300
    run_step "$s" $to $cmd
    rc=$?
    case $rc in 0) ;; 5) log "step $s internal budget stop (rc 5), will retry if cap allows" ;; *) log "step $s FAILED/KILLED rc=$rc"; exit 1 ;; esac
  done
done
before_step verdict
if [ "${D1B_DRY:-0}" = 1 ]; then run_step verdict 300 true; else run_step verdict 300 $PY d1b_eval.py verdict; fi; rc=$?
[ $rc -eq 0 ] || { log "verdict failed rc=$rc"; exit 1; }
log "driver finished OK used=$(used_s)"
