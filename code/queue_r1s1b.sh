#!/bin/bash
# LOCAL-FT R1 Step 1b driver (PREREG_R1S1 sec. 14, frozen 9ba83ed; implementation STEP1B_IMPL_2026-11-16.md sec. 16). One chain:
#   bash queue_r1s1b.sh step1b   tests, edit1b, editcheck1b, greedy q5e for ATpar, ATperp, ATx2, A2, A2T, A2R, verdict1b
#                                -> results/r1s1/verdict_step1b.json
# Guards, in order: results/r1s1/chain1.done (else exit 2); results/r1s1/verdict.json "step1b_triggered": true (else exit 6); owner approval
# file results/r1s1/APPROVED_step1b (absent -> exit 4); prereg_r1s1b_code.json FROZEN + r1s1b_lock.py check (code sha256 + locked blocks +
# the frozen R1S1/D3b/D3 locks) (else exit 5).
# After a reboot run the same command again: finished steps (done/<step>.done) are skipped; a step in flight is charged min(timeout, now - start).
# Every step runs under: flock gpu.lock flock cpu.lock timeout --signal=KILL <s> (the two short CPU steps edit1b / verdict1b too, so the GPU
# chain never waits behind the cpucompute.lock queue). Cap rule: a step starts only if CAP - used >= 1.2 x its estimate; else STOP exit 42.
# Hard timeout = min(step timeout, CAP - used). Seconds are logged even when a step fails or is killed. The driver never signals other processes.
# Exit codes: 0 chain done | 1 step failed (nonzero rc, e.g. r1s1b_run exception 1 or precondition 3) or killed externally before its timeout |
#   2 usage / chain1 not done | 4 no approval file | 5 code-hash / lock mismatch | 6 step1b not triggered | 42 STOP (cap) |
#   43 step killed by its hard timeout (rc 124/137 and elapsed >= timeout - 2 s; includes a timeout shortened to the remaining cap)
# Test hooks (CPU tests only): R1S1B_OUT, R1S1B_CAP, R1S1B_LOCKS, R1S1B_PREREG, R1S1B_PY, R1S1B_DRY=1 (no locks, no approval/lock checks;
#   each step runs `bash $R1S1B_DRY_CMD <step> <out>`), R1S1B_DRY_TIMEOUT, R1S1B_LIST=1 (print the steps, exit 0).
set -u
CHAIN=${1:-}
R=/home/user/research/lines/LOCAL-FT
PY=${R1S1B_PY:-/home/user/flyproj/.venv/bin/python}
OUT=${R1S1B_OUT:-$R/results/r1s1}
LOCKS=${R1S1B_LOCKS:-/home/user/flyproj/.orchestra}
PREREG=${R1S1B_PREREG:-$R/prereg_r1s1b_code.json}
CAP=${R1S1B_CAP:-10800}
DRY=${R1S1B_DRY:-0}
case "$CHAIN" in step1b) ;; *) echo "usage: queue_r1s1b.sh step1b"; exit 2 ;; esac

# step table: name estimate_s timeout_s args (TESTS = unit tests; anything else = r1s1b_run.py args). Estimates (prereg_r1s1b_code.json
# budget): R1S1 measured greedy adapter arms 790-949 s -> 1,100 (prereg sec. 14); editcheck 224 s -> 300; tests 75 s (+ test_r1s1b) -> 180.
steps_step1b() {
  echo "tests_step1b 180 600 TESTS"
  echo "edit1b 120 900 edit1b"
  echo "editcheck1b 300 1200 editcheck1b"
  for a in ATpar ATperp ATx2 A2 A2T A2R; do echo "${a}_q5greedy 1100 2400 eval --arm $a --part q5greedy"; done
  echo "verdict1b 120 600 verdict1b"
}

if [ "${R1S1B_LIST:-0}" = 1 ]; then steps_$CHAIN | awk '{a=$4; for(i=5;i<=NF;i++) a=a" "$i; print $1"|"$2"|"$3"|"a}'; exit 0; fi
mkdir -p "$OUT/done"; cd $R/scripts || exit 1
LOG=$OUT/launch.log; USED=$OUT/${CHAIN}_used.log; INFL=$OUT/${CHAIN}.inflight
log() { echo "$(date '+%F %T') [$CHAIN] $*" >> "$LOG"; }
if [ ! -e "$OUT/chain1.done" ]; then log "refused: $CHAIN needs chain1.done"; echo "$CHAIN needs chain1.done"; exit 2; fi
if ! grep -q '"step1b_triggered": true' "$OUT/verdict.json" 2>/dev/null; then
  log "refused: step1b not triggered (verdict.json step1b_triggered is not true)"; echo "step1b not triggered"; exit 6; fi
if [ "$DRY" != 1 ]; then
  [ -e "$OUT/APPROVED_$CHAIN" ] || { log "no owner approval file $OUT/APPROVED_$CHAIN"; echo "no approval file $OUT/APPROVED_$CHAIN"; exit 4; }
  grep -q '"status": "FROZEN' "$PREREG" || { log "refused: prereg_r1s1b_code.json status not FROZEN"; echo "prereg_r1s1b_code not FROZEN"; exit 5; }
  $PY -I $R/scripts/r1s1b_lock.py check "$PREREG" >> "$LOG" 2>&1 || { log "refused: lockcheck1b failed (code hash / locked blocks / R1S1 lock)"; echo "lockcheck failed"; exit 5; }
fi
touch "$USED"
used_s() { awk '{s+=$2} END{print s+0}' "$USED"; }

if [ -f "$INFL" ]; then
  read -r iname ist ito < "$INFL"; now=$(date +%s); ch=$((now - ist)); [ $ch -gt $ito ] && ch=$ito; [ $ch -lt 0 ] && ch=0
  echo "$iname $ch RECOVERED" >> "$USED"; log "recovered in-flight step $iname charged ${ch}s"; rm -f "$INFL"
fi
run_step() {
  local name=$1 to=$2; shift 2
  rm -f "$OUT/.start"
  local inner="s=\$(date +%s); echo \$s > $OUT/.start; echo \"$name \$s $to\" > $INFL; echo \"\$(date '+%F %T') [$CHAIN] $name HOLDING locks pid=\$\$ load=\$(cut -d' ' -f1-3 /proc/loadavg)\" >> $LOG; exec $* < /dev/null >> $OUT/stdout.log 2>&1"
  if [ "$DRY" = 1 ]; then
    timeout --signal=KILL "$to" bash -c "$inner" < /dev/null; local rc=$?
  else
    flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL "$to" bash -c "$inner" < /dev/null; local rc=$?
  fi
  local end=$(date +%s) st; st=$(cat "$OUT/.start" 2>/dev/null || echo "$end")
  STEP_ELAPSED=$((end - st))
  echo "$name $STEP_ELAPSED $rc" >> "$USED"; rm -f "$INFL"
  log "step $name rc=$rc seconds=$STEP_ELAPSED used=$(used_s)/$CAP"
  return $rc
}

PSHA=$(sha256sum "$PREREG" 2>/dev/null | cut -c1-64)
log "driver pid=$$ cap=$CAP used=$(used_s) git=$(git rev-parse --short HEAD 2>/dev/null) dry=$DRY prereg_r1s1b_sha256=$PSHA"
while read -r name est to args; do
  [ -f "$OUT/done/$name.done" ] && continue
  used=$(used_s); left=$((CAP - used)); need=$(( (est * 12 + 9) / 10 ))
  if [ $left -lt $need ]; then
    log "STOP before $name: used=$used cap=$CAP left=$left < 1.2*est=$need"; echo "STOP cap before $name: used=$used"; exit 42
  fi
  [ "$DRY" = 1 ] && [ -n "${R1S1B_DRY_TIMEOUT:-}" ] && to=$R1S1B_DRY_TIMEOUT
  [ $to -gt $left ] && to=$left
  if [ "$DRY" = 1 ]; then cmd="bash $R1S1B_DRY_CMD $name $OUT"
  elif [ "$args" = TESTS ]; then cmd="$PY -m unittest test_r1s1b test_r1s1 test_d3c test_d3b test_d3 test_ft"
  else cmd="$PY r1s1b_run.py --out $OUT $args"; fi
  STEP_ELAPSED=0
  run_step "$name" "$to" $cmd; rc=$?
  case $rc in
    0) date '+%F %T' > "$OUT/done/$name.done" ;;
    124|137)
      if [ $STEP_ELAPSED -ge $((to - 2)) ]; then log "step $name KILLED by hard timeout ${to}s (rc $rc)"; echo "step $name killed by timeout"; exit 43; fi
      log "step $name killed externally after ${STEP_ELAPSED}s < timeout ${to}s (rc $rc: OOM killer or manual kill)"; echo "step $name killed externally"; exit 1 ;;
    *) log "step $name FAILED rc=$rc"; echo "step $name failed rc=$rc"; exit 1 ;;
  esac
done < <(steps_$CHAIN)
date '+%F %T' > "$OUT/$CHAIN.done"
log "chain finished OK used=$(used_s)/$CAP"
exit 0
