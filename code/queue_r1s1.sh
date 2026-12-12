#!/bin/bash
# LOCAL-FT R1 Step 1 driver (DRAFT): rank-one down_proj edits on the SFT model with loops (D3 Arm A) vs matched random edits, K10, base.
# Three chains, each with its own cumulative seconds counter (cap 10,800 s):
#   bash queue_r1s1.sh chain1   tests, split, editthink, lpfit, editcheck, greedy q5e for base/A/AT/AL/ART/ARL/K10, verdict
#   bash queue_r1s1.sh chain2   tests, KT greedy (required, Fable fix 4), gates AT/AL/ART/ARL, rp q5e base/A/AT/AL/K10, tfexit, verdict;
#                               opt: KT gates (skipped if KT greedy absent), rp ART/ARL, verdict
#   bash queue_r1s1.sh chain3   required-if-positive (Fable fix 5): runs only if results/r1s1/verdict.json says "chain3_required": true
#                               (C1 or C2 greedy ARM-BETTER), else exit 6; tests, greedy q5e for ART2-4 / ARL2-4, verdict
# Guards, in order: chain2/chain3 need results/r1s1/chain1.done (else exit 2); owner approval file results/r1s1/APPROVED_<chain> (absent ->
# exit 4); prereg_r1s1.json status FROZEN and r1s1_lock.py check (locked blocks + code sha256 + frozen D3b/D3 locks) (else exit 5).
# After a reboot run the same chain again: finished steps (done/<step>.done) are skipped; a step in flight is charged min(timeout, now - start).
# GPU steps: flock gpu.lock flock cpu.lock timeout --signal=KILL <s>; CPU-only steps: flock cpucompute.lock timeout --signal=KILL <s>.
# Unit tests run first, inside the GPU+CPU locks. Cap rule: a step starts only if CAP - used >= 1.2 x its estimate; else STOP exit 42
# (required step) or skip (optional step). Hard timeout = min(step timeout, CAP - used). Seconds are logged even when a step fails or is killed.
# Exit codes: 0 chain done | 1 step failed (nonzero rc, e.g. r1s1_run exception 1 or precondition 3) or killed externally before its timeout |
#   2 usage / prerequisite chain not done | 4 no approval file | 5 not FROZEN or lockcheck failed | 6 chain3 not triggered | 42 STOP (cap) |
#   43 step killed by its hard timeout (rc 124/137 and elapsed >= timeout - 2 s; this includes a timeout shortened to the remaining cap)
# Test hooks (CPU tests only): R1S1_OUT, R1S1_CAP, R1S1_LOCKS, R1S1_PREREG, R1S1_PY, R1S1_DRY=1 (no locks, no approval/FROZEN/lock checks;
#   each step runs `bash $R1S1_DRY_CMD <step> <out>`), R1S1_DRY_TIMEOUT, R1S1_LIST=1 (print the chain's steps, exit 0).
set -u
CHAIN=${1:-}
R=/home/user/research/lines/LOCAL-FT
PY=${R1S1_PY:-/home/user/flyproj/.venv/bin/python}
OUT=${R1S1_OUT:-$R/results/r1s1}
LOCKS=${R1S1_LOCKS:-/home/user/flyproj/.orchestra}
PREREG=${R1S1_PREREG:-$R/prereg_r1s1.json}
CAP=${R1S1_CAP:-10800}
DRY=${R1S1_DRY:-0}
case "$CHAIN" in chain1|chain2|chain3) ;; *) echo "usage: queue_r1s1.sh chain1|chain2|chain3"; exit 2 ;; esac

# step table: name kind(gpu|cpu) estimate_s timeout_s req|opt args (TESTS = unit tests; anything else = r1s1_run.py args).
# Estimates (PREREG_R1S1 sec. 9, prereg budget.estimates_s) from the D3b logs x about 1.2 at n = 400: base q5 307-316 s / 200 -> 760;
# adapter q5 353-462 s / 200 -> 1,100; gates incl. q1 117-120 -> 200; tests 75 -> 150 (five suites); lpfit (Step 0 dev 105 s TF + 48 PDHG
# solves) -> 900; editcheck (3 x one 25-prompt rp batch + 2 sha256 passes per edit) -> 300; tfexit (Step 0 tf 99 s for 4 models) -> 400.
steps_chain1() {
  echo "tests_chain1 gpu 150 600 req TESTS"
  echo "split cpu 120 900 req split"
  echo "editthink cpu 120 900 req editthink"
  echo "lpfit gpu 900 2400 req lpfit"
  echo "editcheck gpu 300 1200 req editcheck"
  echo "base_q5greedy gpu 760 1800 req eval --arm base --part q5greedy"
  echo "A_q5greedy gpu 1100 2400 req eval --arm A --part q5greedy"
  echo "AT_q5greedy gpu 1100 2400 req eval --arm AT --part q5greedy"
  echo "AL_q5greedy gpu 1100 2400 req eval --arm AL --part q5greedy"
  echo "ART_q5greedy gpu 1100 2400 req eval --arm ART --part q5greedy"
  echo "ARL_q5greedy gpu 1100 2400 req eval --arm ARL --part q5greedy"
  echo "K10_q5greedy gpu 1100 2400 req eval --arm K10 --part q5greedy"
  echo "verdict1 cpu 120 600 req verdict"
}
steps_chain2() {
  echo "tests_chain2 gpu 150 600 req TESTS"
  echo "KT_q5greedy gpu 1100 2400 req eval --arm KT --part q5greedy"
  echo "AT_gates gpu 200 1800 req eval --arm AT --part gates"
  echo "AL_gates gpu 200 1800 req eval --arm AL --part gates"
  echo "ART_gates gpu 200 1800 req eval --arm ART --part gates"
  echo "ARL_gates gpu 200 1800 req eval --arm ARL --part gates"
  echo "base_q5rp gpu 760 1800 req eval --arm base --part q5rp"
  echo "A_q5rp gpu 1100 2400 req eval --arm A --part q5rp"
  echo "AT_q5rp gpu 1100 2400 req eval --arm AT --part q5rp"
  echo "AL_q5rp gpu 1100 2400 req eval --arm AL --part q5rp"
  echo "K10_q5rp gpu 1100 2400 req eval --arm K10 --part q5rp"
  echo "tfexit gpu 400 1500 req tfexit"
  echo "verdict2 cpu 120 600 req verdict"
  echo "KT_gates gpu 200 1800 opt eval --arm KT --part gates"
  echo "ART_q5rp gpu 1100 2400 opt eval --arm ART --part q5rp"
  echo "ARL_q5rp gpu 1100 2400 opt eval --arm ARL --part q5rp"
  echo "verdict2_final cpu 120 600 opt verdict"
}
steps_chain3() {
  echo "tests_chain3 gpu 150 600 req TESTS"
  for a in ART2 ART3 ART4 ARL2 ARL3 ARL4; do echo "${a}_q5greedy gpu 1100 2400 req eval --arm $a --part q5greedy"; done
  echo "verdict3 cpu 120 600 req verdict"
}

if [ "${R1S1_LIST:-0}" = 1 ]; then steps_$CHAIN | awk '{a=$6; for(i=7;i<=NF;i++) a=a" "$i; print $1"|"$2"|"$3"|"$4"|"$5"|"a}'; exit 0; fi
mkdir -p "$OUT/done"; cd $R/scripts || exit 1
LOG=$OUT/launch.log; USED=$OUT/${CHAIN}_used.log; INFL=$OUT/${CHAIN}.inflight
log() { echo "$(date '+%F %T') [$CHAIN] $*" >> "$LOG"; }
if [ "$CHAIN" != chain1 ] && [ ! -e "$OUT/chain1.done" ]; then log "refused: $CHAIN needs chain1.done"; echo "$CHAIN needs chain1.done"; exit 2; fi
if [ "$CHAIN" = chain3 ] && ! grep -q '"chain3_required": true' "$OUT/verdict.json" 2>/dev/null; then
  log "refused: chain3 not triggered (verdict.json chain3_required is not true)"; echo "chain3 not triggered"; exit 6; fi
if [ "$DRY" != 1 ]; then
  [ -e "$OUT/APPROVED_$CHAIN" ] || { log "no owner approval file $OUT/APPROVED_$CHAIN"; echo "no approval file $OUT/APPROVED_$CHAIN"; exit 4; }
  grep -q '"status": "FROZEN' "$PREREG" || { log "refused: prereg_r1s1.json status not FROZEN"; echo "prereg not FROZEN"; exit 5; }
  $PY -I $R/scripts/r1s1_lock.py check "$PREREG" >> "$LOG" 2>&1 || { log "refused: lockcheck failed"; echo "lockcheck failed"; exit 5; }
fi
touch "$USED"
used_s() { awk '{s+=$2} END{print s+0}' "$USED"; }

if [ -f "$INFL" ]; then
  read -r iname ist ito < "$INFL"; now=$(date +%s); ch=$((now - ist)); [ $ch -gt $ito ] && ch=$ito; [ $ch -lt 0 ] && ch=0
  echo "$iname $ch RECOVERED" >> "$USED"; log "recovered in-flight step $iname charged ${ch}s"; rm -f "$INFL"
fi
run_step() {
  local name=$1 kind=$2 to=$3; shift 3
  rm -f "$OUT/.start"
  local inner="s=\$(date +%s); echo \$s > $OUT/.start; echo \"$name \$s $to\" > $INFL; echo \"\$(date '+%F %T') [$CHAIN] $name HOLDING locks pid=\$\$ load=\$(cut -d' ' -f1-3 /proc/loadavg)\" >> $LOG; exec $* < /dev/null >> $OUT/stdout.log 2>&1"
  if [ "$DRY" = 1 ]; then
    timeout --signal=KILL "$to" bash -c "$inner" < /dev/null; local rc=$?
  elif [ "$kind" = gpu ]; then
    flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL "$to" bash -c "$inner" < /dev/null; local rc=$?
  else
    flock $LOCKS/cpucompute.lock timeout --signal=KILL "$to" bash -c "$inner" < /dev/null; local rc=$?
  fi
  local end=$(date +%s) st; st=$(cat "$OUT/.start" 2>/dev/null || echo "$end")
  STEP_ELAPSED=$((end - st))
  echo "$name $STEP_ELAPSED $rc" >> "$USED"; rm -f "$INFL"
  log "step $name rc=$rc seconds=$STEP_ELAPSED used=$(used_s)/$CAP"
  return $rc
}

PSHA=$(sha256sum "$PREREG" 2>/dev/null | cut -c1-64)
log "driver pid=$$ cap=$CAP used=$(used_s) git=$(git rev-parse --short HEAD 2>/dev/null) dry=$DRY prereg_sha256=$PSHA"
skip_reason() {    # should-fix: KT gates only when KT greedy exists
  case "$1" in KT_gates) [ -e "$OUT/eval/KT_4M/q5_greedy.json" ] || echo "KT greedy absent" ;; esac
}
while read -r name kind est to req args; do
  [ -f "$OUT/done/$name.done" ] && continue
  r=$(skip_reason "$name"); if [ -n "$r" ]; then log "skip $name: $r"; continue; fi
  used=$(used_s); left=$((CAP - used)); need=$(( (est * 12 + 9) / 10 ))
  if [ $left -lt $need ]; then
    if [ "$req" = opt ]; then log "skip optional $name: left=$left < 1.2*est=$need"; continue; fi
    log "STOP before $name: used=$used cap=$CAP left=$left < 1.2*est=$need"; echo "STOP cap before $name: used=$used"; exit 42
  fi
  [ "$DRY" = 1 ] && [ -n "${R1S1_DRY_TIMEOUT:-}" ] && to=$R1S1_DRY_TIMEOUT
  [ $to -gt $left ] && to=$left
  if [ "$DRY" = 1 ]; then cmd="bash $R1S1_DRY_CMD $name $OUT"
  elif [ "$args" = TESTS ]; then cmd="$PY -m unittest test_r1s1 test_d3c test_d3b test_d3 test_ft"
  else cmd="$PY r1s1_run.py --out $OUT $args"; fi
  STEP_ELAPSED=0
  run_step "$name" "$kind" "$to" $cmd; rc=$?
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
