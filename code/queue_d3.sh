#!/bin/bash
# LOCAL-FT D3 driver: resumable chains, one cumulative seconds counter each (cap 10,800 s).
#   bash queue_d3.sh chain1   tests, split, self-distillation shards, Arm A train, base evals
#   bash queue_d3.sh chain2   tests, (chain-1 leftovers), plan B, Arm B train, 4M evals of A and B, d1ref, q1 curve, verdict, ship (only on PASS), optional 1M extras
#   bash queue_d3.sh chain3   seed 2 (pre-registered, conditional): only if verdict.json says seed2_triggered; own approval file
# Guards, in order: owner approval file results/d3/APPROVED_<chain> (absent -> exit 4); prereg_d3.json status FROZEN and d3_lock.py check
# (locked blocks + code sha256) (else exit 5); chain 2/3 need chain-1 outputs (exit 2); chain 3 needs seed2_triggered (exit 6).
# After a reboot just run the same chain again: finished steps (done/<step>.done) are skipped; a step that was in flight when the machine
# went down is charged min(its timeout, now - start) seconds (".inflight" file). Training also saves state every 100 steps.
# GPU steps: flock gpu.lock flock cpu.lock timeout --signal=KILL <s>; CPU-only steps: flock cpucompute.lock timeout --signal=KILL <s>.
# Unit tests run first, inside the GPU+CPU locks. Cap rule: a step starts only if CAP - used >= 1.2 x its estimate; else STOP exit 42
# (required step) or skip (optional step). Hard timeout = min(step timeout, CAP - used). Seconds are logged even when a step fails or is killed.
# Exit codes: 0 chain done | 1 step failed (nonzero rc, or killed externally before its timeout) | 2 usage / chain precondition |
#   4 no approval file | 5 not FROZEN or lockcheck failed | 6 chain3 not triggered | 42 STOP (cap) | 43 step killed by its hard timeout
#   (rc 124 or 137 with elapsed >= timeout - 2 s). Never kill by pattern; by PID only.
# Test hooks (CPU tests only): D3_OUT, D3_CAP, D3_LOCKS, D3_PREREG, D3_PY, D3_DRY=1 (no locks, no approval/FROZEN/lock checks; each step runs
#   `bash $D3_DRY_CMD <step> <out>`), D3_DRY_TIMEOUT (override every timeout, dry only), D3_LIST=1 (print the chain's steps, exit 0).
set -u
CHAIN=${1:-}
R=/home/user/research/lines/LOCAL-FT
PY=${D3_PY:-/home/user/flyproj/.venv/bin/python}
OUT=${D3_OUT:-$R/results/d3}
LOCKS=${D3_LOCKS:-/home/user/flyproj/.orchestra}
PREREG=${D3_PREREG:-$R/prereg_d3.json}
CAP=${D3_CAP:-10800}
DRY=${D3_DRY:-0}
case "$CHAIN" in chain1|chain2|chain3) ;; *) echo "usage: queue_d3.sh chain1|chain2|chain3"; exit 2 ;; esac

# step table: name kind(gpu|cpu) estimate_s timeout_s req|opt d3_run-args (TESTS = unit tests)
# estimates are measured (PREREG_D3 section 9): q5 per decoding per 200 prompts base 405 s, adapter <= 654 s; train 2.05 s/step
# (slower D1 arm; A plan 329/327/654 steps per segment); gates (q1+alpaca+5 MC) 125-130 s uncontended; base generation 2.03 s/prompt at bs 25.
steps_chain1() {
  echo "tests_chain1 gpu 60 300 req TESTS"
  echo "split cpu 180 900 req split"
  for k in 0 1 2 3 4 5 6 7 8 9; do echo "sdgen$k gpu 560 1200 req sdgen --shard $k"; done
  echo "trainA_1M gpu 750 1500 req train --arm A --until 1M"
  echo "trainA_2M gpu 750 1500 req train --arm A --until 2M"
  echo "trainA_4M gpu 1400 2700 req train --arm A --until 4M"
  echo "base_q5rp gpu 480 1200 req eval --model base --part q5rp"
  echo "base_gates gpu 300 1800 req eval --model base --part gates"
  echo "base_q5greedy gpu 480 1200 req eval --model base --part q5greedy"
}
steps_chain2() {
  echo "tests_chain2 gpu 60 300 req TESTS"
  echo "trainA_1M gpu 750 1500 req train --arm A --until 1M"
  echo "trainA_2M gpu 750 1500 req train --arm A --until 2M"
  echo "trainA_4M gpu 1400 2700 req train --arm A --until 4M"
  echo "base_q5rp gpu 480 1200 req eval --model base --part q5rp"
  echo "base_gates gpu 300 1800 req eval --model base --part gates"
  echo "base_q5greedy gpu 480 1200 req eval --model base --part q5greedy"
  echo "planb cpu 120 600 req planb"
  echo "trainB_1M gpu 750 1500 req train --arm B --until 1M"
  echo "trainB_2M gpu 750 1500 req train --arm B --until 2M"
  echo "trainB_4M gpu 1400 2700 req train --arm B --until 4M"
  echo "A_4M_q5rp gpu 720 1500 req eval --model A --ckpt 4M --part q5rp"
  echo "B_4M_q5rp gpu 720 1500 req eval --model B --ckpt 4M --part q5rp"
  echo "A_4M_gates gpu 300 1800 req eval --model A --ckpt 4M --part gates"
  echo "B_4M_gates gpu 300 1800 req eval --model B --ckpt 4M --part gates"
  echo "A_4M_q5greedy gpu 720 1500 req eval --model A --ckpt 4M --part q5greedy"
  echo "B_4M_q5greedy gpu 720 1500 req eval --model B --ckpt 4M --part q5greedy"
  echo "d1ref_4M_q5rp gpu 720 1500 req eval --model d1ref --ckpt 4M --part q5rp"
  echo "A_2M_q1 gpu 120 900 req eval --model A --ckpt 2M --part q1"
  echo "B_2M_q1 gpu 120 900 req eval --model B --ckpt 2M --part q1"
  echo "A_1M_q1 gpu 120 900 req eval --model A --ckpt 1M --part q1"
  echo "B_1M_q1 gpu 120 900 req eval --model B --ckpt 1M --part q1"
  echo "verdict cpu 60 300 req verdict"
  echo "ship gpu 400 1200 req ship"
  echo "A_1M_gates gpu 300 1800 opt eval --model A --ckpt 1M --part gates"
  echo "B_1M_gates gpu 300 1800 opt eval --model B --ckpt 1M --part gates"
  echo "A_1M_q5rp gpu 720 1500 opt eval --model A --ckpt 1M --part q5rp"
  echo "B_1M_q5rp gpu 720 1500 opt eval --model B --ckpt 1M --part q5rp"
  echo "A_1M_q5greedy gpu 720 1500 opt eval --model A --ckpt 1M --part q5greedy"
  echo "B_1M_q5greedy gpu 720 1500 opt eval --model B --ckpt 1M --part q5greedy"
  echo "verdict_final cpu 60 300 opt verdict"
}
steps_chain3() {
  echo "tests_chain3 gpu 60 300 req TESTS"
  echo "plans2 cpu 240 900 req --seed2 plans2"
  echo "trainA2_1M gpu 750 1500 req --seed2 train --arm A --until 1M"
  echo "trainA2_2M gpu 750 1500 req --seed2 train --arm A --until 2M"
  echo "trainA2_4M gpu 1400 2700 req --seed2 train --arm A --until 4M"
  echo "trainB2_1M gpu 750 1500 req --seed2 train --arm B --until 1M"
  echo "trainB2_2M gpu 750 1500 req --seed2 train --arm B --until 2M"
  echo "trainB2_4M gpu 1400 2700 req --seed2 train --arm B --until 4M"
  echo "A2_4M_q5rp gpu 720 1500 req --seed2 eval --model A --ckpt 4M --part q5rp"
  echo "B2_4M_q5rp gpu 720 1500 req --seed2 eval --model B --ckpt 4M --part q5rp"
  echo "A2_4M_q1 gpu 120 900 req --seed2 eval --model A --ckpt 4M --part q1"
  echo "B2_4M_q1 gpu 120 900 req --seed2 eval --model B --ckpt 4M --part q1"
  echo "verdict2 cpu 60 300 req --seed2 verdict2"
}

if [ "${D3_LIST:-0}" = 1 ]; then steps_$CHAIN | awk '{a=$6; for(i=7;i<=NF;i++) a=a" "$i; print $1"|"$2"|"$3"|"$4"|"$5"|"a}'; exit 0; fi
mkdir -p "$OUT/done"; cd $R/scripts || exit 1
LOG=$OUT/launch.log; USED=$OUT/${CHAIN}_used.log; INFL=$OUT/${CHAIN}.inflight
log() { echo "$(date '+%F %T') [$CHAIN] $*" >> "$LOG"; }
if [ "$DRY" != 1 ]; then
  [ -e "$OUT/APPROVED_$CHAIN" ] || { log "no owner approval file $OUT/APPROVED_$CHAIN"; echo "no approval file $OUT/APPROVED_$CHAIN"; exit 4; }
  grep -q '"status": "FROZEN' "$PREREG" || { log "refused: prereg_d3.json status not FROZEN"; echo "prereg not FROZEN"; exit 5; }
  $PY -I $R/scripts/d3_lock.py check "$PREREG" >> "$LOG" 2>&1 || { log "refused: lockcheck failed (locked blocks or code changed since the freeze)"; echo "lockcheck failed"; exit 5; }
fi
touch "$USED"
used_s() { awk '{s+=$2} END{print s+0}' "$USED"; }

# recovery: a step that was running when the driver died is charged min(timeout, now - start)
if [ -f "$INFL" ]; then
  read -r iname ist ito < "$INFL"; now=$(date +%s); ch=$((now - ist)); [ $ch -gt $ito ] && ch=$ito; [ $ch -lt 0 ] && ch=0
  echo "$iname $ch RECOVERED" >> "$USED"; log "recovered in-flight step $iname charged ${ch}s"; rm -f "$INFL"
fi
if [ "$CHAIN" != chain1 ] && { [ ! -f "$OUT/sd/sd.done" ] || [ ! -f "$OUT/split.json" ]; }; then
  log "$CHAIN precondition: sd/sd.done or split.json missing (run chain1 first)"; echo "chain1 inputs missing"; exit 2
fi
if [ "$CHAIN" = chain3 ] && ! grep -q '"seed2_triggered": true' "$OUT/verdict.json" 2>/dev/null; then
  log "chain3 refused: verdict.json does not say seed2_triggered"; echo "chain3 not triggered"; exit 6
fi

# run_step NAME KIND TIMEOUT CMD...  -> returns the step rc; always appends "NAME seconds rc" to the chain's used log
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

skip_reason() {   # prints a reason if the step must be skipped (besides its done marker)
  case "$1" in
    sdgen*) [ -f "$OUT/sd/sd.done" ] && echo "self-distillation already complete" ;;
    ship) grep -q '"deliverable_verdict": "PASS"' "$OUT/verdict.json" 2>/dev/null || echo "deliverable not PASS" ;;
  esac
}

PSHA=$(sha256sum "$PREREG" 2>/dev/null | cut -c1-64)
log "driver pid=$$ cap=$CAP used=$(used_s) git=$(git rev-parse --short HEAD 2>/dev/null) dry=$DRY prereg_sha256=$PSHA"
while read -r name kind est to req args; do
  [ -f "$OUT/done/$name.done" ] && continue
  r=$(skip_reason "$name"); if [ -n "$r" ]; then log "skip $name: $r"; continue; fi
  used=$(used_s); left=$((CAP - used)); need=$(( (est * 12 + 9) / 10 ))
  if [ $left -lt $need ]; then
    if [ "$req" = opt ]; then log "skip optional $name: left=$left < 1.2*est=$need"; continue; fi
    log "STOP before $name: used=$used cap=$CAP left=$left < 1.2*est=$need"; echo "STOP cap before $name: used=$used"; exit 42
  fi
  [ "$DRY" = 1 ] && [ -n "${D3_DRY_TIMEOUT:-}" ] && to=$D3_DRY_TIMEOUT
  [ $to -gt $left ] && to=$left
  if [ "$DRY" = 1 ]; then cmd="bash $D3_DRY_CMD $name $OUT"
  elif [ "$args" = TESTS ]; then cmd="$PY -m unittest test_d3 test_ft"
  else cmd="$PY d3_run.py --out $OUT $args"; fi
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
