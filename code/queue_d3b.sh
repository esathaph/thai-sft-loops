#!/bin/bash
# LOCAL-FT D3b driver: resumable chains, one cumulative seconds counter each (cap 10,800 s). K10 (lambda 1.0) first (Fable fix 1).
#   bash queue_d3b.sh chain1   tests, split3b (q5b+q5c), envcheck, base/A_4M rp q5b, memprobe, K10 train, K10 evals, klbase, verdict,
#                              q5c replicate (only if K10 is PASS-POINT), verdict, klgen, verdict, human page build (only if PENDING-HUMAN)
#   bash queue_d3b.sh chain2   tests, chain-1 leftovers, K05 trigger (exit 6 unless verdict says k05_triggered), K05 train + evals, verdict,
#                              q5c replicate (only if needed), verdict, ship (PASS only)
#   bash queue_d3b.sh ship     needs human/human_result.json or verdict deliverable PASS (secondary route, or chain 2 declined): tests, verdict, ship
# Guards, in order: owner approval file results/d3b/APPROVED_<chain> (absent -> exit 4); prereg_d3b.json status FROZEN and d3b_lock.py check
# (locked blocks + code sha256 + the frozen D3 lock) (else exit 5); chain 2 needs split.json (exit 2); ship needs human_result.json or PASS (exit 2).
# After a reboot run the same chain again: finished steps (done/<step>.done) are skipped; a step in flight when the machine went down is
# charged min(its timeout, now - start) seconds (".inflight" file). Training also saves state every 100 steps.
# GPU steps: flock gpu.lock flock cpu.lock timeout --signal=KILL <s>; CPU-only steps: flock cpucompute.lock timeout --signal=KILL <s>.
# Unit tests run first, inside the GPU+CPU locks. Cap rule: a step starts only if CAP - used >= 1.2 x its estimate; else STOP exit 42
# (required step) or skip (optional step). Hard timeout = min(step timeout, CAP - used). Seconds are logged even when a step fails or is killed.
# Pre-authorised retry (Fable fix 4): a train step that exits 6 (OOM at chunk 256, marker written) is re-run ONCE (it resumes at chunk 128);
# the retry obeys the cap rule; a second exit 6 or any other failure -> exit 1.
# Conditional steps (skipped unless verdict.json says so): base_q5c* need "rep_need_base": true; <cell>_q5c need "rep_need_<cell>": true.
# Exit codes: 0 chain done | 1 step failed (nonzero rc incl. memprobe 5, or killed externally before its timeout) | 2 usage / precondition |
#   4 no approval file | 5 not FROZEN or lockcheck failed | 6 chain2 not triggered | 42 STOP (cap) | 43 step killed by its hard timeout
#   (rc 124 or 137 with elapsed >= timeout - 2 s). Never kill by pattern; by PID only.
# Test hooks (CPU tests only): D3B_OUT, D3B_CAP, D3B_LOCKS, D3B_PREREG, D3B_PY, D3B_DRY=1 (no locks, no approval/FROZEN/lock checks; each step
#   runs `bash $D3B_DRY_CMD <step> <out>`), D3B_DRY_TIMEOUT (override every timeout, dry only), D3B_LIST=1 (print the chain's steps, exit 0).
set -u
CHAIN=${1:-}
R=/home/user/research/lines/LOCAL-FT
PY=${D3B_PY:-/home/user/flyproj/.venv/bin/python}
OUT=${D3B_OUT:-$R/results/d3b}
LOCKS=${D3B_LOCKS:-/home/user/flyproj/.orchestra}
PREREG=${D3B_PREREG:-$R/prereg_d3b.json}
CAP=${D3B_CAP:-10800}
DRY=${D3B_DRY:-0}
case "$CHAIN" in chain1|chain2|ship) ;; *) echo "usage: queue_d3b.sh chain1|chain2|ship"; exit 2 ;; esac

# step table: name kind(gpu|cpu) estimate_s timeout_s req|opt args (TESTS = unit tests, TRIGGER = K05 trigger check, HUMAN = page build,
# anything else = d3b_run.py args). Estimates (PREREG_D3b section 10): train 2.5 s/step conservative (D3 measured 1.32-1.69 x 1.45 for the
# extra no-grad base forward); q5 per decoding per 200 prompts base <= 480, adapter <= 720 (D3 measured 342 / 520-866); gates 300 (D3 129);
# klbase = two forwards over the q1 rows (D3 q1 51 s) -> 240; klgen = two forwards over 200 own outputs -> 180; envcheck one 25-prompt
# batch -> 150; memprobe up to two attempts of 2 steps + loads -> 300.
steps_chain1_req() {
  echo "split3b cpu 120 600 req split3b"
  echo "envcheck gpu 150 900 req eval --model base --part envcheck"
  echo "base_q5rp gpu 480 1200 req eval --model base --part q5rp"
  echo "A_4M_q5rp gpu 720 1500 req eval --model A --ckpt 4M --part q5rp"
  echo "memprobe gpu 300 900 req memprobe"
  echo "trainK10_1M gpu 850 1800 req train --arm K10 --until 1M"
  echo "trainK10_2M gpu 850 1800 req train --arm K10 --until 2M"
  echo "trainK10_4M gpu 1700 2700 req train --arm K10 --until 4M"
  echo "K10_4M_q5rp gpu 720 1500 req eval --model K10 --ckpt 4M --part q5rp"
  echo "K10_4M_gates gpu 300 1800 req eval --model K10 --ckpt 4M --part gates"
  echo "A_4M_klbase gpu 240 900 req eval --model A --ckpt 4M --part klbase"
  echo "K10_4M_klbase gpu 240 900 req eval --model K10 --ckpt 4M --part klbase"
  echo "K10_1M_q1 gpu 120 900 req eval --model K10 --ckpt 1M --part q1"
  echo "K10_2M_q1 gpu 120 900 req eval --model K10 --ckpt 2M --part q1"
  echo "verdict1a cpu 60 300 req verdict"
  echo "base_q5c gpu 480 1200 req eval --model base --part q5c"
  echo "K10_4M_q5c gpu 720 1500 req eval --model K10 --ckpt 4M --part q5c"
  echo "verdict1b cpu 60 300 req verdict"
  echo "A_4M_klgen gpu 180 900 req eval --model A --ckpt 4M --part klgen"
  echo "K10_4M_klgen gpu 180 900 req eval --model K10 --ckpt 4M --part klgen"
  echo "verdict1 cpu 60 300 req verdict"
  echo "human_build cpu 60 300 req HUMAN"
}
steps_chain1() {
  echo "tests_chain1 gpu 90 400 req TESTS"
  steps_chain1_req
  echo "base_q5greedy gpu 480 1200 opt eval --model base --part q5greedy"
  echo "A_4M_q5greedy gpu 720 1500 opt eval --model A --ckpt 4M --part q5greedy"
  echo "K10_4M_q5greedy gpu 720 1500 opt eval --model K10 --ckpt 4M --part q5greedy"
  echo "verdict1_final cpu 60 300 opt verdict"
}
steps_chain2() {
  echo "tests_chain2 gpu 90 400 req TESTS"
  steps_chain1_req
  echo "k05_trigger cpu 5 60 req TRIGGER"
  echo "trainK05_1M gpu 850 1800 req train --arm K05 --until 1M"
  echo "trainK05_2M gpu 850 1800 req train --arm K05 --until 2M"
  echo "trainK05_4M gpu 1700 2700 req train --arm K05 --until 4M"
  echo "K05_4M_q5rp gpu 720 1500 req eval --model K05 --ckpt 4M --part q5rp"
  echo "K05_4M_gates gpu 300 1800 req eval --model K05 --ckpt 4M --part gates"
  echo "K05_4M_klbase gpu 240 900 req eval --model K05 --ckpt 4M --part klbase"
  echo "K05_4M_klgen gpu 180 900 req eval --model K05 --ckpt 4M --part klgen"
  echo "K05_1M_q1 gpu 120 900 req eval --model K05 --ckpt 1M --part q1"
  echo "K05_2M_q1 gpu 120 900 req eval --model K05 --ckpt 2M --part q1"
  echo "verdict2a cpu 60 300 req verdict"
  echo "base_q5c_k05 gpu 480 1200 req eval --model base --part q5c"
  echo "K05_4M_q5c gpu 720 1500 req eval --model K05 --ckpt 4M --part q5c"
  echo "verdict2 cpu 60 300 req verdict"
  echo "ship2 gpu 400 1200 req ship"
  echo "base_q5greedy gpu 480 1200 opt eval --model base --part q5greedy"
  echo "A_4M_q5greedy gpu 720 1500 opt eval --model A --ckpt 4M --part q5greedy"
  echo "K10_4M_q5greedy gpu 720 1500 opt eval --model K10 --ckpt 4M --part q5greedy"
  echo "K05_4M_q5greedy gpu 720 1500 opt eval --model K05 --ckpt 4M --part q5greedy"
  echo "verdict2_final cpu 60 300 opt verdict"
}
steps_ship() {
  echo "tests_ship gpu 90 400 req TESTS"
  echo "verdict_ship cpu 60 300 req verdict"
  echo "ship_final gpu 400 1200 req ship"
}

if [ "${D3B_LIST:-0}" = 1 ]; then steps_$CHAIN | awk '{a=$6; for(i=7;i<=NF;i++) a=a" "$i; print $1"|"$2"|"$3"|"$4"|"$5"|"a}'; exit 0; fi
mkdir -p "$OUT/done"; cd $R/scripts || exit 1
LOG=$OUT/launch.log; USED=$OUT/${CHAIN}_used.log; INFL=$OUT/${CHAIN}.inflight
log() { echo "$(date '+%F %T') [$CHAIN] $*" >> "$LOG"; }
if [ "$DRY" != 1 ]; then
  [ -e "$OUT/APPROVED_$CHAIN" ] || { log "no owner approval file $OUT/APPROVED_$CHAIN"; echo "no approval file $OUT/APPROVED_$CHAIN"; exit 4; }
  grep -q '"status": "FROZEN' "$PREREG" || { log "refused: prereg_d3b.json status not FROZEN"; echo "prereg not FROZEN"; exit 5; }
  $PY -I $R/scripts/d3b_lock.py check "$PREREG" >> "$LOG" 2>&1 || { log "refused: lockcheck failed (locked blocks, code or the D3 lock changed)"; echo "lockcheck failed"; exit 5; }
fi
touch "$USED"
used_s() { awk '{s+=$2} END{print s+0}' "$USED"; }

if [ -f "$INFL" ]; then
  read -r iname ist ito < "$INFL"; now=$(date +%s); ch=$((now - ist)); [ $ch -gt $ito ] && ch=$ito; [ $ch -lt 0 ] && ch=0
  echo "$iname $ch RECOVERED" >> "$USED"; log "recovered in-flight step $iname charged ${ch}s"; rm -f "$INFL"
fi
if [ "$CHAIN" = chain2 ] && [ ! -f "$OUT/split.json" ]; then
  log "chain2 precondition: split.json missing (run chain1 first)"; echo "chain1 inputs missing"; exit 2
fi
if [ "$CHAIN" = ship ] && [ ! -f "$OUT/human/human_result.json" ] && ! grep -q '"deliverable_verdict": "PASS"' "$OUT/verdict.json" 2>/dev/null; then
  log "ship chain precondition: neither human/human_result.json nor a deliverable PASS in verdict.json"; echo "nothing to ship"; exit 2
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

skip_reason() {
  case "$1" in
    ship*) grep -q '"deliverable_verdict": "PASS"' "$OUT/verdict.json" 2>/dev/null || echo "deliverable not PASS" ;;
    base_q5c*) grep -q '"rep_need_base": true' "$OUT/verdict.json" 2>/dev/null || echo "no base q5c replicate needed" ;;
    K10_4M_q5c|K05_4M_q5c) grep -q "\"rep_need_${1%_q5c}\": true" "$OUT/verdict.json" 2>/dev/null || echo "no q5c replicate needed for ${1%_q5c}" ;;
  esac
}

PSHA=$(sha256sum "$PREREG" 2>/dev/null | cut -c1-64)
log "driver pid=$$ cap=$CAP used=$(used_s) git=$(git rev-parse --short HEAD 2>/dev/null) dry=$DRY prereg_sha256=$PSHA"
while read -r name kind est to req args; do
  [ -f "$OUT/done/$name.done" ] && continue
  r=$(skip_reason "$name"); if [ -n "$r" ]; then log "skip $name: $r"; continue; fi
  if [ "$args" = TRIGGER ]; then   # no seconds charged: a grep, not a step
    if grep -q '"k05_triggered": true' "$OUT/verdict.json" 2>/dev/null; then date '+%F %T' > "$OUT/done/$name.done"; log "K05 triggered (K10 4M is a deliverable-grade PASS)"; continue; fi
    log "chain2 refused: verdict.json does not say k05_triggered (K10 not a deliverable-grade PASS, or verdict missing)"; echo "chain2 not triggered"; exit 6
  fi
  attempt=1; to0=$to
  while :; do
    to=$to0
    used=$(used_s); left=$((CAP - used)); need=$(( (est * 12 + 9) / 10 ))
    if [ $left -lt $need ]; then
      if [ "$req" = opt ]; then log "skip optional $name: left=$left < 1.2*est=$need"; continue 2; fi
      log "STOP before $name: used=$used cap=$CAP left=$left < 1.2*est=$need"; echo "STOP cap before $name: used=$used"; exit 42
    fi
    [ "$DRY" = 1 ] && [ -n "${D3B_DRY_TIMEOUT:-}" ] && to=$D3B_DRY_TIMEOUT
    [ $to -gt $left ] && to=$left
    if [ "$DRY" = 1 ]; then cmd="bash $D3B_DRY_CMD $name $OUT"
    elif [ "$args" = TESTS ]; then cmd="$PY -m unittest test_d3b test_d3 test_ft"
    elif [ "$args" = HUMAN ]; then cmd="$PY d3b_human.py --out $OUT build"
    else cmd="$PY d3b_run.py --out $OUT $args"; fi
    STEP_ELAPSED=0
    run_step "$name" "$kind" "$to" $cmd; rc=$?
    if [ $rc = 6 ] && [ $attempt = 1 ] && [[ "$name" == train* ]]; then
      log "step $name exit 6: training OOM at chunk 256; pre-authorised single resume at chunk 128"; attempt=2; continue
    fi
    break
  done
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
