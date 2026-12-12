#!/bin/bash
# LOCAL-FT S3 driver: S3a drift screen (chains a1, a2) and S3b drift-cancel / steering test (chains b1, b2). Adapted from queue_r1s1.sh
# (same guards, cap rule, resume and exit codes). Each chain has its own cumulative seconds counter (cap 10,800 s).
#   bash queue_s3.sh a1   tests, split, axis, base greedy + rp q5f, greedy q5f for screen adapters 1-12
#   bash queue_s3.sh a2   tests, greedy q5f for screen adapters 13-24, drift, verdict_a          (needs a1.done)
#   bash queue_s3.sh b1   only if verdict_a.json label PASS-PREDICTOR (else exit 6): tests, copypilot, dose (DEV, dev prompts), ADC greedy,
#                         adccheck, AST/AON/AFC/APC greedy, copy base/A0/ADC/AST/AON/AFC, q1 ADC/AST/AON/AFC, verdict_b;
#                         opt: rp A/ADC/AST, AL (R1S1 LP) greedy/copy/q1
#   bash queue_s3.sh b2   only if verdict_b.json "chain_b2_any": true (else exit 6): tests, 8 random directions at the norm of each
#                         triggered arm (RD1-8 for ADC, RS1-8 for AST; an untriggered set is skipped), verdict_b
# Guards, in order: a2 needs a1.done, b1 needs a2.done, b2 needs b1.done (else exit 2); trigger checks (b1, b2: exit 6); owner approval
# file results/s3/APPROVED_<chain> (absent -> exit 4); prereg_s3.json status FROZEN and s3_lock.py check (else exit 5).
# GPU steps: flock gpu.lock flock cpu.lock timeout --signal=KILL <s>; CPU-only steps: flock cpucompute.lock timeout --signal=KILL <s>.
# Exit codes: 0 chain done | 1 step failed or killed externally | 2 usage / prerequisite chain not done | 4 no approval file |
#   5 not FROZEN or lockcheck failed | 6 chain not triggered | 42 STOP (cap) | 43 step killed by its hard timeout
# Test hooks (CPU tests only): S3_OUT, S3_CAP, S3_LOCKS, S3_PREREG, S3_PY, S3_DRY=1 (no locks, no approval/FROZEN/lock checks; each step
#   runs `bash $S3_DRY_CMD <step> <out>`), S3_DRY_TIMEOUT, S3_LIST=1 (print the chain's steps, exit 0).
set -u
CHAIN=${1:-}
R=/home/user/research/lines/LOCAL-FT
PY=${S3_PY:-/home/user/flyproj/.venv/bin/python}
OUT=${S3_OUT:-$R/results/s3}
LOCKS=${S3_LOCKS:-/home/user/flyproj/.orchestra}
PREREG=${S3_PREREG:-$R/prereg_s3.json}
CAP=${S3_CAP:-10800}
DRY=${S3_DRY:-0}
DRYRUN_NOSKIP=${S3_DRY_NOSKIP:-}
case "$CHAIN" in a1|a2|b1|b2) ;; *) echo "usage: queue_s3.sh a1|a2|b1|b2"; exit 2 ;; esac

# step table: name kind(gpu|cpu) estimate_s timeout_s req|opt args (TESTS = unit tests; anything else = s3_run.py args).
# Estimates (PREREG_S3 sec. 9): measured D3b/R1S1 greedy adapter q5 449-454 s per 200 prompts (R1S1 887-888 s per 400) -> 540;
# base q5 307-316 s per 200 -> 380; axis (Step 0 dev+xfer TF 105 s for 2 x 400 texts; here ~1,700 texts, 1 model) -> 300; drift
# (Step 0 act 61 s for 4 models x 200 texts; here 25 models) -> 600; dose (2 base + 5 DEV dev gens of 50 prompts, 7 copy dev runs of
# 40 passages, 5 q1 runs, TF) -> 1,500; copypilot (3 x 30 base copies) -> 240; adccheck (TF of 2 x 200 texts x 3 models) -> 300;
# copy (200 passages, cap 512) -> 300; q1 (D3b 117-120 s incl. gates; q1 alone 44 s) -> 90.
SCREEN_A1="L1e4_0.25M L1e4_0.5M L1e4_1M L1e4_2M L1e4_4M L4e4_0.25M L4e4_0.5M L4e4_1M L4e4_2M L4e4_4M A_1M A_2M"
SCREEN_A2="A_4M B_1M B_2M B_4M K05_1M K05_2M K05_4M K10_1M K10_2M K10_4M A2_4M K2_4M"
steps_a1() {
  echo "tests_a1 gpu 200 600 req TESTS"
  echo "split cpu 120 900 req split"
  echo "axis gpu 300 1200 req axis"
  echo "base_q5greedy gpu 380 1500 req eval --arm base --part q5greedy"
  echo "base_q5rp gpu 380 1500 req eval --arm base --part q5rp"
  for t in $SCREEN_A1; do echo "${t}_q5greedy gpu 540 1500 req eval --arm $t --part q5greedy"; done
}
steps_a2() {
  echo "tests_a2 gpu 200 600 req TESTS"
  for t in $SCREEN_A2; do echo "${t}_q5greedy gpu 540 1500 req eval --arm $t --part q5greedy"; done
  echo "drift gpu 600 1800 req drift"
  echo "verdict_a cpu 120 900 req verdict_a"
}
steps_b1() {
  echo "tests_b1 gpu 200 600 req TESTS"
  echo "copypilot gpu 240 1200 req copypilot"
  echo "dose gpu 1500 2700 req dose"
  echo "ADC_q5greedy gpu 540 1500 req eval --arm ADC --part q5greedy"
  echo "adccheck gpu 300 1200 req adccheck"
  for a in AST AON AFC APC; do echo "${a}_q5greedy gpu 540 1500 req eval --arm $a --part q5greedy"; done
  for a in base A0 ADC AST AON AFC; do echo "${a}_copy gpu 300 1200 req eval --arm $a --part copy"; done
  for a in ADC AST AON AFC; do echo "${a}_q1 gpu 90 900 req eval --arm $a --part q1"; done
  echo "verdict_b1 cpu 120 900 req verdict_b"
  echo "A_4M_q5rp gpu 540 1500 opt eval --arm A_4M --part q5rp"
  for a in ADC AST; do echo "${a}_q5rp gpu 540 1500 opt eval --arm $a --part q5rp"; done
  echo "AL_q5greedy gpu 540 1500 opt eval --arm AL --part q5greedy"
  echo "AL_copy gpu 300 1200 opt eval --arm AL --part copy"
  echo "AL_q1 gpu 90 900 opt eval --arm AL --part q1"
  echo "verdict_b1_final cpu 120 900 opt verdict_b"
}
steps_b2() {
  echo "tests_b2 gpu 200 600 req TESTS"
  for s in 1 2 3 4 5 6 7 8; do echo "RD${s}_q5greedy gpu 540 1500 req eval --arm RD$s --part q5greedy"; done
  for s in 1 2 3 4 5 6 7 8; do echo "RS${s}_q5greedy gpu 540 1500 req eval --arm RS$s --part q5greedy"; done
  echo "verdict_b2 cpu 120 900 req verdict_b"
}

if [ "${S3_LIST:-0}" = 1 ]; then steps_$CHAIN | awk '{a=$6; for(i=7;i<=NF;i++) a=a" "$i; print $1"|"$2"|"$3"|"$4"|"$5"|"a}'; exit 0; fi
mkdir -p "$OUT/done"; cd $R/scripts || exit 1
LOG=$OUT/launch.log; USED=$OUT/${CHAIN}_used.log; INFL=$OUT/${CHAIN}.inflight
log() { echo "$(date '+%F %T') [$CHAIN] $*" >> "$LOG"; }
prev=""; case "$CHAIN" in a2) prev=a1 ;; b1) prev=a2 ;; b2) prev=b1 ;; esac
if [ -n "$prev" ] && [ ! -e "$OUT/$prev.done" ]; then log "refused: $CHAIN needs $prev.done"; echo "$CHAIN needs $prev.done"; exit 2; fi
if [ "$CHAIN" = b1 ] && ! grep -q '"label": "PASS-PREDICTOR"' "$OUT/verdict_a.json" 2>/dev/null; then
  log "refused: b1 not triggered (verdict_a label is not PASS-PREDICTOR)"; echo "b1 not triggered"; exit 6; fi
if [ "$CHAIN" = b2 ] && ! grep -q '"chain_b2_any": true' "$OUT/verdict_b.json" 2>/dev/null; then
  log "refused: b2 not triggered (verdict_b chain_b2_any is not true)"; echo "b2 not triggered"; exit 6; fi
if [ "$DRY" != 1 ]; then
  [ -e "$OUT/APPROVED_$CHAIN" ] || { log "no owner approval file $OUT/APPROVED_$CHAIN"; echo "no approval file $OUT/APPROVED_$CHAIN"; exit 4; }
  grep -q '"status": "FROZEN' "$PREREG" || { log "refused: prereg_s3.json status not FROZEN"; echo "prereg not FROZEN"; exit 5; }
  $PY -I $R/scripts/s3_lock.py check "$PREREG" >> "$LOG" 2>&1 || { log "refused: lockcheck failed"; echo "lockcheck failed"; exit 5; }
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
skip_reason() {    # b1: ADC steps only if steer.json adc_run; AST/AON/APC only with a dose. b2: a random set only for a triggered arm
  case "$1" in
    RD*_q5greedy) grep -q '"ADC": true' "$OUT/verdict_b.json" 2>/dev/null || echo "ADC not triggered" ;;
    RS*_q5greedy) grep -q '"AST": true' "$OUT/verdict_b.json" 2>/dev/null || echo "AST not triggered" ;;
    ADC_*|adccheck) [ -n "$DRYRUN_NOSKIP" ] || { grep -q '"adc_run": false' "$OUT/steer.json" 2>/dev/null && [ "$1" != adccheck ] && echo "ADC not run (NO-DRIFT)"; } ;;
    AST_*|AON_*|APC_*) [ -n "$DRYRUN_NOSKIP" ] || { grep -q '"c_star": null' "$OUT/steer.json" 2>/dev/null && echo "no admissible dose"; } ;;
  esac
}
while read -r name kind est to req args; do
  [ -f "$OUT/done/$name.done" ] && continue
  r=$(skip_reason "$name"); if [ -n "$r" ]; then log "skip $name: $r"; continue; fi
  used=$(used_s); left=$((CAP - used)); need=$(( (est * 12 + 9) / 10 ))
  if [ $left -lt $need ]; then
    if [ "$req" = opt ]; then log "skip optional $name: left=$left < 1.2*est=$need"; continue; fi
    log "STOP before $name: used=$used cap=$CAP left=$left < 1.2*est=$need"; echo "STOP cap before $name: used=$used"; exit 42
  fi
  [ "$DRY" = 1 ] && [ -n "${S3_DRY_TIMEOUT:-}" ] && to=$S3_DRY_TIMEOUT
  [ $to -gt $left ] && to=$left
  if [ "$DRY" = 1 ]; then cmd="bash $S3_DRY_CMD $name $OUT"
  elif [ "$args" = TESTS ]; then cmd="$PY -m unittest test_s3 test_d3c test_d3b test_d3 test_ft"
  else cmd="$PY s3_run.py --out $OUT $args"; fi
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
