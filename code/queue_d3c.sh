#!/bin/bash
# LOCAL-FT D3c driver: seed-2 replication of D3b (A2 = D3 Arm A recipe, K2 = D3b K10 recipe; seed-2 plan, LoRA init seed 1), ONE chain,
# one cumulative seconds counter (cap 10,800 s).
#   bash queue_d3c.sh chain1   tests, split3c, envcheck, base rp q5d, memprobe, A2 train + rp q5d + gates, K2 train + rp q5d + gates, verdict;
#                              optional: klbase/klgen, greedy q5d, verdict
# Guards, in order: owner approval file results/d3c/APPROVED_chain1 (absent -> exit 4); prereg_d3c.json status FROZEN and d3c_lock.py check
# (locked blocks + code sha256 + the frozen D3b and D3 locks) (else exit 5).
# After a reboot run the chain again: finished steps (done/<step>.done) are skipped; a step in flight is charged min(timeout, now - start).
# GPU steps: flock gpu.lock flock cpu.lock timeout --signal=KILL <s>; CPU-only steps: flock cpucompute.lock timeout --signal=KILL <s>.
# Unit tests run first, inside the GPU+CPU locks. Cap rule: a step starts only if CAP - used >= 1.2 x its estimate; else STOP exit 42
# (required step) or skip (optional step). Hard timeout = min(step timeout, CAP - used). Seconds are logged even when a step fails or is killed.
# Pre-authorised retry: a train step that exits 6 (OOM at chunk 256, marker written) is re-run ONCE (resumes at chunk 128).
# Exit codes: 0 chain done | 1 step failed (nonzero rc incl. memprobe 5, or killed externally before its timeout) | 2 usage |
#   4 no approval file | 5 not FROZEN or lockcheck failed | 42 STOP (cap) | 43 step killed by its hard timeout (rc 124/137, elapsed >= timeout - 2 s)
# Test hooks (CPU tests only): D3C_OUT, D3C_CAP, D3C_LOCKS, D3C_PREREG, D3C_PY, D3C_DRY=1 (no locks, no approval/FROZEN/lock checks; each step
#   runs `bash $D3C_DRY_CMD <step> <out>`), D3C_DRY_TIMEOUT, D3C_LIST=1 (print the chain's steps, exit 0).
set -u
CHAIN=${1:-}
R=/home/user/research/lines/LOCAL-FT
PY=${D3C_PY:-/home/user/flyproj/.venv/bin/python}
OUT=${D3C_OUT:-$R/results/d3c}
LOCKS=${D3C_LOCKS:-/home/user/flyproj/.orchestra}
PREREG=${D3C_PREREG:-$R/prereg_d3c.json}
CAP=${D3C_CAP:-10800}
DRY=${D3C_DRY:-0}
case "$CHAIN" in chain1) ;; *) echo "usage: queue_d3c.sh chain1"; exit 2 ;; esac

# step table: name kind(gpu|cpu) estimate_s timeout_s req|opt args (TESTS = unit tests; anything else = d3c_run.py args).
# Estimates (PREREG_D3c section 6) from the D3b/D3 logs x about 1.2: tests 75 -> 150 (four suites); split3c preview 32 -> 120; envcheck 47 -> 120;
# base q5 316 -> 400; adapter q5 353-462 -> 600; gates 118 -> 200; memprobe 13 -> 120; A train D3 1,808 s / 1,310 steps (segments 457/541/810)
# -> 650/650/1,250; K10 train D3b 573/448(+recovered)/1,110 and K05 569/558/1,127 -> 700/700/1,350; klbase 87 -> 150; klgen 34 -> 100.
steps_chain1() {
  echo "tests_chain1 gpu 150 600 req TESTS"
  echo "split3c cpu 120 900 req split3c"
  echo "envcheck gpu 120 900 req eval --model base --part envcheck"
  echo "base_q5rp gpu 400 1200 req eval --model base --part q5rp"
  echo "memprobe gpu 120 900 req memprobe"
  echo "trainA2_1M gpu 650 1500 req train --arm A2 --until 1M"
  echo "trainA2_2M gpu 650 1500 req train --arm A2 --until 2M"
  echo "trainA2_4M gpu 1250 2700 req train --arm A2 --until 4M"
  echo "A2_4M_q5rp gpu 600 1500 req eval --model A2 --ckpt 4M --part q5rp"
  echo "A2_4M_gates gpu 200 1800 req eval --model A2 --ckpt 4M --part gates"
  echo "trainK2_1M gpu 700 1500 req train --arm K2 --until 1M"
  echo "trainK2_2M gpu 700 1500 req train --arm K2 --until 2M"
  echo "trainK2_4M gpu 1350 2700 req train --arm K2 --until 4M"
  echo "K2_4M_q5rp gpu 600 1500 req eval --model K2 --ckpt 4M --part q5rp"
  echo "K2_4M_gates gpu 200 1800 req eval --model K2 --ckpt 4M --part gates"
  echo "verdict cpu 60 300 req verdict"
  echo "A2_4M_klbase gpu 150 900 opt eval --model A2 --ckpt 4M --part klbase"
  echo "K2_4M_klbase gpu 150 900 opt eval --model K2 --ckpt 4M --part klbase"
  echo "A2_4M_klgen gpu 100 900 opt eval --model A2 --ckpt 4M --part klgen"
  echo "K2_4M_klgen gpu 100 900 opt eval --model K2 --ckpt 4M --part klgen"
  echo "base_q5greedy gpu 400 1200 opt eval --model base --part q5greedy"
  echo "A2_4M_q5greedy gpu 600 1500 opt eval --model A2 --ckpt 4M --part q5greedy"
  echo "K2_4M_q5greedy gpu 600 1500 opt eval --model K2 --ckpt 4M --part q5greedy"
  echo "verdict_final cpu 60 300 opt verdict"
}

if [ "${D3C_LIST:-0}" = 1 ]; then steps_$CHAIN | awk '{a=$6; for(i=7;i<=NF;i++) a=a" "$i; print $1"|"$2"|"$3"|"$4"|"$5"|"a}'; exit 0; fi
mkdir -p "$OUT/done"; cd $R/scripts || exit 1
LOG=$OUT/launch.log; USED=$OUT/${CHAIN}_used.log; INFL=$OUT/${CHAIN}.inflight
log() { echo "$(date '+%F %T') [$CHAIN] $*" >> "$LOG"; }
if [ "$DRY" != 1 ]; then
  [ -e "$OUT/APPROVED_$CHAIN" ] || { log "no owner approval file $OUT/APPROVED_$CHAIN"; echo "no approval file $OUT/APPROVED_$CHAIN"; exit 4; }
  grep -q '"status": "FROZEN' "$PREREG" || { log "refused: prereg_d3c.json status not FROZEN"; echo "prereg not FROZEN"; exit 5; }
  $PY -I $R/scripts/d3c_lock.py check "$PREREG" >> "$LOG" 2>&1 || { log "refused: lockcheck failed (locked blocks, code, or the D3b/D3 locks changed)"; echo "lockcheck failed"; exit 5; }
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

skip_reason() { :; }

PSHA=$(sha256sum "$PREREG" 2>/dev/null | cut -c1-64)
log "driver pid=$$ cap=$CAP used=$(used_s) git=$(git rev-parse --short HEAD 2>/dev/null) dry=$DRY prereg_sha256=$PSHA"
while read -r name kind est to req args; do
  [ -f "$OUT/done/$name.done" ] && continue
  r=$(skip_reason "$name"); if [ -n "$r" ]; then log "skip $name: $r"; continue; fi
  attempt=1; to0=$to
  while :; do
    to=$to0
    used=$(used_s); left=$((CAP - used)); need=$(( (est * 12 + 9) / 10 ))
    if [ $left -lt $need ]; then
      if [ "$req" = opt ]; then log "skip optional $name: left=$left < 1.2*est=$need"; continue 2; fi
      log "STOP before $name: used=$used cap=$CAP left=$left < 1.2*est=$need"; echo "STOP cap before $name: used=$used"; exit 42
    fi
    [ "$DRY" = 1 ] && [ -n "${D3C_DRY_TIMEOUT:-}" ] && to=$D3C_DRY_TIMEOUT
    [ $to -gt $left ] && to=$left
    if [ "$DRY" = 1 ]; then cmd="bash $D3C_DRY_CMD $name $OUT"
    elif [ "$args" = TESTS ]; then cmd="$PY -m unittest test_d3c test_d3b test_d3 test_ft"
    else cmd="$PY d3c_run.py --out $OUT $args"; fi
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
