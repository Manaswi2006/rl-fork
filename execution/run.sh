#!/usr/bin/env bash
# Runs one job list of this kit, K runs at a time, then zips the results. On Kaggle or on your own NVIDIA GPU machine.
#   bash run.sh jobs_A.txt 3
#   bash run.sh jobs_dial_peg.txt 4           # own GPU: these store camera images (~14 GB of memory each)
#   KIT_SMOKE=1 bash run.sh jobs_A.txt 2      # ~10 min check: 2 short runs into runs_smoke/, zip not needed
# Kaggle stops a notebook after 12 hours, so there no new run starts after 10 hours or when the longest finished run
# would not fit in the time left, anything still running is stopped at 11 h 20 min, and the zip is written after
# that. Elsewhere there is no time limit. Lists that store images never run more at once than memory (16 GB per run)
# and CPU cores (2 per run) allow. Runs that already have a DONE file are skipped, so running the same
# list again (in a new session, with the old results unzipped back) only does what is missing.
# Result: /kaggle/working/results_<list>.zip with runs/<stage>/<method>/<task>_s<seed>/ (Manaswi's layout).
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
LIST=$KIT/$1; K=${2:-3}
if [ -d /kaggle/working ]; then W=${WORK:-/kaggle/working}; LIMITS=(600 680)
else W=${WORK:-$(dirname "$KIT")}; LIMITS=(10000000 10000000); fi  # no time limit off Kaggle
E=$W/rl-oracle-testing/experimentation
PY=$W/venv/bin/python
NAME=$(basename "$LIST" .txt)
DEVICE=${DEVICE:-cuda}
START=$(date +%s)
NO_NEW=$((START + ${NO_NEW_AFTER_MIN:-${LIMITS[0]}} * 60))
HARD=$((START + ${STOP_AFTER_MIN:-${LIMITS[1]}} * 60))
[ -x "$PY" ] || { echo "[run] $PY not found: run setup.sh first"; exit 1; }
if [ "$DEVICE" = cuda ] && ! nvidia-smi -L >/dev/null 2>&1; then
  echo "[run] no GPU: on Kaggle set Settings > Accelerator to GPU T4 x2; elsewhere check that nvidia-smi works"; exit 1
fi

MUJOCO_GL=${MUJOCO_GL:-egl}  # egl draws on the GPU; osmesa (needs libosmesa6) draws on the CPU if egl fails
export PYTHONPATH=$E PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore MUJOCO_GL PYOPENGL_PLATFORM=$MUJOCO_GL
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NUM_THREADS=1
cd "$E"
TODO=$(mktemp)
grep . "$LIST" > "$TODO"
EXTRA=()
if [ -n "${KIT_SMOKE:-}" ]; then
  head -n "$K" "$TODO" | sed 's#^runs/#runs_smoke/#' > "$TODO.s" && mv "$TODO.s" "$TODO"
  EXTRA=(num_train_steps=3000 num_seed_steps=500 num_pre_steps=1000 num_interact=500 eval_frequency=1500
         num_final_eval_episodes=2 max_feedback=60 diag_episodes=2)
fi
if [ -z "${KIT_SMOKE:-}" ] && grep -qvE 'method=env_(dense|sparse)( |$)' "$TODO"; then
  MEM=$(awk '/^MemTotal/ { print int($2 / 1048576) }' /proc/meminfo); CPUS=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
  CAP=$((MEM / 16)); [ $((CPUS / 2)) -lt "$CAP" ] && CAP=$((CPUS / 2)); [ "$CAP" -ge 1 ] || CAP=1
  if [ "$K" -gt "$CAP" ]; then
    echo "[run] these runs store camera images (~14 GB of memory and 2 CPU cores each): $K at a time does not fit in" \
         "$MEM GB / $CPUS cores, using $CAP"
    K=$CAP
  fi
fi
LONGEST=$TODO.longest; echo 0 > "$LONGEST"  # seconds taken by each finished run
echo "[run] $NAME: $(wc -l < "$TODO") runs, $K at a time | $(nvidia-smi -L 2>/dev/null | head -n 1) | $(date)"

run() {  # one line of the list: <run_dir> <settings...>
  local rd=$1 t0; shift
  t0=$(date +%s)
  mkdir -p "$rd"
  timeout --signal=INT --kill-after=60 $((HARD - $(date +%s))) \
    "$PY" -m src.common.core_train "run_dir=$rd" "run_id=$(basename "$rd")" device=$DEVICE "$@" ${EXTRA[@]+"${EXTRA[@]}"} \
    < /dev/null >> "$rd/stdout.log" 2>&1
  if [ -f "$rd/DONE" ]; then
    echo $(($(date +%s) - t0)) >> "$LONGEST"
    echo "[run] finished $rd in $((($(date +%s) - t0) / 60)) min | $(date +%T)"
  else echo "[run] NOT finished $rd (see $rd/stdout.log) | $(date +%T)"; fi
}

for PASS in 1 2; do  # pass 2 retries a run that stopped without DONE, if time allows
  N=0
  while read -r RD REST; do
    [ -f "$RD/DONE" ] && continue
    while [ "$(jobs -rp | wc -l)" -ge "$K" ]; do wait -n || true; done
    if [ "$(date +%s)" -ge "$NO_NEW" ]; then echo "[run] 10 hours used: no new runs"; break 2; fi
    longest=$(sort -n "$LONGEST" | tail -n 1)
    if [ $(($(date +%s) + longest)) -ge "$HARD" ]; then
      echo "[run] the longest run took $((longest / 60)) min, which no longer fits before the stop: no new runs"; break 2
    fi
    # shellcheck disable=SC2086
    run "$RD" $REST &
    N=$((N + 1))
    echo "[run] pass $PASS started $RD | $(date +%T)"
    sleep 20
  done < "$TODO"
  wait || true
  [ "$N" -eq 0 ] && break
done
wait || true

DONE=$(while read -r RD _; do if [ -f "$RD/DONE" ]; then echo; fi; done < "$TODO" | wc -l)
echo "[run] $NAME: $DONE of $(wc -l < "$TODO") runs done | $(date)"
if [ -z "${KIT_SMOKE:-}" ]; then
  "$PY" -c "import shutil; shutil.make_archive('$W/results_$NAME', 'zip', '$E', 'runs')"
  echo "[run] saved $W/results_$NAME.zip ($(du -h "$W/results_$NAME.zip" | cut -f1)) (on Kaggle: download it from the notebook's Output)"
fi
