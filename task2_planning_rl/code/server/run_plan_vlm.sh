#!/usr/bin/env bash
# Task 2, ours + VLM (train_vlm.py) on the IIIT Delhi GPU server, all inside one gpurun job, as CoRe's
# server/run_core.sh: the runs share the job's GPU and one Qwen VLM server, and the robot images are drawn on
# the CPU (Mesa). No LLM key is needed (CoRe's saved reward code, no refinement).
#   gpurun bash ~/coach_rl/server/run_plan_vlm.sh hammer-v2:0 hammer-v2:1 hammer-v2:2
#   gpurun bash ~/coach_rl/server/run_plan_vlm.sh all          # 7 tasks x seeds 0-2 (21 runs)
#   PSVM_SMOKE=1 gpurun bash ~/coach_rl/server/run_plan_vlm.sh hammer-v2:0   # ~15 min check
#   PSVM_UPGRADE_A=1 gpurun bash ~/coach_rl/server/run_plan_vlm.sh button-press-topdown-v2:0 ...   # Upgrade A
# Needs ~/CoRe (with train_kaggle.py's acting hooks) next to ~/coach_rl.
# Results: ~/runs_vlm/<task>/plan/seed<k>/ (smoke: ~/runs_vlm_smoke/_smoke/...), logs: ~/logs/planvlm_<task>_s<k>.log.
# Switches (environment variables, passed through gpurun):
#   PSVM_SMOKE=1       short runs (3000 steps, 60 labels) to check the pipeline
#   PSVM_SCRIPTED=1    labels from the simulator's reward instead of the VLM (no Qwen server)
#   PSVM_UPGRADE_A=1   Upgrade A: the search also scores each future's last state with the RRM
#                      (results ~/runs_vlm_a, logs ~/logs/planvlm_a_<task>_s<k>.log)
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: run_plan_vlm.sh TASK:SEED [TASK:SEED ...] | all"; exit 1; }
if [ "$1" = all ]; then
  set -- $(for t in button-press-topdown-v2 hammer-v2 peg-insert-side-v2 soccer-v2 sweep-into-v2 drawer-open-v2 dial-turn-v2; do
             for s in 0 1 2; do echo "$t:$s"; done; done)
fi
cd "$(dirname "$0")/.."
CORE=$HOME/CoRe
MODEL=${PSVM_VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
export HF_HOME=$HOME/hf
mkdir -p "$HOME/logs"
LABELS=$MODEL; [ -n "${PSVM_SCRIPTED:-}" ] && LABELS=scripted
echo "[plan+vlm] runs: $* | GPU ${CUDA_VISIBLE_DEVICES:-?} | labels $LABELS | $(date)"

PY=$HOME/psvm-venv/bin/python
ARGS=(--critic_gate --device cuda --threads 2 --vlm_workers 4 --frame_backend png --time_limit_hours 20)
RESULTS=runs_vlm; NAME=planvlm
if [ -n "${PSVM_UPGRADE_A:-}" ]; then
  # 16 extra pictures per move from step 20k, drawn on the CPU: allow more time
  ARGS+=(--picture_search --time_limit_hours 30); RESULTS=runs_vlm_a; NAME=planvlm_a
fi
if [ -n "${PSVM_SCRIPTED:-}" ]; then
  ARGS+=(--labels scripted)
else
  PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  VLM_LOG=$HOME/logs/vlm_server_$$.log
  # one server for all runs: a label round's questions from every run are batched together on the GPU
  "$HOME/vlm-venv/bin/python" "$CORE/kaggle/vlm_server.py" --model "$MODEL" --port "$PORT" --max-batch 16 > "$VLM_LOG" 2>&1 &
  VLM=$!
  trap 'kill $VLM 2>/dev/null || true' EXIT
  for _ in $(seq 1 240); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 $VLM 2>/dev/null || { echo "[plan+vlm] VLM server failed:"; tail -n 20 "$VLM_LOG"; exit 1; }
    sleep 5
  done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "[plan+vlm] VLM not ready after 20 min"; exit 1; }
  echo "[plan+vlm] VLM ready on port $PORT | $(date)"
  export VLM_BASE_URL="http://127.0.0.1:$PORT/v1" VLM_MODEL="$MODEL" VLM_API_KEY=local VLM_RPM=0
fi

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LP_NUM_THREADS=4

PIDS=()
for RUN in "$@"; do
  TASK=${RUN%%:*}; SEED=${RUN##*:}
  LOG=$HOME/logs/${NAME}_${TASK}_s${SEED}${PSVM_SMOKE:+_smoke}.log
  if [ -n "${PSVM_SMOKE:-}" ]; then
    OUT=(--out "$HOME/${RESULTS}_smoke" --overwrite --steps 3000 --eval_every 1000 --eval_episodes 2 --final_episodes 2
         --plan_eval_episodes 1 --value_from 500 --set num_seed_steps=200 num_pre_steps=800 num_interact=500 max_feedback=60)
  else
    OUT=(--out "$HOME/$RESULTS")
  fi
  "$PY" train_vlm.py "${ARGS[@]}" --task "$TASK" --seed "$SEED" "${OUT[@]}" > "$LOG" 2>&1 &
  PIDS+=($!)
  echo "[plan+vlm] started $TASK seed $SEED, log $LOG"
done
FAILED=0
for P in "${PIDS[@]}"; do wait "$P" || FAILED=$((FAILED + 1)); done
echo "[plan+vlm] all runs ended, $FAILED with an error | $(date)"
