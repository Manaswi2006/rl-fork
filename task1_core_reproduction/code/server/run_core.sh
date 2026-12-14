#!/usr/bin/env bash
# CoRe runs on the IIIT Delhi GPU server, all inside one gpurun job (one H100): the runs share the job's GPU
# and one Qwen VLM server, and the robot images are drawn on the CPU (Mesa). On the H100, drawing on the GPU
# while training on it slowed CoRe to ~17 s per step; on the CPU a run makes ~15 steps/s.
#   gpurun bash ~/CoRe/server/run_core.sh button-press-topdown-v2:0 hammer-v2:0 peg-insert-side-v2:1
#   PSVM_SMOKE=1 gpurun bash ~/CoRe/server/run_core.sh button-press-topdown-v2:0 hammer-v2:0   # ~10 min check
# Reward-code refinement by Gemini (LLM_* keys in ~/.psvm_keys.env), as in the Kaggle run.
# Results: ~/runs/<task>/core/seed<k>/ (smoke: ~/runs_smoke/_smoke/...), one log per run: ~/logs/core_<task>_s<k>.log.
# Started again, an interrupted run continues from its last save (every 30 min).
# Switches (environment variables, passed through gpurun):
#   PSVM_SMOKE=1       short runs (6000 steps, 60 labels) to check the pipeline
#   PSVM_SCRIPTED=1    labels from the simulator's reward instead of the VLM (no Qwen server; for speed tests)
#   PSVM_GPU_RENDER=1  draw on the H100 instead of the CPU
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: run_core.sh TASK:SEED [TASK:SEED ...]"; exit 1; }
cd "$(dirname "$0")/.."
MODEL=${PSVM_VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}
export HF_HOME=$HOME/hf
mkdir -p "$HOME/logs"
LABELS=$MODEL; [ -n "${PSVM_SCRIPTED:-}" ] && LABELS=scripted
RENDER=cpu; [ -n "${PSVM_GPU_RENDER:-}" ] && RENDER=gpu
echo "[core] runs: $* | GPU ${CUDA_VISIBLE_DEVICES:-?} | labels $LABELS | render $RENDER | $(date)"

PY=$HOME/psvm-venv/bin/python
ARGS=(--mode core --device cuda --threads 2 --vlm_workers 4 --frame_backend png
      --llm_model "${LLM_MODEL:-gemini-3.5-flash-lite}")
if [ -n "${PSVM_SCRIPTED:-}" ]; then
  ARGS+=(--labels scripted)
else
  PORT=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  VLM_LOG=$HOME/logs/vlm_server_$$.log
  # one server for all runs: a label round's questions from every run are batched together on the GPU
  "$HOME/vlm-venv/bin/python" kaggle/vlm_server.py --model "$MODEL" --port "$PORT" --max-batch 16 > "$VLM_LOG" 2>&1 &
  VLM=$!
  trap 'kill $VLM 2>/dev/null || true' EXIT
  for _ in $(seq 1 240); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 $VLM 2>/dev/null || { echo "[core] VLM server failed:"; tail -n 20 "$VLM_LOG"; exit 1; }
    sleep 5
  done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "[core] VLM not ready after 20 min"; exit 1; }
  echo "[core] VLM ready on port $PORT | $(date)"
  export VLM_BASE_URL="http://127.0.0.1:$PORT/v1" VLM_MODEL="$MODEL" VLM_API_KEY=local VLM_RPM=0
fi

set -a; . "$HOME/.psvm_keys.env"; set +a   # LLM_* only: Gemini rewrites the reward code (as on Kaggle)
export LLM_RPM=${PSVM_LLM_RPM:-1.5}   # per run: all runs together stay within the free Gemini rate limit
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1   # progress lines reach the logs at once (a file is otherwise written in 8 KB blocks)
if [ "$RENDER" = cpu ]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LP_NUM_THREADS=4
else
  case "${CUDA_VISIBLE_DEVICES:-}" in   # MuJoCo's EGL ignores CUDA_VISIBLE_DEVICES: render on this job's GPU too
    [0-9]*) export MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}" ;;
  esac
fi

PIDS=()
for RUN in "$@"; do
  TASK=${RUN%%:*}; SEED=${RUN##*:}
  LOG=$HOME/logs/core_${TASK}_s${SEED}${PSVM_SMOKE:+_smoke}.log
  if [ -n "${PSVM_SMOKE:-}" ]; then
    OUT=(--out "$HOME/runs_smoke" --overwrite --set num_train_steps=6000 num_seed_steps=500 num_pre_steps=1500
         num_interact=1000 max_feedback=60 eval_frequency=3000 num_eval_episodes=2)
  else
    OUT=(--out "$HOME/runs")
  fi
  "$PY" train_kaggle.py "${ARGS[@]}" --task "$TASK" --seed "$SEED" "${OUT[@]}" > "$LOG" 2>&1 &
  PIDS+=($!)
  echo "[core] started $TASK seed $SEED, log $LOG"
done
FAILED=0
for P in "${PIDS[@]}"; do wait "$P" || FAILED=$((FAILED + 1)); done
echo "[core] all runs ended, $FAILED with an error | $(date)"
