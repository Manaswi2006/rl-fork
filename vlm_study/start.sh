#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VLM_STORAGE:?Set VLM_STORAGE to the same local SSD folder used during setup}"
VLM_STORAGE="$(realpath "$VLM_STORAGE")"
RL_PYTHON="${RL_PYTHON:-$HOME/rl500k/venv/bin/python}"
TRAIN_GPU="${TRAIN_GPU:-0}"
VLM_GPU="${VLM_GPU:-1}"
VLM_PORT="${VLM_PORT:-8000}"
test "$TRAIN_GPU" != "$VLM_GPU"
test -x "$RL_PYTHON"
test -x "$VLM_STORAGE/venv/bin/vllm"
MODEL_PATH="$(cat "$VLM_STORAGE/model_path.txt")"
test -f "$MODEL_PATH/config.json"
mkdir -p "$VLM_STORAGE/logs"
export HF_HOME="$VLM_STORAGE/hf"
export TMPDIR="$VLM_STORAGE/tmp"
export VLM_URL="http://127.0.0.1:$VLM_PORT/v1"
export VLM_MODEL=qwen3vl8b
export RL_CUDA_FRACTION=0.25
export RRM_MICROBATCH=2
export VLM_SNAPSHOT_PATH="$MODEL_PATH"
free="$(nvidia-smi -i "$VLM_GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
test "$free" -ge 27000 || { echo "Inference GPU not sufficiently free ($free MiB); choose another assigned GPU."; exit 1; }
train_free="$(nvidia-smi -i "$TRAIN_GPU" --query-gpu=memory.free --format=csv,noheader,nounits)"
test "$train_free" -ge 10240 || { echo "Training GPU not sufficiently free ($train_free MiB); no jobs were killed."; exit 1; }
"$RL_PYTHON" - "$VLM_PORT" <<'PY'
import socket,sys
s=socket.socket()
try: s.bind(("127.0.0.1",int(sys.argv[1])))
except OSError: raise SystemExit("VLM port already in use; select another port")
finally: s.close()
PY
stamp="$(date +%Y%m%d-%H%M%S)"
LOG="$VLM_STORAGE/logs/vllm_$stamp.log"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$VLM_GPU" "$VLM_STORAGE/venv/bin/vllm" serve "$MODEL_PATH" \
  --served-model-name "$VLM_MODEL" --host 127.0.0.1 --port "$VLM_PORT" \
  --dtype bfloat16 --gpu-memory-utilization 0.80 --max-model-len 8192 \
  --max-num-seqs 1 --limit-mm-per-prompt '{"image":8,"video":0}' >"$LOG" 2>&1 &
VPID=$!
trap 'kill "$VPID" 2>/dev/null || true; wait "$VPID" 2>/dev/null || true' EXIT
for i in $(seq 1 240); do
  kill -0 "$VPID" 2>/dev/null || { tail -80 "$LOG"; exit 1; }
  if curl -fsS --max-time 3 "$VLM_URL/models" >/dev/null; then break; fi
  sleep 5
done
curl -fsS --max-time 5 "$VLM_URL/models" >/dev/null
echo "Qwen ready; log $LOG"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$TRAIN_GPU" "$RL_PYTHON" -m vlm_study.gpu_probe
"$RL_PYTHON" -m vlm_study.queue --gpu "$TRAIN_GPU" --vlm-gpu "$VLM_GPU" --suite smoke --output "${VLM_STORAGE}/runs"
"$RL_PYTHON" -m vlm_study.queue --gpu "$TRAIN_GPU" --vlm-gpu "$VLM_GPU" --output "${VLM_STORAGE}/runs" "$@"
