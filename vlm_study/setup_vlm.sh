#!/usr/bin/env bash
set -euo pipefail
: "${VLM_STORAGE:?Set VLM_STORAGE to a writable local SSD folder with at least 80 GiB free}"
mkdir -p "$VLM_STORAGE"
VLM_STORAGE="$(realpath "$VLM_STORAGE")"
echo "Inference storage: $VLM_STORAGE"
findmnt -T "$VLM_STORAGE"
avail="$(df -Pk "$VLM_STORAGE" | awk 'END {print $4}')"
test "$avail" -ge 83886080 || { echo "Need at least 80 GiB free before initial setup."; exit 1; }
export HF_HOME="$VLM_STORAGE/hf"
export UV_CACHE_DIR="$VLM_STORAGE/uv_cache"
export TMPDIR="$VLM_STORAGE/tmp"
mkdir -p "$TMPDIR"
command -v uv >/dev/null || { echo "Install uv first or add it to PATH."; exit 1; }
if [ ! -x "$VLM_STORAGE/venv/bin/vllm" ]; then
  uv venv --python 3.11 "$VLM_STORAGE/venv"
  uv pip install --python "$VLM_STORAGE/venv/bin/python" --torch-backend=auto vllm huggingface_hub
fi
if [ ! -s "$VLM_STORAGE/model_path.txt" ]; then
  "$VLM_STORAGE/venv/bin/python" - <<'PY' > "$VLM_STORAGE/model_path.txt.tmp"
from huggingface_hub import snapshot_download
import os
print(snapshot_download("Qwen/Qwen3-VL-8B-Instruct",revision=os.environ.get("QWEN_REVISION","main"),max_workers=2))
PY
  mv "$VLM_STORAGE/model_path.txt.tmp" "$VLM_STORAGE/model_path.txt"
fi
test -f "$(cat "$VLM_STORAGE/model_path.txt")/config.json"
uv pip freeze --python "$VLM_STORAGE/venv/bin/python" > "$VLM_STORAGE/inference_requirements.lock.txt"
echo "Model snapshot: $(cat "$VLM_STORAGE/model_path.txt")"
