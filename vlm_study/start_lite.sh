#!/usr/bin/env bash
# Low-storage genuine Qwen variant; no vLLM/torch installation.
# Use only authorised storage, GPU assignments and a permitted disk reserve.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
S="${VLM_STORAGE:-$HOME/rl-fork-qwen-lite}"
PY="${RL_PYTHON:-$HOME/rl500k/venv/bin/python}"
TRAIN_GPU="${TRAIN_GPU:-1}"
VLM_GPU="${VLM_GPU:-0}"
VLM_PORT="${VLM_PORT:-8000}"
export MIN_FREE_DISK_GIB="${MIN_FREE_DISK_GIB:-120}"
export RL_CUDA_FRACTION=0.25 RRM_MICROBATCH=2
export VLM_MODEL=qwen3vl8b-q8-f16vision
export VLM_URL="http://127.0.0.1:$VLM_PORT/v1"
test "$TRAIN_GPU" != "$VLM_GPU"
test -x "$PY"
test "$(uname -m)" = x86_64
mkdir -p "$S"/{models,bin,libs,logs,runs}
S="$(realpath "$S")"
# Single instance for this storage directory; never kill another user's process.
exec 9>"$S/launcher.lock"
flock -n 9
disk_guard() {
    "$PY" - "$S" "$MIN_FREE_DISK_GIB" "${1:-0}" <<'PYCODE'
import shutil,sys
p,minimum,extra=sys.argv[1:]
free=shutil.disk_usage(p).free/2**30
need=float(minimum)+float(extra)
print(f"Disk free {free:.2f} GiB, required {need:.2f} GiB",flush=True)
if free<need: raise SystemExit("Disk safety guard: insufficient authorised headroom")
PYCODE
}
# Pin the model revision before downloading exactly two published GGUF files.
if [ ! -s "$S/models/revision.txt" ]; then
    curl -fsSL --retry 3 https://huggingface.co/api/models/Qwen/Qwen3-VL-8B-Instruct-GGUF | "$PY" -c 'import json,sys;print(json.load(sys.stdin)["sha"])' > "$S/models/revision.txt.tmp"
    mv "$S/models/revision.txt.tmp" "$S/models/revision.txt"
fi
REV="$(cat "$S/models/revision.txt")"
[[ "$REV" =~ ^[0-9a-f]{40}$ ]]
MODEL="$S/models/Qwen3VL-8B-Instruct-Q8_0.gguf"
VISION="$S/models/mmproj-Qwen3VL-8B-Instruct-F16.gguf"
TAG=b13269
download_model() {
    local file="$1" need="$2"
    if [ ! -f "$file" ]; then
        disk_guard "$need"
        curl -fL --retry 3 -C - "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/$REV/$(basename "$file")" -o "$file.part"
        mv "$file.part" "$file"
    fi
}
download_model "$MODEL" 9
download_model "$VISION" 2
if [ ! -s "$S/models/sha256.txt" ]; then
    sha256sum "$MODEL" "$VISION" > "$S/models/sha256.txt"
fi
sha256sum -c "$S/models/sha256.txt"
if [ ! -f "$S/bin/.installed-$TAG" ]; then
    disk_guard 4
    for name in "llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" "cudart-llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz"; do
        curl -fL --retry 3 "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/$name" -o "$S/$name.part"
        if [[ "$name" == cudart-* ]]; then target="$S/libs"; else target="$S/bin"; fi
        tar -xzf "$S/$name.part" -C "$target"
        rm -- "$S/$name.part"
    done
    touch "$S/bin/.installed-$TAG"
fi
SERVER="$(find "$S/bin" -type f -name llama-server -print -quit)"
test -n "$SERVER" && test -x "$SERVER"
LIBPATH="$(find "$S/bin" "$S/libs" \( -type f -o -type l \) -name '*.so*' -printf '%h\n' | sort -u | paste -sd: -)"
# Try packaged binary first; if its Linux ABI is incompatible, build the
# same pinned release with the host toolchain. No system library changes.
if ! LD_LIBRARY_PATH="$LIBPATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$SERVER" --version; then
    echo "Packaged llama-server incompatible; trying local CUDA source build."
    NVCC="$(command -v nvcc || true)"
    if [ -z "$NVCC" ]; then
        for p in /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda/bin/nvcc /usr/local/cuda-12.9/bin/nvcc /opt/cuda/bin/nvcc; do
            if [ -x "$p" ]; then NVCC="$p"; break; fi
        done
    fi
    if [ -z "$NVCC" ]; then
        echo "CUDA compiler nvcc not found. Need installed CUDA 12.8+ toolkit (not merely PyTorch CUDA runtime). No system packages changed."
        exit 1
    fi
    command -v cmake
    command -v g++
    "$NVCC" --version
    "$NVCC" --list-gpu-code | grep -q sm_120 || { echo "CUDA compiler lacks Blackwell sm_120 support"; exit 1; }
    SRC="$S/llama.cpp-$TAG"
    BUILD="$SRC/build-local"
    if [ ! -x "$BUILD/bin/llama-server" ]; then
        disk_guard 5
        if [ ! -d "$SRC/.git" ]; then
            git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$SRC"
        fi
        cmake -S "$SRC" -B "$BUILD" \
          -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
          -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES=120 \
          -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
          -DLLAMA_BUILD_UI=OFF -DGGML_NATIVE=OFF
        cmake --build "$BUILD" --target llama-server --parallel 4
    fi
    SERVER="$BUILD/bin/llama-server"
    LIBPATH="$BUILD/bin:$(dirname "$(dirname "$(realpath "$NVCC")")")/lib64"
    BUILD_KIND=local-cuda
else
    BUILD_KIND=prebuilt-cuda
fi
export LD_LIBRARY_PATH="$LIBPATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLM_SNAPSHOT_PATH="Qwen/Qwen3-VL-8B-Instruct-GGUF@$REV:Q8_0+F16vision:llama.cpp-$TAG:$BUILD_KIND"
printf '%s\n' "$VLM_SNAPSHOT_PATH" > "$S/inference_identity.txt"
"$SERVER" --version
disk_guard
gpu_free() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits; }
test "$(gpu_free "$VLM_GPU")" -ge 20000 || { echo "VLM GPU insufficiently free"; exit 1; }
test "$(gpu_free "$TRAIN_GPU")" -ge 10240 || { echo "Training GPU insufficiently free"; exit 1; }
"$PY" - "$VLM_PORT" <<'PYCODE'
import socket,sys
with socket.socket() as s:
    s.bind(("127.0.0.1",int(sys.argv[1])))
PYCODE
LOG="$S/logs/llama_$(date +%Y%m%d-%H%M%S).log"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$VLM_GPU" "$SERVER" \
  -m "$MODEL" --mmproj "$VISION" --alias "$VLM_MODEL" \
  --host 127.0.0.1 --port "$VLM_PORT" -ngl 999 -c 8192 -np 1 \
  >"$LOG" 2>&1 &
VPID=$!
trap 'kill "$VPID" 2>/dev/null || true; wait "$VPID" 2>/dev/null || true' EXIT
trap 'exit 143' TERM
for i in $(seq 1 180); do
    kill -0 "$VPID" 2>/dev/null || { tail -60 "$LOG"; exit 1; }
    if curl -fsS --max-time 3 "$VLM_URL/models" >/dev/null; then break; fi
    sleep 5
done
curl -fsS --max-time 5 "$VLM_URL/models"
echo "Qwen ready; log $LOG"
# Avoid using inference-specific library paths for the old RL Python.
unset LD_LIBRARY_PATH
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$TRAIN_GPU" "$PY" -m vlm_study.gpu_probe
"$PY" -m vlm_study.reference_check --output "$S/runs/reference_check"
"$PY" -m vlm_study.queue --gpu "$TRAIN_GPU" --vlm-gpu "$VLM_GPU" --suite smoke --output "$S/runs"
if [ "${SMOKE_ONLY:-0}" = 1 ]; then
    echo "Original-prompt smoke suite finished. Full queue not started (SMOKE_ONLY=1)."
    exit 0
fi
"$PY" -m vlm_study.queue --gpu "$TRAIN_GPU" --vlm-gpu "$VLM_GPU" --output "$S/runs" "$@"
