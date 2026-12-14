#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
UP="$ROOT/experimentation/upstream/CoRe"
PY="${RL_PYTHON:-$HOME/rl500k/venv/bin/python}"
test -x "$PY" || { echo "Set RL_PYTHON to your existing working RL venv/bin/python."; exit 1; }
mkdir -p "$(dirname "$UP")"
if [ ! -d "$UP/.git" ]; then
  test ! -e "$UP" || { echo "Non-git upstream folder exists; inspect it first."; exit 1; }
  git clone https://github.com/nihx9919/CoRe.git "$UP"
fi
git -C "$UP" checkout --detach d663cabc38e6d6f39ac5e1e4327d94f17f84fa59
test -z "$(git -C "$UP" status --porcelain)" || { echo "Upstream checkout is modified; use a clean pinned clone."; exit 1; }
"$PY" -m compileall -q vlm_study
"$PY" -c 'import torch,cv2,openai,omegaconf,hydra; print("RL torch",torch.__version__,"CUDA",torch.version.cuda)'
"$PY" -m vlm_study.tests
echo "RL setup complete. Set VLM_STORAGE to a verified writable local SSD directory."
echo "Install inference separately: bash vlm_study/setup_vlm.sh"
