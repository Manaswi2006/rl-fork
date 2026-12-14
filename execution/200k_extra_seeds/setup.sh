#!/usr/bin/env bash
# 200k_fill-only setup. Uses a separate work directory and PyTorch 2.5.1/cu124 on all hosts.
# Fetches Manaswi's code at the tested commit, CoRe at the commit her code is built on, and makes a separate
# Python 3.11 environment with the same package versions as our GPU server, so Kaggle's own packages are not touched.
#   bash setup.sh
# Everything goes into /kaggle/working on Kaggle, elsewhere into the folder that holds this kit (or $WORK).
set -euo pipefail
# Kaggle exports an inline backend unavailable in the isolated venv.
export MPLBACKEND=Agg
KIT=$(cd "$(dirname "$0")" && pwd)
if [ -d /kaggle/working ]; then W=${WORK:-/kaggle/working/rl200k_fill}; else W=${WORK:-$HOME/rl200k_fill}; fi
mkdir -p "$W"
cd "$W"

echo "[setup] 1/4 Manaswi's code"
[ -d rl-oracle-testing ] || git clone -q https://github.com/Manaswi2006/rl-oracle-testing.git
git -C rl-oracle-testing checkout -q 8df2550274f140ceafed458e01fbf77001eaf7bd

echo "[setup] 2/4 CoRe (the code hers is built on)"
UP=rl-oracle-testing/experimentation/upstream/CoRe
if [ ! -f "$UP/train_CoRe.py" ]; then
  rm -rf "$UP"
  git clone -q https://github.com/nihx9919/CoRe.git "$UP"
fi
git -C "$UP" checkout -q d663cabc38e6d6f39ac5e1e4327d94f17f84fa59

echo "[setup] 3/4 Python 3.11 environment in $W/venv"
if command -v uv >/dev/null; then UV=uv; else
  python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --user --break-system-packages uv
  UV="python3 -m uv"
fi
$UV venv -q --allow-existing --python 3.11 venv
$UV pip install -q --python venv/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
$UV pip install -q --python venv/bin/python \
  numpy==1.26.4 mujoco==3.1.1 gym==0.25.2 gymnasium==0.29.1 omegaconf==1.4.1 hydra-core==0.11.3 \
  scipy==1.13.1 scikit-learn==1.6.1 scikit-image==0.24.0 opencv-python-headless==4.10.0.84 moviepy==1.0.3 \
  imageio==2.37.0 pyopengl==3.1.7 pyquaternion==0.9.9 pandas==2.2.3 matplotlib==3.9.4 termcolor==2.5.0 \
  tensorboard==2.20.0 setuptools==69.5.1 tqdm pyyaml pytest openai

echo "[setup] 4/4 check"
cd rl-oracle-testing/experimentation
PYTHONPATH=$PWD MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${MUJOCO_GL:-egl} "$W/venv/bin/python" -W ignore -c "
import torch
from src.common import core_train
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE (no NVIDIA GPU visible; on Kaggle: Settings > Accelerator > GPU)'
assert torch.cuda.is_available(), 'No CUDA GPU visible'
assert torch.__version__.startswith('2.5.1') and torch.version.cuda == '12.4', 'Unexpected torch runtime'
x = torch.ones((1,3,16,16), device='cuda'); w = torch.ones((4,3,3,3), device='cuda')
assert torch.nn.functional.conv2d(x,w).sum().item() > 0
torch.cuda.synchronize()
print('[setup] OK | torch', torch.__version__, '| GPU:', gpu)"
