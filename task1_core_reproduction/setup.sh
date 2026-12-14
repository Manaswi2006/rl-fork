#!/usr/bin/env bash
# Builds the CoRe code used for Task 1: the official CoRe at the commit we ran, with our changed files on top.
#   bash setup.sh                 # into ./CoRe next to this script
#   bash setup.sh /path/to/CoRe   # anywhere else (Task 2 expects it at task2_planning_rl/CoRe)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${1:-$HERE/CoRe}
[ -d "$DEST/.git" ] || git clone -q https://github.com/nihx9919/CoRe.git "$DEST"
git -C "$DEST" checkout -q d663cabc38e6d6f39ac5e1e4327d94f17f84fa59
cp -R "$HERE/code/." "$DEST/"
echo "CoRe (upstream d663cab + our changes) is ready in $DEST"
echo "Python packages: pip install -r $DEST/kaggle/requirements.txt (Qwen server: $DEST/kaggle/vlm_requirements.txt)"
