#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
test -z "$(git status --porcelain)" || { echo "Commit/stash local changes before importing."; exit 1; }
git fetch https://github.com/Manaswi2006/RL-IIITD.git main
expected=e361e4767e8a0d43782142f0ac81d9ec3425ab64
git cat-file -e "$expected^{commit}"
if ! git merge-base --is-ancestor "$expected" HEAD; then
  git merge --allow-unrelated-histories -X ours "$expected" -m "Import full historical RL-IIITD snapshot and history"
fi
git merge-base --is-ancestor "$expected" HEAD
git diff --exit-code "$expected" HEAD -- archive docs execution experimentation reports requirements.txt scripts src task1_core_reproduction task2_planning_rl tests
echo "Full pinned RL-IIITD history and source imported. Push with: git push origin main"
