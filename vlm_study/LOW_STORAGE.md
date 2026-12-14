# Low-storage Qwen backend

Use only if approved to allocate approximately 13–16 GiB of existing shared disk for the model and runtime, plus run output. No NAS permission bypass. Default minimum free space on the output filesystem is 120 GiB, checked before downloads, before each job and during jobs. This is a conservative user-configurable guard, not a disk quota; it can stop the queue before it completes. Do not lower it without the server owner's approval.

Official Qwen3-VL-8B-Instruct GGUF Q8_0 (8.71 GB) + F16 vision projector (1.16 GB); pinned llama.cpp b13269 CUDA 12.8 binary/runtime archives. Model revision and SHA256 are recorded. Uses real image inputs and the existing OpenAI-compatible teacher. Different precision/backend from the original BF16 vLLM setup: report explicitly and do not mix runs across backends. The reference-only check is diagnostic, not a held-out estimate. Smoke runs must pass before any full run. No simulator preference fallback.

Run on IIITD after stopping/finishing any of your own baseline queue on GPU 0 (do not kill other users). From the repo:
```bash
git pull --no-rebase origin main
export VLM_STORAGE="$HOME/rl-fork-qwen-lite"
export TRAIN_GPU=1 VLM_GPU=0 MIN_FREE_DISK_GIB=120
nohup bash vlm_study/start_lite.sh --suite all --steps 500000 > lite_queue.log 2>&1 < /dev/null &
tail -f lite_queue.log
```
No extra PyTorch installation. Outputs in VLM_STORAGE/runs. Code is untested on the actual server; binary/driver compatibility, VLM format and performance must be checked. The 120 full runs may exceed disk headroom or take weeks; no claim of overnight completion. If the guard stops a run, preserve outputs and arrange authorised archival or more space.
