# 500k matched training-budget study

This is **not** a full reproduction of the published CoRe protocol: the scripted preference teacher, 128-pixel images, released static FRM, 500-label budget and 200k replay capacity stay fixed. Only training duration becomes 500,000 steps; final evaluation stays 50 episodes. The new study uses PyTorch 2.7.1/CUDA 12.8 on all hosts for Blackwell compatibility; this differs from the old 2.5.1 runtime. Compare the 200k learning-curve point within these new runs where possible. Do not mix smoke tests or partial runs with final results.

## Queue plan

- P1: Button Press and Hammer, core/outcome_sparse/rrm_only, seeds 0–2 (18 runs).
- P2: Dial Turn and Peg Insert, same methods/seeds (18 runs).
- Optional GPU1 controls: env_sparse/env_dense, seeds 0–2, four tasks (24 runs). These are useful 500k controls and have no image replay buffer. They are not required to start the primary comparison.

First wave (P1): Kaggle1 core Button s0; Kaggle2 outcome Button s0; Kaggle3 core Button s1; Kaggle4 outcome Button s1; server GPU0 core/outcome Button s2, then core/outcome Hammer s0. Later queue entries finish Hammer s1/s2 and rrm_only. P2 repeats the pattern for Dial/Peg. Pair seeds on comparable hardware when possible; record actual device and backend.

## Kaggle (each authorized session)

Enable GPU and Internet. Choose the same accelerator type for the four notebooks where possible, preferably T4 x2 if available (older P100 may not be supported by the chosen PyTorch build). One image-based job per session initially because each can use ~14–16 GiB system RAM. The second T4 is not automatically used. Do not bypass account quotas/concurrency restrictions.

Cell 1:
```python
!git clone https://github.com/Manaswi2006/rl-kaggle-runs.git /kaggle/working/kit
```
Cell 2:
```python
!bash /kaggle/working/kit/setup500k.sh
```
Cell 3 (change kaggle1 to kaggle2, kaggle3, kaggle4 for other notebooks):
```python
!python3 /kaggle/working/kit/run500k.py p1_kaggle1 --gpu 0 --smoke
```
Cell 4 (run only after smoke succeeds):
```python
!python3 /kaggle/working/kit/run500k.py p1_kaggle1 --gpu 0 --parallel 1 --limit 1 --minutes 600
```
Use Save Version / Save & Run All for a persistent batch session where available. Setup and smoke consume session time, so reduce --minutes if needed. If the clone already exists, use git -C /kaggle/working/kit pull --ff-only instead. Download /kaggle/working/rl500k/results500k_p1_kaggle1.zip from notebook output. For the next session restore the completed run folders from that ZIP into /kaggle/working/rl500k/rl-oracle-testing/experimentation (e.g. unzip with -d), then rerun the same queue; completed 500k runs are skipped. Incomplete runs restart at step 0. The queue exports on completion and on its internal time limit; Kaggle can still terminate the session before export. No guarantee of 500k finishing within a session. Do not treat periodic evaluations or a successful notebook exit as completed 500k runs. Check DONE and result.json.

## SSH server

Use only GPUs allocated to you; do not kill another user's process. Check nvidia-smi, free -h and your disk quota. Keep the separate ~/rl500k work directory and do not change the 200k venv.

```bash
mkdir -p ~/rl500k
cd ~/rl500k
git clone https://github.com/Manaswi2006/rl-kaggle-runs.git kit
CUDA_VISIBLE_DEVICES=0 bash kit/setup500k.sh
python3 kit/run500k.py p1_gpu0 --gpu 0 --smoke
```
After smoke succeeds:
```bash
nohup python3 kit/run500k.py p1_gpu0 --gpu 0 --parallel 2 > p1_gpu0.log 2>&1 &
```
Start with 2 heavy runs; choose --parallel 4 instead only if GPU memory, RAM and resource allocation permit it. Do not launch a second copy of the same queue while the first is running. On the shared GPU1, only if the owner/admin agrees:
```bash
python3 kit/run500k.py p1_gpu1_baselines --gpu 1 --smoke
nohup python3 kit/run500k.py p1_gpu1_baselines --gpu 1 --parallel 1 > p1_gpu1.log 2>&1 &
```
The baseline queue is intentionally non-rendering; it still uses CUDA and can compete with the existing process. Do not assume a smoke run guarantees safe coexistence. If the existing job needs VRAM, leave GPU1 alone.
Monitor with `tail -f p1_gpu0.log p1_gpu1.log`, `nvidia-smi`, and `free -h`. The runner selects CUDA and EGL indices explicitly (use --egl-device if your host enumerates EGL differently); for EGL failure ask your administrator to provide a working EGL/OSMesa installation. If switching rendering backends, record that difference.
Run P2 by replacing p1 with p2 in the relevant queue names after P1. Result ZIPs are separate per queue. Preserve them, including queue_manifest.json. Do not overwrite 200k results.

## Timing and caveats
Past A100 200k wall times were ~1.9h outcome_sparse, ~3.4h core, ~3.5h RRM-only; they are not benchmarks for Kaggle/Blackwell. Linear estimates at 500k are ~5h, ~8.5h, ~9h; real speed and concurrent scheduling vary. Kaggle limits and quota can prevent completion; report incomplete runs separately. Use the periodic `sps` log after 10k steps to estimate remaining time. The existing training code has no full-state checkpoint resume. The launch scripts were reviewed statically; smoke-test on each hardware type before relying on them.

### Matplotlib backend error on Kaggle
If an older clone reports `module://matplotlib_inline.backend_inline` as an invalid backend, run `git -C /kaggle/working/kit pull --ff-only`. The updated setup and launcher force `MPLBACKEND=Agg`. Alternatively prefix setup and launch commands with `MPLBACKEND=Agg`.

### RAM guard on Kaggle
The launcher estimates available RAM including inactive file cache in the container. The smoke test uses a small 4,000-transition replay buffer and a 4 GiB minimum estimated available RAM; full image runs retain the 200,000-transition buffer and require about 18 GiB available (16 GiB budget plus 2 GiB reserve). Passing a smoke test does not guarantee the full run fits. If the full run is refused, use a higher-RAM machine rather than reducing the research replay buffer. Run `free -h` and inspect cgroup memory limits if necessary.
