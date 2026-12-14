# 200k-step fill-in runs: Dial Turn and Peg Insert

**For Manaswi's teammates only.** Independent of the ongoing 500k study. Main assignment: 12 runs, CoRe / Outcome Sparse / RRM-only × Dial / Peg × seeds 3 and 4. Existing historical runs already cover seeds 0–5 for Button/Hammer and 0–2 for Dial/Peg. Optional seed 5 is separate (6 more runs); do not run it unless Manaswi requests six seeds per task.

| Queue | Task | Seed | Runs |
|---|---|---:|---:|
| dial_s3 | Dial Turn | 3 | 3 |
| dial_s4 | Dial Turn | 4 | 3 |
| peg_s3 | Peg Insert | 3 | 3 |
| peg_s4 | Peg Insert | 4 | 3 |
| all | Both | 3, 4 | 12 |
| optional_seed5 | Both | 5 | 6 |

Do not run both `all` and its four component queues on different machines. Choose one allocation in advance and return every result, including failures. No VLM server, API key or Hugging Face token is needed for training.

## Settings and comparability

Pinned training code: 8df2550274f140ceafed458e01fbf77001eaf7bd; upstream CoRe: d663cabc38e6d6f39ac5e1e4327d94f17f84fa59. 200,000 steps; 200k replay capacity; 10k periodic evaluations; 50 final evaluation episodes. Other hyperparameters unchanged from common.yaml. Outcome Sparse uses the simulator per-step success flag in the FRM slot; RRM uses the noisy scripted reward teacher. This is the adapted CoRe study, not the original paper's full VLM pipeline. Runtime uses Python 3.11 and Torch 2.5.1+cu124 (same Torch family as previous Kaggle fill-in runs, not the historical Torch 1.13.1 environment); record this difference when pooling. Use a supported NVIDIA GPU such as H100/A100/T4; this kit is not intended for Blackwell. No changes to reward logic.

## 1. Linux NVIDIA server / SSH

Check `nvidia-smi`, `free -h`, `nproc`, and `df -h`. Allow ~16 GiB of system RAM per image-heavy run plus at least 4 GiB headroom; preferably more. The cap is a planning safeguard, not an OOM guarantee. Use only your allocated GPUs and storage.

```bash
mkdir -p "$HOME/rl200k_fill"
cd "$HOME/rl200k_fill"
export WORK="$PWD"
git clone https://github.com/Manaswi2006/rl-kaggle-runs.git kit
bash kit/200k_extra_seeds/setup.sh
```

Existing clone: use `git -C kit pull --ff-only` instead of cloning. Run the isolated smoke test first:

```bash
cd "$HOME/rl200k_fill"
export WORK="$PWD"
python3 kit/200k_extra_seeds/run200k.py dial_s3 --gpu 0 --smoke
```

Expect `1/1 complete`. Smoke outputs live under runs_smoke, never count them.

### One GPU: all 12 (sequential; safest)

```bash
cd "$HOME/rl200k_fill"
export WORK="$PWD"
nohup python3 kit/200k_extra_seeds/run200k.py all --gpu 0 --parallel 1 > all.log 2>&1 &
tail -F all.log
```

### Four allocated GPUs: four independent queues

Use this INSTEAD of all. Each GPU processes three jobs sequentially. On a large-memory dedicated node, increase --parallel to 2 only after checking shared RAM and actual throughput; separate launchers do not globally reserve memory. Two GPUs can run the dial queues first, then the peg queues.

```bash
cd "$HOME/rl200k_fill"
export WORK="$PWD"
for i in 0 1 2 3; do
    q=(dial_s3 dial_s4 peg_s3 peg_s4)
    nohup python3 kit/200k_extra_seeds/run200k.py "${q[$i]}" --gpu "$i" --parallel 1 > "${q[$i]}.log" 2>&1 &
done
```

GPU indices are physical EGL/CUDA indices as exposed to this node; if CUDA_VISIBLE_DEVICES is remapped or a cluster scheduler assigns devices, verify the mapping before launching. Only use GPUs allocated to you. `--egl-device` can specify a different EGL index. Use `MUJOCO_GL=osmesa` only if the software renderer is installed and smoke-tested.

## 2. Kaggle (one permitted GPU session, one queue at a time)

Enable GPU in notebook settings. Execute as notebook shell cells (prefix commands with !, or use %%bash).

```bash
git clone https://github.com/Manaswi2006/rl-kaggle-runs.git /kaggle/working/fillkit
WORK=/kaggle/working/rl200k_fill bash /kaggle/working/fillkit/200k_extra_seeds/setup.sh
WORK=/kaggle/working/rl200k_fill python3 /kaggle/working/fillkit/200k_extra_seeds/run200k.py dial_s3 --gpu 0 --smoke
WORK=/kaggle/working/rl200k_fill python3 /kaggle/working/fillkit/200k_extra_seeds/run200k.py dial_s3 --gpu 0 --parallel 1 --minutes 600
```

Select your assigned queue rather than dial_s3 if needed. The 600-minute budget is only an example; reduce it to fit the remaining platform session and leave time to download results. Do not start another run if it cannot finish. Download results200k_*.zip before session ends. In a new session restore completed run directories into the matching experimentation directory before rerunning. No mid-run resume: unfinished runs restart at zero.

## 3. Progress, final results and handoff

```bash
cd "$HOME/rl200k_fill"
python3 kit/200k_extra_seeds/status.py
ls -lh results200k_*.zip
```

Use `watch -n 10 python3 kit/200k_extra_seeds/status.py` for continuous updates. Ctrl+C stops watch, not training. Use `tail -F all.log` (or the chosen queue log). The launcher archives the queue after each child exits and at shutdown; partial logs may be preserved, but only DONE + a 200000-step result.json are final. Re-running the same queue skips validated finished runs. If it returns nonzero or displays FAILED, inspect the training stdout.log before retrying. Return all ZIPs and runtime metadata to Manaswi via authorised storage. Never share tokens or credentials. Do not select results by success rate.

Optional six-seed extension ONLY if requested:

```bash
cd "$HOME/rl200k_fill"
export WORK="$PWD"
nohup python3 kit/200k_extra_seeds/run200k.py optional_seed5 --gpu 0 --parallel 1 > optional_seed5.log 2>&1 &
```

**Results location:** $WORK/rl-oracle-testing/experimentation/runs/stage200k_fill/<method>/<task>_s<seed>/. Distinct from stage0, stage5 and stage500k. Result identity = task, method, seed, training budget; merge by identity, not stage label. Additional runs only; existing results unchanged.
