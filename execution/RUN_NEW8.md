# Separate 8-GPU machine (500k)

This queue excludes the 14 priority runs assigned to the original institutional host and its two completed Button baselines. The remaining 40 unique jobs are ten Button/Hammer baselines, eighteen Dial/Peg CoRe/outcome/RRM jobs, and twelve Dial/Peg baselines. An opt-in list of four Kaggle Button runs can be restarted from scratch; this is not checkpoint migration. Do not count same-seed copies as independent runs. Keep original institutional scheduling unchanged.

On an authorized Linux NVIDIA machine with sufficient disk, RAM and compatible driver:

```bash
export WORK="$HOME/rl500k_new8"
mkdir -p "$WORK"; cd "$WORK"
git clone https://github.com/Manaswi2006/rl-kaggle-runs.git kit
nvidia-smi
free -h
df -h "$WORK"
CUDA_VISIBLE_DEVICES=0 bash kit/setup500k.sh
python3 kit/run500k.py new8_kaggle --gpu 0 --smoke
python3 kit/run_new8.py --plan
nohup python3 kit/run_new8.py --gpus 0,1,2,3,4,5,6,7 > new8.log 2>&1 &
tail -F new8.log
```

Use actual allocated physical indices. For explicitly replacing unfinished Kaggle jobs, add --include-kaggle (and avoid duplicate computation unless deliberately hedging against a timeout). Existing completed results copied into the same run paths with DONE/result.json are skipped. The scheduler starts one job per GPU, reserves 16 GiB per heavy and 4 GiB per baseline plus 16 GiB shared headroom, and checks live memory, free VRAM, GPU utilization and disk before dispatch. These are conservative estimates, not guarantees; eight heavy jobs require roughly 144 GiB available at startup. Use --max-parallel to lower the cap. Results and per-job ZIPs are in WORK, per-job launcher logs in WORK/new8_logs. Restart the same command after failures or a drained shutdown; completed jobs are skipped, incomplete jobs restart from scratch. No active process on the original host is modified. This scheduler has not been GPU-tested on the new host.
