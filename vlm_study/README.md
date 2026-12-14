# Real-Qwen matched CoRe experiment

**Status: implementation added, not yet tested end-to-end on IIITD CUDA hardware.** No new experimental results are claimed.

## Scientific design

Primary 300px suite: 6 methods × 4 environments × 3 seeds = 72 runs. Resolution suite: the four RRM methods at 128px × 4 environments × 3 seeds = 48 further runs. Baselines have no image input and are not duplicated by resolution. Total = 120 full runs, 60 million configured environment steps, plus three short smoke runs. Full horizon 500k; 1k random exploration, 19k pre-training, RRM updates starting 20k and then every 4k, 500 queried pairs, 20 frames per segment, 3 sampled visual frames, 3 CNNs, alpha=0.5 except RRM-only (1), CE+KL (lambda=5), replay capacity 200k, 10 episode periodic evaluation and 50 episode final evaluation. See config.yaml. At 300px the replay images alone require 54 decimal GB; the 100-episode image cache and preferences add roughly 19 GB, plus temporary memory.

| Method | Structural component | RRM |
|---|---|---|
| core_static | released, fixed FRM | Qwen preferences + KL |
| core_dynamic | released FRM, updated at 25k, 50k, 75k, 100k when ranking improves | Qwen preferences + KL |
| outcome_sparse | per-step simulator success | Qwen preferences + KL |
| rrm_only | none | Qwen preferences + KL |
| env_dense | environment reward | none |
| env_sparse | per-step simulator success | none |

The VLM receives the upstream task description, initial and goal reference images, and 3 sampled frames per segment. It analyzes visual progress then outputs a preference and 3 scores per clip using upstream prompt templates. Segment order is randomly swapped and labels mapped back. Raw responses and exact sampled frames are saved; invalid comparisons are discarded, no simulator-based fallback. State, simulator dense rewards and success flags are not sent to the preference teacher. The preference buffer stores post-action state and goal for dynamic FRM ranking, and passes a constant 0 as the unused environment reward target. The binary success signal remains privileged in Outcome Sparse; this is **not** a fully privileged-information-free pipeline. The original fixed reference images may not match random layouts. Qwen is an alternative model, not Gemini. The previous study found weak Qwen pairwise performance; the reference check is only a format/order sanity check, not validation of real trajectory preferences.

Dynamic FRM is an adapted implementation: the same local Qwen model in text mode proposes four restricted numeric Python functions using the upstream environment specification, current code, policy success and component logs. Candidates are scored on existing real-VLM preference pairs and accepted only for strict improvement; per-transition goals and post-action states are used. Candidate code is restricted by AST checks and checked against stored transitions before acceptance; this is not a security sandbox. Run as an unprivileged user without secrets. A round can reject every candidate; attempted and accepted counts and prompts are saved. This differs from the authors' LLM and exact generator and should be described as a model-substituted reproduction. Alignment is on the current training preference set, not held-out accuracy. Both raw reward components are stored, avoiding the historical double weighting; old runs are preserved.

Resolution ablation changes both RRM and trajectory-frame inputs to VLM, so it tests the combined resolution effect, not a CNN-only effect. Reference images stay at their native resolution. Do not mix the old scripted results with these new runs.

## First-time setup on IIITD (Linux)

Run these commands on the server. Use the existing working RL Python (default ~/rl500k/venv/bin/python). Do not install inference packages into that environment.

```bash
git clone https://github.com/Manaswi2006/rl-fork.git ~/rl-fork
cd ~/rl-fork
bash vlm_study/import_previous.sh
git push origin main
bash vlm_study/setup.sh
nvidia-smi
free -h
df -hT
lsblk -o NAME,SIZE,ROTA,TYPE,MOUNTPOINTS
```

The history-import script fetches the pinned historical commit and merges unrelated histories, preserving the new files. It verifies the old tracked research directories are unchanged. No force push. If GitHub authentication fails, fix your credentials rather than modifying the remote history.

Choose an actual writable local SSD directory with at least 80 GiB free, not tmpfs, and set VLM_STORAGE. No particular SSD mount is assumed.

```bash
read -rp 'Verified writable local SSD directory: ' SSD
export VLM_STORAGE="$SSD/rl-fork-qwen"
bash vlm_study/setup_vlm.sh
```

The model is downloaded once, with its resolved immutable snapshot recorded. The separate inference environment package versions are saved to inference_requirements.lock.txt. If necessary use a compatible existing vLLM installation in that directory; never change the RL venv to accommodate vLLM. The installation is not yet validated against the server's driver. Check the GPU assignments and use only GPUs allocated to you.

## Launch

```bash
cd ~/rl-fork
export TRAIN_GPU=0
export VLM_GPU=1
# List all planned jobs without launching anything:
~/rl500k/venv/bin/python -m vlm_study.queue --suite all --dry-run

# Full queue: start local Qwen, run a GPU probe and smoke checks, then execute jobs serially.
nohup bash vlm_study/start.sh --suite all > vlm_queue.log 2>&1 < /dev/null &
echo "Queue PID: $!"
tail -f vlm_queue.log
```

The script stops rather than killing other users' GPU jobs or silently substituting oracle labels. It checks available RAM before each run and GPU free memory, but no code can guarantee zero OOM. It requires about 90 GiB available system/cgroup RAM for the full 300px RRM runs and a dedicated GPU. The first RRM batch must contain at least 3 usable genuine Qwen labels. Three short smoke runs exercise static, outcome and dynamic paths; they are not reported as full results. The full-batch GPU memory probe uses synthetic tensors only and does not train a policy or contribute any results. A reference-image order check is optional: run vlm_study.reference_check with the local inference server running.

Run only the 300px primary study with --suite main, or only the resolution follow-up with --suite resolution. To restrict a separate exploratory pilot: --suite main --tasks button --methods core_static core_dynamic outcome_sparse --seeds 0 1 2 --steps 50000. A 50k pilot is not a 500k reproduction. Different horizons are stored in different directories. For full study, 96 learned-reward runs × up to 500 pairs × two Qwen calls = up to 96,000 preference requests plus FRM refinement. No speed guarantee; plan for substantial runtime on two GPUs.

A completed job is skipped only if DONE, result.json and recorded code/model provenance match. Failed attempts are preserved under a .failed timestamp and restarted from scratch if the same command is rerun. No mid-run checkpoint recovery. The queue stops on a failed job. Do not update code or model revision mid-study; use a new output directory if either changes.

## Results

vlm_runs/500000steps/full/300px/METHOD/TASK_sSEED/ contains cfg.yaml, launch.json, stdout.log, train.csv, eval.csv, result.json, actor/critic/RRM weights, preference_labels.npz and vlm_audit/ (raw answers and exact sampled images). Dynamic arms also save frm_refinement/. Results are ignored by Git; explicitly archive logs separately.

```bash
~/rl500k/venv/bin/python -m vlm_study.summarize vlm_runs/500000steps/full
```

This exports seed-level and mean/SD tables, raw checkpoint data, and real success/return curves. It only reads completed runs and labels partial seed counts; no fabricated interpolation. Do not present the smoke suite as final evidence.

## Original code and prompt references

- [FRM task and environment prompt assembly](https://github.com/nihx9919/CoRe/blob/d663cabc38e6d6f39ac5e1e4327d94f17f84fa59/FRM/reward_code.py#L73-L91)
- [Button Press environment information](https://github.com/nihx9919/CoRe/blob/d663cabc38e6d6f39ac5e1e4327d94f17f84fa59/envs/env_info/metaworld_button-press-topdown-v2_info.py)
- [VLM prompt templates](https://github.com/nihx9919/CoRe/blob/d663cabc38e6d6f39ac5e1e4327d94f17f84fa59/RRM/prompt.py)
- [RRM cross-entropy and KL loss](https://github.com/nihx9919/CoRe/blob/d663cabc38e6d6f39ac5e1e4327d94f17f84fa59/RRM/reward_model.py#L616-L646)
- [Pinned historical RL-IIITD source](https://github.com/Manaswi2006/RL-IIITD/tree/e361e4767e8a0d43782142f0ac81d9ec3425ab64)

## Visual progress protocol v2 (after all-tie smoke failure)

The first 3k smoke run returned five genuine VLM ties, all frame scores zero; no parser failure. The updated common prompt explicitly includes visually observable task-relevant approach, alignment, grasp and contact as preparatory progress while retaining genuine tie/abstention. This is a documented departure from the original prompt; use the same version for every learned-reward arm/resolution. Queries still use actual policy clips and no simulator label. The full query budget remains 500 pairs and first query at 20k, then every 4k. If fewer than three decisive labels exist, the RRM is not activated and structural-only learning continues until the next scheduled batch. The activation step is recorded; a run that never activates or a dynamic arm that never attempts refinement fails. Smoke horizon is 6k with a smaller query cadence and at least one decisive label; these results are not research endpoints. Original 3k failure remains on disk. No forced preferences or fake labels. The prompt adjustment and adaptive activation require reporting as methodological deviations.

## Primary protocol v3 — original prompts and schedule restored

Supersedes v2 for primary experiments; v2 is preserved in Git history at c90ec419 and is exploratory only. The Qwen adapter now uses the upstream two-stage prompt templates and sampled A/B order, without added progress guidance. First query and reward mixing at 20,000 steps, then every 4,000 steps, 20 pairs per batch, 500 maximum in full runs. Following upstream, zero labels skips model fitting, not mixing; this may mix randomly initialized RRM output before the first valid label. Log both scheduled activation and first fitted step. Runs with no trained RRM are failed, not claimed as learned-reward evidence. Dynamic FRM still uses the adapted Qwen candidate generator, not the exact upstream LLM refinement code; refinement is skipped if no decisive labels exist. The corrected replay weighting, Qwen Q8 model, microbatching, parser validation, separate eval environment and other prior adaptations remain. This is a matched model-substituted experiment, not a full exact replication. The 30k smoke suite uses the genuine 20k warmup, 20-pair batches at 20k/24k/28k, 25k dynamic refinement, 300px, same 200k replay capacity; shortened evaluation and query budget only. Set SMOKE_ONLY=1 to stop after three successful smoke runs. Review raw responses, label retention, and FRM refinement before launching full research queue. No simulator preference fallback.

### Short smoke suite

The v3 smoke horizon is shortened to 26k steps, with 20 pairs at 20k and 24k (40 total), and the dynamic FRM check at 25k. All full-run parameters are unchanged. Smoke success checks execution and nonzero real VLM supervision, not scientific quality or completion of the full suite. The smoke jobs cover Button Press at 300px; other tasks, 128px and long-run resource availability are not certified. If a 30k smoke suite is already running, do not interrupt it merely to apply this change.
