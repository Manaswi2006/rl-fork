# RL-fork — real-VLM matched CoRe study

**New study: [protocol and IIITD launch instructions](vlm_study/README.md).** The code in this folder uses genuine local Qwen3-VL preferences, not scripted simulator labels. It retains the original visual CNN ensemble, preference CE and frame-importance KL, tests static and dynamically refined FRM, and corrects the legacy reward-storage discrepancy.

The historical RL-IIITD snapshot is pinned to `e361e4767e8a0d43782142f0ac81d9ec3425ab64`. To import its entire Git history and files into this repository, run `bash vlm_study/import_previous.sh` from a fresh clone, then `git push origin main`. Until that import is pushed, the old study links below resolve in the [source repository](https://github.com/Manaswi2006/RL-IIITD/tree/e361e4767e8a0d43782142f0ac81d9ec3425ab64). No old results are presented as new VLM results.

---

# RL-IIITD — Outcome-anchored reinforcement learning

Course research project: investigating whether simpler outcome rewards can replace CoRe's LLM-generated formal reward and whether visual-language feedback can remove privileged reward supervision.

## Course project: Task 1 and Task 2

| Task | What | Code and results | Report |
|---|---|---|---|
| Task 1 | Reproducing CoRe on its 7 MetaWorld tasks (3 seeds, 500k steps) and testing the robots on 100 new object layouts | [task1_core_reproduction](task1_core_reproduction/) | [PDF](reports/CoRe_Task1_Task2_Report.pdf), Sections 2–8 |
| Task 2 | Our planning + RL method (AlphaZero-style search with CoRe's reward code and a learned critic), with and without CoRe's VLM reward | [task2_planning_rl](task2_planning_rl/) | [PDF](reports/CoRe_Task1_Task2_Report.pdf), Sections 9–10 |

LaTeX source of the report: [reports/latex](reports/latex/). These folders are separate from the studies below.

## Research overview

| Study | Question | Evidence |
|---|---|---|
| I. Reward design | Can binary task outcomes replace a formal reward module (FRM)? | [Research report](experimentation/reports/FINAL_RESEARCH_REPORT.md), [historical results](experimentation/results/aggregate/summary_final.csv) |
| II. Visual outcome verification | Can a frozen vision-language model provide a useful success reward without simulator reward labels? | [VLM report](experimentation/reports/VLM_OUTCOME_REPORT.md), [per-seed results](experimentation/results/vlm/stage6_7_per_seed.json) |
| III. Extended comparison | How do the reward methods compare at 500,000 steps across four manipulation tasks? | [Execution protocol](execution/RUN_500K.md), [experimental status and limitations](docs/EXPERIMENT_STATUS.md) |

### Study I: reward-design feasibility

We retain state-based SAC and a learned visual reward model (RRM), replacing the static released FRM with a per-step simulator success flag. The RRM is supervised by an environment-reward-based scripted preference teacher with 15% symmetric label noise, **not real VLM preferences**. The original adapted CoRe baseline uses the same teacher.

The earlier 200k experiments also evaluate visitation matching (P-SVM), counterfactual action guidance (FACR), and reward repair through verified counterexamples (RLF). Negative results are retained.

### Study II: actual vision-language model

Qwen3-VL-8B-Instruct provides episode-level success verdicts from rendered images. Offline label quality and in-loop policy learning were evaluated separately. The report documents transfer to unseen task images, poor pairwise preference accuracy and increasing false positives as policies exploit verifier errors. VLM-only outcome arms use no privileged reward signal for policy updates, but the SAC policy still consumes state observations. Other VLM arms retain a privileged scripted RRM teacher.

### Study III: 500k comparison

Completed matrix: four tasks (Button Press, Hammer, Dial Turn, Peg Insert), five methods (adapted CoRe, Outcome Sparse + RRM, RRM only, environment dense, environment sparse), three seeds each. All 60 primary runs completed (38 A100, 22 IIITD; 30 million training steps). See the [500k results and interpretation](experimentation/results/stage500k/README.md), [all 60 seed results](experimentation/results/stage500k/seed_results.csv), and [seed averages](experimentation/results/stage500k/seed_averaged.csv). The archived 200k and 500k studies must not be mixed as if they used identical budgets or software environments.

### Final 500k results

| Method | Button | Hammer | Dial | Peg | Macro mean |
|---|---:|---:|---:|---:|---:|
| outcome_sparse | 100.0 ± 0.0 | 66.7 ± 57.7 | 100.0 ± 0.0 | 0.0 ± 0.0 | 66.7 |
| core | 33.3 ± 57.7 | 33.3 ± 57.7 | 33.3 ± 57.7 | 0.0 ± 0.0 | 25.0 |
| rrm_only | 33.3 ± 57.7 | 0.0 ± 0.0 | 33.3 ± 57.7 | 0.0 ± 0.0 | 16.7 |
| env_dense | 100.0 ± 0.0 | 100.0 ± 0.0 | 33.3 ± 57.7 | 100.0 ± 0.0 | 83.3 |
| env_sparse | 100.0 ± 0.0 | 66.7 ± 57.7 | 100.0 ± 0.0 | 0.0 ± 0.0 | 66.7 |

Mean ± sample SD (%), three seeds per task/method. Outcome Sparse matches Env Sparse at final success; the added value of RRM remains unresolved. The 500k checkpoint curves are not yet archived here.

## Repository layout

```text
RL-IIITD/
├── experimentation/
│   ├── src/                  # SAC training and reward methods
│   │   ├── common/           # training loop, scripted RRM, reward interface
│   │   ├── psvm/             # outcome-sparse control and visitation matching
│   │   ├── facr/             # counterfactual action guidance
│   │   ├── falsification/    # reward-model repair
│   │   └── vlm/              # visual verdict, client and RND
│   ├── configs/              # shared hyperparameters
│   ├── scripts/              # analysis, aggregation, VLM experiments
│   ├── tests/                # unit tests
│   ├── jobs_stage*.txt       # historical experiment definitions
│   ├── reports/              # reports and reproducibility notes
│   └── results/              # selected historical result summaries
├── execution/                # 500k and Kaggle runners, setup and queues
├── src/                      # earlier CPU feasibility experiments
├── tests/                    # early feasibility tests
├── docs/                     # project status, provenance and navigation
└── archive/                  # original CI configurations, not active
```

## Quick start

For the historical 200k research implementation, use Linux, NVIDIA CUDA and headless EGL:

```bash
git clone https://github.com/Manaswi2006/RL-IIITD.git
cd RL-IIITD/experimentation
bash reproduce.sh
```

This original setup fetches the pinned upstream CoRe code and installs its historical dependency environment, then runs tests and a short smoke experiment. Review it before launching on a shared machine.

After setup, an example Outcome Sparse run:

```bash
source .venv/bin/activate
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$PWD"
python -m src.common.core_train method=ext ext_name=outcome \
  env=metaworld_dial-turn-v2 seed=0 num_train_steps=200000 \
  run_id=outcome_dial_s0 run_dir=runs/example/outcome_dial_s0
```

The default configuration is [common.yaml](experimentation/configs/common.yaml). For the 500k software environment use the separate [execution kit](execution/RUN_500K.md), which deliberately fetches the original pinned repository and uses its own virtual environment. Do not launch archived queues on occupied GPUs.

The real-VLM episode outcome study requires a separate local OpenAI-compatible Qwen inference server; see [experimentation README](experimentation/README.md) and [VLM report](experimentation/reports/VLM_OUTCOME_REPORT.md). The offline pairwise VLM evaluation is not connected to online RRM training in this snapshot.

## Results and provenance

- [Full original results and figures (pinned source)](https://github.com/Manaswi2006/rl-oracle-testing/tree/8df2550274f140ceafed458e01fbf77001eaf7bd/experimentation)
- [Original research PDF](https://github.com/Manaswi2006/rl-oracle-testing/blob/8df2550274f140ceafed458e01fbf77001eaf7bd/experimentation/reports/FINAL_RESEARCH_REPORT.pdf)
- [Original VLM PDF](https://github.com/Manaswi2006/rl-oracle-testing/blob/8df2550274f140ceafed458e01fbf77001eaf7bd/experimentation/reports/VLM_OUTCOME_REPORT.pdf)
- [Source versions and data notes](docs/PROVENANCE.md)
- [Limitations and experimental status](docs/EXPERIMENT_STATUS.md)

## Important limitations

This is an adapted CoRe study, not an exact reproduction of published CoRe. The FRM is static, the preference teacher in Study I/III is privileged, and the upstream replay-relabeling convention can apply the FRM mixture weight twice for affected samples. A weight-matched control is required for a clean causal claim. The VLM verifier's offline accuracy does not establish robustness under RL optimisation. Small seed counts limit statistical conclusions.

## Attribution

Based on [CoRe](https://github.com/nihx9919/CoRe), pinned at `d663cabc38e6d6f39ac5e1e4327d94f17f84fa59`. Upstream is fetched separately rather than presented as original project code. See the original [reproducibility notes](experimentation/reports/REPRODUCIBILITY.md) for methodological deviations.
