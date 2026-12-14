# Task 2: planning + RL (our method)

Task 1 showed that CoRe's robots learn **one motion for one scene**: trained on one fixed layout with the goal hidden,
they drop from 81% to 37% success when the objects move. Our method trains on **random layouts with the goal
visible** and adds **AlphaZero-style planning**. Full method (every equation, worked examples) and all results:
[`../reports/CoRe_Task1_Task2_Report.pdf`](../reports/CoRe_Task1_Task2_Report.pdf), Sections 9–10.

## The method in short

- **Method 1, planning + RL.** Before every move the robot imagines 16 futures of 10 moves in the simulator, scores
  each with CoRe's reward code plus a learned critic's value of the last state, and moves toward the best ones (MPPI,
  `code/plan.py`). The critic is used only while it ranks the futures like the reward code does (the *gate*). SAC
  learns from the real moves, and the policy is also pulled toward the planner's moves (the AlphaZero copy term).
- **Method 2, + CoRe's VLM reward ("Part B").** Method 1 inside CoRe's reward learning: Qwen3-VL-8B's preference
  labels train CoRe's picture reward, the critic learns the mixed reward, and the planner uses the critic.
- **Upgrade A.** Method 2 where the search also scores the last state of the best futures with the picture reward
  (Button Press and Sweep Into only).
- **Side experiment: the coach.** An LLM-written controller that the policy copies (always, or when the critic
  prefers it).

## Results on new random layouts (success %, mean over seeds)

| Task | CoRe (Task 1 robots) | RL from zero | Method 1: robot / + planning | Method 2: robot / + planning |
|---|---|---|---|---|
| Button Press | 36 | 12 | 59 / 75 | **81 / 92** |
| Hammer | 54 | 50 | 83 / **92** | **92** / 87 |
| Peg Insert | 4 | 0 | 3 / 5 | 2 / 2 |
| Soccer | 16 | 26 | 47 / **83** | 46 / 82 |
| Sweep Into | 19 | 39 | 40 / **100** | 45 / 97 |
| Drawer Open | 90 | 98 | 96 / **100** | **100 / 100** |
| Dial Turn | 37 | **59** | 38 / 38 | 42 / 37 |
| **Average** | 37 | 41 | 52 / 70 | **58 / 71** |

Reward: CoRe and Method 2 use the code + VLM picture reward; RL from zero and Method 1 the code only. Robot alone is
tested on 100 new layouts, with planning on 20. Training: CoRe 500k steps, RL from zero 150k, ours 100k; 3 seeds
(Hammer 5 for RL from zero and Method 1). Upgrade A: Button 87 / 88, Sweep Into 44 / 100 (no clear gain over Method 2).
Per-seed numbers: [`results/summary.md`](results/summary.md).

## What is here

| Path | What it is |
|---|---|
| `code/plan.py` | The planner (MPPI over CoRe's reward code + the critic, the gate, Upgrade A's picture search) |
| `code/train.py` | One run: `--mode plan` (Method 1; add `--critic_gate`), `scratch` (RL from zero), `gated` / `always` (coach) |
| `code/train_vlm.py` | Method 2 (and Upgrade A with `--picture_search`) inside CoRe's reward learning |
| `code/common.py` | Random layouts, visible goal, success rate |
| `code/eval_core.py`, `eval_layouts.py`, `eval_saved.py` | Tests on new layouts (also used for Task 1's CoRe robots) |
| `code/test_planner.py`, `gen_coach.py`, `coaches/` | Planner alone; the LLM-written coaches |
| `code/launch.py`, `code/server/run_plan_vlm.sh`, `code/summarize.py` | Batch launcher, GPU-server launcher, results summary and curves |
| `results/summary.md`, `results/*.png` | All results tables and learning curves |
| `results/runs_main/` | Method 1 first version, RL from zero and coach runs (`<task>/<mode>/seed<k>/`) |
| `results/runs_gate/`, `runs_novalue/` | Method 1 with the gate; Method 1 without the critic |
| `results/runs_vlm/`, `runs_vlm_a/` | Method 2; Upgrade A |

Each run folder has `summary.json` (final results), `eval.jsonl` (every 10k steps) and `episodes.jsonl`; the
VLM runs also `events.jsonl` (label rounds, Qwen agreement). Network weights are not included.

## Run it

The code imports CoRe (`train_kaggle.py`) from a sibling folder `task2_planning_rl/CoRe`:

```bash
bash ../task1_core_reproduction/setup.sh "$PWD/CoRe"   # from task2_planning_rl/
pip install -r CoRe/kaggle/requirements.txt
cd code
python train.py --task hammer-v2 --mode plan --critic_gate --seed 0 --steps 100000      # Method 1
python train.py --task hammer-v2 --mode scratch --seed 0 --steps 150000                 # RL from zero
python train_vlm.py --task hammer-v2 --seed 0 --critic_gate                             # Method 2 (needs a Qwen server)
python summarize.py                                                                      # tables and curves
```

Runs are written next to the code (`code/runs*/`), which is where `summarize.py` looks; the folders in `results/`
are copies of ours.
