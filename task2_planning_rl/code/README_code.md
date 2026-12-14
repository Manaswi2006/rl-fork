# Model-based RL on top of CoRe

Builds on CoRe (ICML 2026), whose code is in `../CoRe`. Everything here runs with CoRe's Python:
`../CoRe/.venv/bin/python <script>`.

## The idea

- **CoRe:** an LLM writes the reward as Python code, and SAC (model-free RL) learns the task from zero.
- **Problem we found:** CoRe's MetaWorld task files pin every object to one position. The original random
  ranges are commented out. Robots trained this way fail when objects move, and SAC from zero on random
  layouts learns slowly or not at all with the same reward.
- **Ours (main, `--mode plan`): model-based RL in the style of AlphaZero.** Before every move, the agent imagines
  16 futures of 10 moves in the simulator. Each future is scored with CoRe's reward code plus the critic's value
  of its last state, and the agent moves toward the best ones (MPPI, `plan.py`). The RL parts:
  - **Critic:** learned by TD from the real transitions. It extends the planner's view beyond 10 moves.
  - **Policy:** learned by SAC's actor-critic update plus a pull toward the planner's moves, as AlphaZero trains
    its network toward the search. One of the 16 futures follows the policy.
  - **The loop:** a better critic and policy give better planning, which gives better data. This is policy
    iteration: the critic evaluates and the planner improves.

  Because CoRe's reward is code, it scores imagined states exactly, so no reward model has to be learned.
  Closest prior work: LOOP (Sikchi et al. 2021), AlphaZero, TD-MPC.
- **Side experiment (`gated`, `always`):** an LLM-written controller (the coach) that the actor copies, either
  where the critic prefers the coach's action (Q-filter) or everywhere. These runs were stopped at about
  90–110k steps.

## Experiments

All runs use the same settings: random layouts, goal visible, CoRe's saved reward code (no VLM, no success
signal), CoRe's SAC settings and 3 seeds.

| Mode | What it is | Steps |
|---|---|---|
| `scratch` | CoRe's way: SAC from zero | 300k |
| `plan` | ours: planning + RL | 100k |
| `plan --critic_gate` | ours, but the critic scores the futures only while its running correlation with the reward code's scores (over about 100 searches) is positive. Written to `runs_gate/` | 100k |
| `test_planner.py` | the planner alone, no learning | - |
| `eval_layouts.py` | CoRe-style policies trained on the fixed layout (`../CoRe/runs_mac`), tested on random layouts | - |

`plan` runs report three numbers:
- the policy network alone (no planning) during training and at the end, on 100 new layouts,
- the policy with planning on top at the end, on 20 new layouts,
- the planner's simulator cost: 16 × 10 imagined steps per real step.

## Files

| File | What it does |
|---|---|
| `common.py` | Envs with random layouts and a visible goal, coach loading, success rate |
| `plan.py` | The planner: simulator snapshot and restore, MPPI over CoRe's reward plus the critic's value |
| `train.py` | One run (`scratch`, `plan`, `gated`, `always`). Writes `runs/<task>/<mode>/seed<k>/` |
| `launch.py` | Runs a batch side by side |
| `test_planner.py` | Planner alone, written to `results/planner_alone.json` |
| `eval_layouts.py` | Fixed layout vs random layouts for CoRe-style policies, and the coaches alone |
| `gen_coach.py` | Gemini writes a coach and refines it from simulator feedback (side experiment) |
| `summarize.py` | Writes `results/summary.md`, `curves.png` (main), `curves_coach.png` (side) and `search.png` |

## Commands

```
nohup caffeinate -i ../CoRe/.venv/bin/python launch.py --modes plan --extra "--steps 100000" > logs/launch_plan.log 2>&1 &
../CoRe/.venv/bin/python test_planner.py --task peg-insert-side-v2 --episodes 20
../CoRe/.venv/bin/python eval_layouts.py --episodes 100
../CoRe/.venv/bin/python summarize.py
```
