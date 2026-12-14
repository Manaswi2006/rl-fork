# Task 1: CoRe's full method (FRM + RRM), our reproduction on all 7 MetaWorld tasks

Runs: 7 tasks x seeds 0–2, 500k steps each, CoRe's settings (20 labels every 4k steps from step 20k, at most 500).
All on the IIIT Delhi GPU server with Qwen3-VL-8B labels, except Peg seed 0 (Kaggle, Qwen3-VL-4B labels).
Reward-code refinement by Gemini 3.5 Flash-Lite. New-layout test: `eval_core.py` (results/core_layouts.json).
Per-run numbers below come from each run's eval.jsonl, episodes.jsonl and events.jsonl.

## On CoRe's fixed layout (the paper's setup)

| Method | Soccer | Sweep Into | Drawer Open | Button | Dial Turn | Hammer | Peg Insert | Average |
|---|---|---|---|---|---|---|---|---|
| CoRe, paper (Table 1) | 100 | 97.3 | 100 | 100 | 98.0 | 98.0 | 100 | 99.0 |
| CoRe, ours: final robot (5 tries per seed) | 100 (100, 100, 100) | 67 (100, 0, 100) | 100 (100, 100, 100) | 67 (0, 100, 100) | 100 (100, 100, 100) | 67 (0, 100, 100) | 67 (100, 100, 0) | 81 |
| CoRe, ours: average of the last 5 tests (460k–500k) | 100 (100, 100, 100) | 67 (100, 0, 100) | 100 (100, 100, 100) | 93 (80, 100, 100) | 100 (100, 100, 100) | 73 (20, 100, 100) | 47 (40, 100, 0) | 83 |
| CoRe, ours: last 50 training episodes | 100 (100, 100, 100) | 60 (92, 0, 88) | 100 (100, 100, 100) | 97 (90, 100, 100) | 100 (100, 100, 100) | 69 (6, 100, 100) | 60 (80, 100, 0) | 84 |

17 of 21 runs solved their task (at least 80% in the last 5 tests). The 4 that did not: Sweep seed 1, Hammer seed 0,
Peg seed 2 (never learned it reliably) and Peg seed 0 (Kaggle, 40%: it switched between 0% and 100% at the end).
Button seed 0 scored 100% at 460k–490k, then failed the final test at 500k. Peg seed 0's last test is at 490k.

The paper's Table 2 ablation "FRM0" (the first reward code, no refinement, no RRM) is a useful second reference
for the 4 new tasks, because their reward code was never refined (next section): Soccer 100, Sweep 36, Drawer 100,
Dial 34.7. Ours (almost always that same first reward code, plus the RRM): Soccer 100, Sweep 67, Drawer 100, Dial 100.

## When objects move (100 new random layouts, same final robots)

| | Soccer | Sweep Into | Drawer Open | Button | Dial Turn | Hammer | Peg Insert |
|---|---|---|---|---|---|---|---|
| CoRe, ours: fixed layout → new layouts | 100 → 16 (15, 11, 23) | 67 → 19 (35, 6, 15) | 100 → 90 (83, 98, 89) | 67 → 36 (0, 50, 57) | 100 → 37 (53, 29, 29) | 67 → 54 (18, 62, 83) | 67 → 4 (2, 10, 0) |
| Ours (Task 2, gate), robot alone, 100k steps | 47 | 40 | 96 | 59 | 38 | 83 | 3 |
| Ours (Task 2, gate), robot + planning | 83 | 100 | 100 | 75 | 38 | 92 | 5 |

CoRe hides the goal from the robot and trains on one fixed layout. Task 2 trains on random layouts with the goal
visible. Only Drawer Open stays high for CoRe: the drawer barely moves between layouts.
Task 2 Hammer uses 5 seeds; all other cells use 3.

## Labels, VLM agreement and reward code

| Run | Labels kept (of 500) | Qwen agrees with the simulator | Reward-code refinements that ran (of 4) |
|---|---|---|---|
| Soccer 0 / 1 / 2 | 298 / 245 / 289 | 79% / 72% / 74% | 0 / 0 / 0 |
| Sweep Into 0 / 1 / 2 | 297 / 140 / 159 | 61% / 73% / 68% | 0 / 0 / 0 |
| Drawer Open 0 / 1 / 2 | 264 / 247 / 234 | 86% / 88% / 86% | 0 / 0 / 0 |
| Button 0 / 1 / 2 | 194 / 157 / 175 | 80% / 90% / 77% | 1 / 2 / 2 |
| Dial Turn 0 / 1 / 2 | 215 / 161 / 195 | 49% / 47% / 43% | 1 / 0 / 0 |
| Hammer 0 / 1 / 2 | 231 / 280 / 230 | 65% / 59% / 68% | 1 / 1 / 2 |
| Peg 0 (Kaggle, 4B) / 1 / 2 | 303 / 267 / 262 | 52% / 63% / 50% | 4 / 1 / 1 |

Per task, weighted by labels kept: Drawer 87%, Button 82%, Soccer 75%, Sweep 65%, Hammer 64%, Peg 55%
(56% without the Kaggle 4B run), Dial 46%.

"Agrees" is the share of kept labels that match the simulator's true preference, from each label round's
`vlm_acc` in events.jsonl weighted by the labels that round added. Labels Qwen marked "can't tell" are dropped, as
in CoRe. On the server, 68 of 80 planned refinements failed because the free Gemini daily quota ran out (HTTP 429).
11 of the 12 runs of the 4 new tasks kept the first reward code for the whole run (Dial seed 0 got one refinement).
