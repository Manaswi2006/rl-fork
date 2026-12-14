| Task | Method | Seeds | Trained to | Success now (last eval, mean) | Final, 100 new layouts (policy alone) | Final with planning | Steps to 80% |
|---|---|---|---|---|---|---|---|
| Button | Planner alone (no learning) | - | - | - | - | 65% | - |
| Button | Coach alone (no learning) | - | - | - | - | 100% | - |
| Button | Ours: planning + RL | 3 | 100k | 2% | 0% (1, 0, 0) | 0% (0, 0, 0) | not yet, not yet, not yet |
| Button | Ours, critic only while it agrees with the reward | 3 | 100k | 53% | 59% (31, 82, 63) | 75% (45, 100, 80) | 20k, 30k, 30k |
| Button | Ours, planner without the critic | 3 | 100k | 50% | 59% (52, 60, 66) | same as planner alone | not yet, not yet, 80k |
| Button | Ours + VLM: critic also learns CoRe's VLM reward | 3 | 100k | 83% | 81% (49, 95, 99) | 92% (80, 95, 100) | 60k, 40k, 20k |
| Button | CoRe's way: RL from zero | 3 | 150k | 8% | 12% (29, 5, 1) | - | not yet, not yet, not yet |
| Button | Coach, critic decides when to copy | 3 | 110k | 82% | 76% (98, 100, 29) | - | 10k, 20k, 10k |
| Button | Coach, always copy | 3 | 110k | 100% | 100% (100, 100, 100) | - | 10k, 10k, 10k |
| Hammer | Planner alone (no learning) | - | - | - | - | 65% | - |
| Hammer | Coach alone (no learning) | - | - | - | - | 36% | - |
| Hammer | Ours: planning + RL | 5 | 100k | 76% | 85% (81, 87, 81, 85, 91) | 92% (80, 100, 90, 100, 90) | 30k, 70k, not yet, 40k, 90k |
| Hammer | Ours, critic only while it agrees with the reward | 5 | 91k | 69% | 83% (86, 85, 91, 73, 82) | 92% (100, 95, 90, 95, 80) | 40k, 30k, 60k, 60k, not yet |
| Hammer | Ours, planner without the critic | 5 | 100k | 55% | 56% (43, 57, 50, 48, 83) | same as planner alone | not yet, 30k, 90k, not yet, not yet |
| Hammer | Ours + VLM: critic also learns CoRe's VLM reward | 3 | 100k | 87% | 92% (91, 93, 91) | 87% (90, 80, 90) | 30k, 50k, 70k |
| Hammer | CoRe's way: RL from zero | 5 | 150k | 40% | 50% (1, 96, 78, 0, 76) | - | not yet, 100k, 90k, not yet, not yet |
| Hammer | Coach, critic decides when to copy | 3 | 100k | 43% | 50% (74, 51, 25) | - | not yet, not yet, not yet |
| Hammer | Coach, always copy | 3 | 100k | 18% | 35% (21, 42, 41) | - | not yet, not yet, not yet |
| Peg Insert | Planner alone (no learning) | - | - | - | - | 15% | - |
| Peg Insert | Coach alone (no learning) | - | - | - | - | 92% | - |
| Peg Insert | Ours: planning + RL | 3 | 100k | 2% | 2% (0, 1, 5) | 3% (5, 0, 5) | not yet, not yet, not yet |
| Peg Insert | Ours, critic only while it agrees with the reward | 3 | 100k | 5% | 3% (1, 0, 9) | 5% (15, 0, 0) | not yet, not yet, not yet |
| Peg Insert | Ours, planner without the critic | 3 | 100k | 0% | 0% (0, 0, 0) | same as planner alone | not yet, not yet, not yet |
| Peg Insert | Ours + VLM: critic also learns CoRe's VLM reward | 3 | 100k | 3% | 2% (3, 3, 1) | 2% (0, 0, 5) | not yet, not yet, not yet |
| Peg Insert | CoRe's way: RL from zero | 3 | 140k | 0% | 0% (0, 0, 0) | - | not yet, not yet, not yet |
| Peg Insert | Coach, critic decides when to copy | 3 | 90k | 38% | 29% (23, 34, 29) | - | not yet, not yet, not yet |
| Peg Insert | Coach, always copy | 3 | 90k | 38% | 32% (25, 35, 35) | - | not yet, not yet, not yet |
| Soccer | Planner alone (no learning) | - | - | - | - | 95% | - |
| Soccer | Ours: planning + RL | 3 | 100k | 45% | 44% (36, 47, 49) | 58% (55, 55, 65) | not yet, not yet, not yet |
| Soccer | Ours, critic only while it agrees with the reward | 3 | 100k | 47% | 47% (47, 53, 42) | 83% (85, 85, 80) | not yet, not yet, not yet |
| Soccer | Ours, planner without the critic | 3 | 100k | 47% | 50% (49, 52, 49) | same as planner alone | not yet, not yet, not yet |
| Soccer | Ours + VLM: critic also learns CoRe's VLM reward | 3 | 100k | 47% | 46% (40, 45, 52) | 82% (80, 80, 85) | not yet, not yet, not yet |
| Soccer | CoRe's way: RL from zero | 3 | 150k | 30% | 26% (31, 25, 21) | - | not yet, not yet, not yet |
| Sweep Into | Planner alone (no learning) | - | - | - | - | 100% | - |
| Sweep Into | Ours: planning + RL | 3 | 100k | 57% | 50% (38, 48, 65) | 100% (100, 100, 100) | not yet, not yet, not yet |
| Sweep Into | Ours, critic only while it agrees with the reward | 3 | 100k | 53% | 40% (39, 46, 36) | 100% (100, 100, 100) | not yet, not yet, not yet |
| Sweep Into | Ours, planner without the critic | 3 | 100k | 52% | 44% (47, 45, 40) | same as planner alone | not yet, not yet, not yet |
| Sweep Into | Ours + VLM: critic also learns CoRe's VLM reward | 3 | 100k | 53% | 45% (37, 54, 45) | 97% (90, 100, 100) | not yet, not yet, not yet |
| Sweep Into | CoRe's way: RL from zero | 3 | 150k | 43% | 39% (55, 28, 33) | - | not yet, not yet, 130k |
| Drawer Open | Planner alone (no learning) | - | - | - | - | 100% | - |
| Drawer Open | Ours: planning + RL | 3 | 100k | 100% | 100% (100, 100, 100) | 100% (100, 100, 100) | 10k, 10k, 10k |
| Drawer Open | Ours, critic only while it agrees with the reward | 3 | 100k | 95% | 96% (100, 100, 87) | 100% (100, 100, 100) | 10k, 10k, 10k |
| Drawer Open | Ours, planner without the critic | 3 | 100k | 97% | 100% (100, 99, 100) | same as planner alone | 10k, 10k, 10k |
| Drawer Open | Ours + VLM: critic also learns CoRe's VLM reward | 3 | 100k | 100% | 100% (100, 100, 100) | 100% (100, 100, 100) | 10k, 10k, 20k |
| Drawer Open | CoRe's way: RL from zero | 3 | 150k | 100% | 98% (100, 100, 95) | - | 60k, 40k, 30k |
| Dial Turn | Planner alone (no learning) | - | - | - | - | 0% | - |
| Dial Turn | Ours: planning + RL | 3 | 100k | 35% | 40% (61, 13, 45) | 38% (70, 15, 30) | not yet, not yet, not yet |
| Dial Turn | Ours, critic only while it agrees with the reward | 3 | 100k | 38% | 38% (57, 11, 47) | 38% (85, 10, 20) | not yet, not yet, not yet |
| Dial Turn | Ours, planner without the critic | 3 | 100k | 2% | 11% (7, 6, 20) | same as planner alone | not yet, not yet, not yet |
| Dial Turn | Ours + VLM: critic also learns CoRe's VLM reward | 3 | 100k | 38% | 42% (51, 23, 51) | 37% (35, 5, 70) | not yet, not yet, not yet |
| Dial Turn | CoRe's way: RL from zero | 3 | 150k | 57% | 59% (58, 68, 52) | - | 130k, 40k, not yet |
