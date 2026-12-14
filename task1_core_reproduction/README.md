# Task 1: reproducing CoRe

We re-ran **CoRe** (Ni, Lu and Cai, *Combined Rewards with Vision-Language Model Feedback*, ICML 2026;
[code](https://github.com/nihx9919/CoRe), commit `d663cab`) on the paper's seven MetaWorld tasks, with 3 seeds each,
and added one test the paper does not run: moving the objects to 100 new random layouts.
The full explanation (the paper step by step, our setup, all results and why they differ) is in the report:
[`../reports/CoRe_Task1_Task2_Report.pdf`](../reports/CoRe_Task1_Task2_Report.pdf), Sections 2–8.

## Results in one table

| | Soccer | Sweep Into | Drawer Open | Button Press | Dial Turn | Hammer | Peg Insert | Average |
|---|---|---|---|---|---|---|---|---|
| CoRe, paper (Table 1) | 100 | 97.3 | 100 | 100 | 98.0 | 98.0 | 100 | **99.0** |
| Ours: final test (seeds 0, 1, 2) | 100 (100,100,100) | 67 (100,0,100) | 100 (100,100,100) | 67 (0,100,100) | 100 (100,100,100) | 67 (0,100,100) | 67 (100,100,0) | **81** |
| Ours: mean of last 5 tests | 100 | 67 | 100 | 93 | 100 | 73 | 47 | **83** |
| Ours: 100 new random layouts | 16 | 19 | 90 | 36 | 37 | 54 | 4 | **37** |
| Qwen label agreement with the simulator | 75% | 65% | 87% | 82% | 46% | 64% | 55% | 68% |

Success rate (%). Final test = 10 test episodes at 500k steps (Peg seed 0: 490k). 17 of 21 runs solved their task.
All tables: [`results/core_full.md`](results/core_full.md); new-layout test: [`results/core_layouts.json`](results/core_layouts.json).

## How we ran it

| | Paper | Ours |
|---|---|---|
| Tasks, seeds, steps | 7 MetaWorld tasks, 3 seeds, 500k | same |
| Labels (preference VLM) | Gemini 2.0 Flash | **Qwen3-VL-8B-Instruct**, served locally (Kaggle Peg seed 0: Qwen3-VL-4B) |
| Reward-code refinement (LLM) | GPT-4.1 mini, 4 rounds | **Gemini 3.5 Flash-Lite** (free tier): 12 of 80 server refinements ran, the rest hit the daily quota |
| Label schedule | 20 labels every 4k steps from 20k, max 500 | same |
| Hardware | not stated (2.15 h per run) | IIIT Delhi H100 server, 20 runs (14–20 h each); Kaggle T4, Peg seed 0 (11.1 h) |

Everything else follows the official code and the paper's settings (SAC, segment length 20, 300×300 images, 3-member
reward ensemble, KL weight 5, reward = 0.5·code + 0.5·picture reward).

## What is here

| Path | What it is |
|---|---|
| `code/` | Only the files we changed or added on top of the official CoRe (41 files): `train_kaggle.py` (our training script, `--mode core` = CoRe; it follows `train_CoRe.py` step by step), lossless frame storage (`psvm/frames.py`), the local Qwen server (`kaggle/vlm_server.py`), the fixed answer parser (`RRM/preference_label.py`), keeping the current code when an LLM call fails (`FRM/`), the server launcher `server/run_core.sh`, and the Kaggle scripts. Other modes in `train_kaggle.py` (e.g. P-SVM) belong to an earlier idea and are not part of Task 1. |
| `setup.sh` | Downloads the official CoRe at `d663cab` and copies `code/` on top |
| `results/core_full.md` | All Task 1 tables |
| `results/core_layouts.json` | The 100-new-layouts test, per run (made by `task2_planning_rl/code/eval_core.py`) |
| `results/run_logs/<task>/core/seed<k>/` | Logs of all 21 runs: `config.json`, `eval.jsonl` (every 10k steps), `episodes.jsonl`, `events.jsonl` (label rounds, Qwen agreement, refinements), `done.json`, and the reward code the LLM wrote (`env_iter*_response*.py`, `iter*_messages.json`). Network weights and label images are not included. |

Machine-specific paths inside the logs are replaced by `<server-home>` / `<local-home>`.

## Run it

```bash
bash setup.sh                       # official CoRe + our changes in ./CoRe
pip install -r CoRe/kaggle/requirements.txt
cd CoRe
# one CoRe run (needs a VLM for labels: VLM_BASE_URL / VLM_MODEL, e.g. the local Qwen server kaggle/vlm_server.py;
# and an LLM key for refinement: LLM_* variables, see kaggle/keys.example.env)
python train_kaggle.py --mode core --task hammer-v2 --seed 0
```

On a GPU server with several runs sharing one GPU and one Qwen server, use `server/run_core.sh` (see its header).
