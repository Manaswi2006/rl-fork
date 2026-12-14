# Kaggle runs: 18 training runs for Manaswi's study

**New: 500k matched training-budget study** — see [RUN_500K.md](RUN_500K.md) for four Kaggle queues and the two server-GPU queues. The 200k instructions below are unchanged.

You will run 18 short robot-training experiments on Kaggle's free GPUs and send back 3 zip files. You do not need to
install anything on your own computer or understand the code. Everything happens in a web browser on kaggle.com.

The whole job is 3 Kaggle notebooks (A, B, C). Each one runs 6 experiments by itself in the background for about
4–8 hours. You only spend about 15 minutes per notebook setting it up, plus a few minutes at the end to download
the result.

| Notebook | Run list | Robot task | What it runs | Expected time |
| --- | --- | --- | --- | --- |
| A | `jobs_A.txt` | Button Press | 2 reward types × seeds 3, 4, 5 | 4–8 h |
| B | `jobs_B.txt` | Hammer | 2 reward types × seeds 3, 4, 5 | 4–8 h |
| C | `jobs_C.txt` | Dial Turn | 2 reward types × seeds 0, 1, 2 | 4–8 h |

**Running the 42 Dial Turn / Peg Insert runs on your own GPU instead?** Those are not Kaggle runs: follow
[DIAL_PEG_OWN_GPU.md](DIAL_PEG_OWN_GPU.md).

## What these experiments are (background, optional)

Manaswi's study ([github.com/Manaswi2006/rl-oracle-testing](https://github.com/Manaswi2006/rl-oracle-testing))
compares ways of rewarding a simulated robot arm (MetaWorld tasks such as pressing a button or hammering a nail).
Some cells of her results table have fewer repeats ("seeds") than others. These 18 runs fill in the two simplest
baselines so every cell has the same number of seeds:

- **env_dense**: the robot learns from the simulator's built-in step-by-step reward.
- **env_sparse**: the robot only gets a reward when it finishes the task.

Each run trains a SAC agent (a standard reinforcement-learning algorithm) for 200,000 steps, then tests it on 50
episodes and saves the success rate. The rest of her runs (the heavy ones that need a large AI model or a lot of
memory) run on our university GPU server at the same time. Do not change any settings: the runs must match hers.

## Before you start

1. **A Kaggle account with a verified phone number.** Kaggle only gives GPUs and Internet access to
   phone-verified accounts. Check at [kaggle.com/settings](https://www.kaggle.com/settings) → "Phone verification".
2. **GPU hours.** Kaggle gives about 30 GPU hours per week. The 3 notebooks need up to about 24. You can see how many
   hours you have left in the right-hand panel of any notebook, under "Session options" → GPU quota. If you have less
   than about 16 hours, do only A and B and tell us; C can run elsewhere.

## Step 1: make notebook A

1. Go to [kaggle.com](https://www.kaggle.com), click **Create** (top left) → **New Notebook**.
2. Open the right-hand panel (the small arrow on the right edge if it is hidden). Under **Session options**:
   - **Accelerator**: choose **GPU T4 x2**.
   - **Internet**: switch **On**.
   - **Persistence**: leave as it is.
3. Click the notebook title at the top ("notebook1234…") and rename it to `runs-A`.
4. Delete the example code in the first cell, so the notebook is empty.

## Step 2: add three code cells

Add these three cells, each in its own code cell (click **+ Code** to add a cell). Copy them exactly. The `!` at the
start of a line runs it as a terminal command.

**Cell 1: download this kit**

```
!git clone https://github.com/kanu2704/rl-kaggle-runs.git /kaggle/working/kit
```

**Cell 2: install everything (about 5 minutes)**

```
!bash /kaggle/working/kit/setup.sh
```

**Cell 3: run the 6 experiments of list A, 3 at a time**

```
!bash /kaggle/working/kit/run.sh jobs_A.txt 3
```

## Step 3: check that it works (first notebook only, about 15 minutes)

Before leaving it alone for hours, make sure it starts correctly:

1. Click **Run All** (or run Cell 1, then Cell 2, one by one with the ▶ button).
2. Cell 1 should end without an error.
3. Cell 2 prints `[setup] 1/4`, `2/4`, `3/4`, `4/4`, and its **last line must look like**
   `[setup] OK | torch 2.5.1+cu124 | GPU: Tesla T4`.
   - If it says `GPU: NONE`, the Accelerator is not set to GPU (Step 1.2). Fix it; the notebook restarts; run again.
   - If it fails on `git clone` or `pip`, Internet is off (Step 1.2).
4. Instead of Cell 3, run this quick test once in a new cell (it trains 2 tiny versions of the runs, about 10
   minutes):

   ```
   !KIT_SMOKE=1 bash /kaggle/working/kit/run.sh jobs_A.txt 2
   ```

   It must end with `[run] jobs_A: 2 of 2 runs done`. If it does not, stop and send us a screenshot of the output.
5. **Delete that test cell** afterwards (click the cell → the bin icon), so only Cells 1–3 remain.
6. If you started Cell 3, stop it (the ■ button): the real run happens in Step 4.
7. Stop the interactive session with the **power button** (top right) so it does not use your GPU hours.

## Step 4: run it in the background ("Save Version")

A normal notebook stops when you close the browser. A **saved version** runs on Kaggle's servers by itself for up to
12 hours, even with your laptop off.

1. Click **Save Version** (top right).
2. Choose **Save & Run All (Commit)**. Click **Save**.
3. You can close the tab. To watch progress, open the notebook later and click the version number (or "View
   Active Events" at the bottom left): it shows the output so far, for example
   `[run] pass 1 started runs/stage0/env_dense/button_s3` and later `[run] finished ...`.

The script stops starting new runs after 10 hours and stops everything at 11 h 20 min, so the results are always
saved before Kaggle's 12-hour limit.

## Step 5: notebooks B and C

Do Steps 1, 2 and 4 again, with two changes:

- name the notebooks `runs-B` and `runs-C`;
- in Cell 3 write `jobs_B.txt` (or `jobs_C.txt`) instead of `jobs_A.txt`.

Step 3 (the test) is not needed again. Kaggle usually lets you run a few saved versions at the same time; if it says
you are at your limit, wait until A finishes, then start B, then C.

## Step 6: download the results and send them

When a saved version is finished (the version page says "Successful" or shows the run time):

1. Open the version (notebook page → the version number → **Output** tab).
2. Download **`results_jobs_A.zip`** (or `_B`, `_C`). Each zip is small, a few MB.
3. Check the end of the log: the line `[run] jobs_A: 6 of 6 runs done`. If it says fewer than 6, send the zip anyway
   and tell us the number.
4. Send all 3 zip files to us (Google Drive, WhatsApp document or email).

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `GPU: NONE` or `[run] no GPU` | Session options → Accelerator → GPU T4 x2 |
| `Could not resolve host` or a `pip` / `uv` error in Cell 2 | Session options → Internet → On (needs phone verification) |
| `NOT finished runs/...` | One run failed. The others go on. Send the zip and the last 30 lines of the output |
| Fewer than 6 of 6 after 12 hours | Send the zip; we can run the missing ones elsewhere |
| "GPU quota exceeded" | Stop; tell us how many notebooks finished |

## What is inside this kit (for the curious)

- `setup.sh`: downloads Manaswi's code at the exact version we tested
  (`8df2550`), the CoRe code it is built on (`d663cab`), and installs the same Python packages as our GPU server in
  a separate environment (`/kaggle/working/venv`), so Kaggle's own packages are not changed.
- `run.sh`: runs the lines of one list, a few at a time, with time limits, and zips `runs/` at the end.
- `jobs_A.txt`, `jobs_B.txt`, `jobs_C.txt`: one experiment per line, in Manaswi's own format:
  `<result folder> env=<task> seed=<n> method=<env_dense|env_sparse>`. `jobs_dial_peg.txt` is the own-GPU list
  ([DIAL_PEG_OWN_GPU.md](DIAL_PEG_OWN_GPU.md)). Results land in that folder with her layout
  (`DONE`, `result.json`, `eval.csv`, `train.csv`, `stdout.log`, saved networks).
