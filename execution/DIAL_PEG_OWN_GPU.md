# Dial Turn + Peg Insert: 42 runs on your own GPU

You will run 42 robot-training experiments for Manaswi's study on your own computer, with one command, and send back
one zip file. You do not need to understand the code. The commands below are typed into a terminal.

| Task | Runs | Methods (3 seeds each: 0, 1, 2) |
| --- | --- | --- |
| Dial Turn | 30 | P-SVM, FACR value, FACR progress, RRM extra, RLF on-policy, RLF high-reward, RLF attack, RLF hybrid, RLF random, RLF disagreement |
| Peg Insert | 12 | P-SVM, RLF hybrid, RLF random, RLF disagreement |

Each run trains a robot arm in the MetaWorld simulator for 200,000 steps, then tests it on 50 episodes. All of them
use camera images of the robot, so each run needs about **14 GB of memory (RAM)** while it trains. Do not change any
settings: the runs must match Manaswi's.

## What you need

- **An NVIDIA GPU on Linux** (Ubuntu is easiest). Windows works through WSL2 (see "Windows" at the end). A Mac
  cannot run these (the code needs NVIDIA's CUDA).
- **The NVIDIA driver**: the command `nvidia-smi` must print your GPU. A recent driver (550 or newer) is safest.
- **`git` and `python3`** (Ubuntu: `sudo apt install git python3 python3-pip`), and Internet for the setup.
- **About 15 GB of free disk** (the Python packages are most of it; the results are under 1 GB).
- **RAM decides how long it takes.** The script runs as many at once as your memory (16 GB per run) and CPU cores
  (2 per run) allow, and prints the number it chose. One run takes very roughly 4–6 hours, so all 42 take about:

  | RAM | runs at once | all 42 runs |
  | --- | --- | --- |
  | 32 GB | 2 | 4–5 days |
  | 64 GB | 4 | 2–3 days |
  | 128 GB or more | 8 | 1–1.5 days |

  If that is too long, tell us before starting: part of the list can run elsewhere.

## Step 1: check the GPU

Open a terminal and run:

```bash
nvidia-smi
```

It should print a table with your GPU's name. If it says "command not found" or "couldn't communicate with the NVIDIA
driver", install the NVIDIA driver first (Ubuntu: `sudo ubuntu-drivers install`, then restart).

## Step 2: download this kit

```bash
mkdir -p ~/rl-runs && cd ~/rl-runs
git clone https://github.com/kanu2704/rl-kaggle-runs.git kit
```

Everything (code, Python packages, results) goes inside `~/rl-runs`.

## Step 3: install (about 5–10 minutes)

```bash
cd ~/rl-runs
bash kit/setup.sh
```

It prints `[setup] 1/4` … `4/4`, and its **last line must look like**
`[setup] OK | torch 2.5.1+cu124 | GPU: NVIDIA GeForce RTX ...` (your GPU's name).

- `GPU: NONE`: the driver is missing or too old (Step 1).
- An error about `pip` / `uv` / `externally-managed-environment`: run `sudo apt install python3-pip`, then
  `bash kit/setup.sh` again.

## Step 4: quick test (about 15–20 minutes)

This trains 2 tiny versions of the runs, to check that everything works before the long run:

```bash
cd ~/rl-runs
KIT_SMOKE=1 bash kit/run.sh jobs_dial_peg.txt 2
```

It must end with `[run] jobs_dial_peg: 2 of 2 runs done`. Its files go to a separate test folder (`runs_smoke`) and are
not part of the results.

If it says `NOT finished`, look at the end of the test's log:

```bash
tail -n 20 ~/rl-runs/rl-oracle-testing/experimentation/runs_smoke/stage5/psvm_noRRM/dial_s0/stdout.log
```

If that mentions **EGL** (for example `Cannot initialize a EGL device display`), the GPU cannot draw the camera
images. Use CPU drawing instead: `sudo apt install libosmesa6`, then repeat the test with `MUJOCO_GL=osmesa` in front:

```bash
MUJOCO_GL=osmesa KIT_SMOKE=1 bash kit/run.sh jobs_dial_peg.txt 2
```

If that works, put `MUJOCO_GL=osmesa` in front of the Step 5 command too. Anything else: send us the 20 lines.

## Step 5: start the real run

This starts all 42 runs in the background, so you can close the terminal:

```bash
cd ~/rl-runs
nohup bash kit/run.sh jobs_dial_peg.txt 8 > dial_peg.log 2>&1 &
```

The `8` is the most runs at once you allow; the script lowers it to what your memory and CPU allow. Check what it
chose:

```bash
head -n 3 ~/rl-runs/dial_peg.log
```

for example `[run] these runs store camera images (...): 8 at a time does not fit in 62 GB / 16 cores, using 3`.

**Keep the computer on and awake** until it finishes (turn off sleep/suspend; plug a laptop in). You can use the
computer normally, but heavy work (games, other GPU jobs) slows the runs down.

## Step 6: check progress (any time)

```bash
tail -n 5 ~/rl-runs/dial_peg.log
ls ~/rl-runs/rl-oracle-testing/experimentation/runs/*/*/*/DONE 2>/dev/null | wc -l
```

The first shows the latest events (`started ...`, `finished ... in 270 min`); the second is how many of the 42 runs
are finished.

**If the computer restarted or the run stopped**, run the Step 5 command again. Finished runs are skipped; runs that
were halfway start again from the beginning.

## Step 7: send the results

When it is done, the log ends with:

```
[run] jobs_dial_peg: 42 of 42 runs done
[run] saved /home/<you>/rl-runs/results_jobs_dial_peg.zip (...)
```

Send `~/rl-runs/results_jobs_dial_peg.zip` (about 0.5–1 GB) to us by Google Drive.

**If you have to stop early**, stop everything, then zip what is finished and send that instead (we will run the
rest elsewhere):

```bash
pkill -f "run.sh jobs_dial_peg"; pkill -f src.common.core_train
cd ~/rl-runs/rl-oracle-testing/experimentation
python3 -c "import shutil; shutil.make_archive('$HOME/rl-runs/results_partial', 'zip', '.', 'runs')"
```

## Windows

Install **WSL2 with Ubuntu** (in PowerShell as administrator: `wsl --install -d Ubuntu`, then restart) and the normal
NVIDIA driver for Windows; `nvidia-smi` inside Ubuntu should then show the GPU. Do every step above inside the Ubuntu
terminal. Drawing camera images through EGL often does not work in WSL2, so use the `MUJOCO_GL=osmesa` version from
Step 4 straight away. WSL2 gets half of the computer's RAM by default, which lowers how many runs fit at once.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `GPU: NONE` or `[run] no GPU` | NVIDIA driver missing or too old: Step 1 |
| `Exception ignored in: ... __del__` followed by `EGLError ... EGL_NOT_INITIALIZED` near the end of a finished run's `stdout.log` | Harmless: the run closing its camera. Nothing to do if the run is counted as finished |
| `EGL` errors and the run is `NOT finished` | Use `MUJOCO_GL=osmesa` (Step 4) |
| `Killed` or the computer freezes | Not enough memory: run again with a smaller number, e.g. `... jobs_dial_peg.txt 1` |
| `NOT finished runs/...` for some runs | The others go on. At the end, send the zip and the last 30 lines of that run's `stdout.log` |
| `No space left on device` | Free some disk space; the setup needs about 15 GB |
