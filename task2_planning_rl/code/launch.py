#!/usr/bin/env python3
"""Run a batch of train.py runs side by side (one CPU thread each); runs that already finished are skipped.

  nohup caffeinate -i ../CoRe/.venv/bin/python launch.py --tasks hammer-v2 --modes scratch gated > logs/launch.log 2>&1 &
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['button-press-topdown-v2', 'hammer-v2', 'peg-insert-side-v2']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', nargs='+', default=TASKS)
    p.add_argument('--modes', nargs='+', default=['scratch', 'gated', 'always'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--out', default=os.path.join(HERE, 'runs'))
    p.add_argument('--extra', default='', help='more train.py arguments, e.g. "--steps 200000"')
    args = p.parse_args()

    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    # logs of a second output folder (e.g. runs_weak_coach) get its name as a prefix
    prefix = '' if os.path.abspath(args.out) == os.path.join(HERE, 'runs') else os.path.basename(os.path.abspath(args.out)) + '_'
    procs = []
    for task, mode, seed in itertools.product(args.tasks, args.modes, args.seeds):
        if os.path.exists(os.path.join(args.out, task, mode, f'seed{seed}', 'summary.json')):
            print('already done:', task, mode, seed, flush=True)
            continue
        log = open(os.path.join(HERE, 'logs', f'{prefix}{task}_{mode}_s{seed}.log'), 'a')
        cmd = [sys.executable, '-W', 'ignore', os.path.join(HERE, 'train.py'), '--task', task, '--mode', mode,
               '--seed', str(seed), '--out', args.out] + args.extra.split()
        procs.append((f'{task} {mode} s{seed}', subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)))
        print('started:', ' '.join(cmd[3:]), flush=True)
    start = time.time()
    for name, proc in procs:
        code = proc.wait()
        print(f'finished ({code}) after {(time.time() - start) / 3600:.1f} h:', name, flush=True)


if __name__ == '__main__':
    main()
