#!/usr/bin/env python3
"""CoRe's full method (FRM + RRM, run on the GPU server or Kaggle) tested on its own fixed layout and on new
random layouts, as eval_layouts.py does for the Mac runs.

  python eval_core.py --runs ~/Downloads/server_runs ~/Downloads/runs --episodes 100

Uses each finished run's final actor (<runs>/<task>/core/seed<k>/models/actor_<steps>.pt, steps from done.json).
Writes results/core_layouts.json.
"""
import argparse
import glob
import json
import os

import torch

import common
from eval_layouts import trained_actor
from train import FINAL_LAYOUTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--episodes', type=int, default=100)
    args = p.parse_args()
    torch.set_num_threads(1)
    out = {}
    for runs in args.runs:
        for d in sorted(glob.glob(os.path.join(os.path.expanduser(runs), '*', 'core', 'seed*'))):
            if not os.path.exists(os.path.join(d, 'done.json')):
                continue
            task, seed = d.split(os.sep)[-3], os.path.basename(d)
            steps = int(json.load(open(os.path.join(d, 'done.json')))['steps'])
            path = os.path.join(d, 'models', f'actor_{steps}.pt')
            fixed_env = common.make_env(task, 0, random_layout=False, goal_visible=False)
            act = trained_actor(path, fixed_env.observation_space.shape[0], fixed_env.action_space.shape[0])
            r = out.setdefault(task, {})[seed] = dict(
                source=path, fixed=common.success_rate(fixed_env, act, 5, 0),
                random=common.success_rate(common.make_env(task, 0, goal_visible=False), act, args.episodes, FINAL_LAYOUTS))
            print(f"{task:26s} core {seed}   fixed {r['fixed']:5.0f}%   random {r['random']:5.0f}%", flush=True)
    os.makedirs(os.path.join(common.HERE, 'results'), exist_ok=True)
    json.dump(dict(episodes=args.episodes, results=out), open(os.path.join(common.HERE, 'results', 'core_layouts.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
