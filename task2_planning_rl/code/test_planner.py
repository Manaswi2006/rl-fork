#!/usr/bin/env python3
"""The planner alone (no learning, no critic) with CoRe's reward code, on the same unseen random layouts as
the trained agents' final test. Adds its result to results/planner_alone.json.

  python test_planner.py --task button-press-topdown-v2 --episodes 20
"""
import argparse
import json
import os
import time

import common
import train_kaggle as tk
from plan import Planner
from train import FINAL_LAYOUTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=common.TASKS)
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--horizon', type=int, default=10)
    p.add_argument('--samples', type=int, default=16)
    args = p.parse_args()
    env = common.make_env(args.task, 5)
    planner = Planner(env, tk.load_frm(args.task)[0], horizon=args.horizon, samples=args.samples)
    t0 = time.time()
    sr = common.success_rate(env, planner.act, args.episodes, FINAL_LAYOUTS, planner.reset)
    print(f"{args.task}: planner alone {sr:.0f}% on {args.episodes} layouts ({(time.time() - t0) / 60:.0f} min)", flush=True)
    path = os.path.join(common.HERE, 'results', 'planner_alone.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[args.task] = dict(success=sr, episodes=args.episodes, horizon=args.horizon, samples=args.samples)
    json.dump(res, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main()
