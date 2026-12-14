#!/usr/bin/env python3
"""E1: policies trained the CoRe way (one pinned layout, goal hidden; CoRe/runs_mac) tested on that layout and
on new random layouts. E2: the LLM-written coaches alone on the same random layouts (goal visible, as in train.py).

  python eval_layouts.py --episodes 100

Writes results/layouts.json. For Peg the hole moves too, and CoRe's observation hides it.
"""
import argparse
import json
import os

import torch

import common
import train_kaggle as tk
from common import utils
from train import FINAL_LAYOUTS


def trained_actor(path, obs_dim, act_dim):
    agent = tk.make_agent(obs_dim, act_dim, [-1.0, 1.0], 'cpu')
    agent.actor.load_state_dict(torch.load(path, map_location='cpu'))

    def act(obs, goal):
        with utils.eval_mode(agent):
            return agent.act(obs, sample=False)
    return act


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--modes', nargs='+', default=['frm', 'env_dense', 'frm_svm'])
    args = p.parse_args()
    torch.set_num_threads(1)
    out = {}
    for task in common.TASKS:
        res = out[task] = {}
        if os.path.exists(common.coach_path(task)):
            coach = common.load_coach(common.coach_path(task))
            res['coach'] = dict(fixed=common.success_rate(common.make_env(task, 0, random_layout=False), coach, 5, 0),
                                random=common.success_rate(common.make_env(task, 0), coach, args.episodes, FINAL_LAYOUTS))
            print(f"{task:26s} coach alone          fixed {res['coach']['fixed']:5.0f}%   random {res['coach']['random']:5.0f}%", flush=True)
        for mode in args.modes:
            for seed in range(3):
                path = os.path.join(common.CORE, 'runs_mac', task, mode, f'seed{seed}', 'models', 'actor_500001.pt')
                if not os.path.exists(path):
                    continue
                fixed_env = common.make_env(task, 0, random_layout=False, goal_visible=False)
                act = trained_actor(path, fixed_env.observation_space.shape[0], fixed_env.action_space.shape[0])
                r = res[f'{mode}/seed{seed}'] = dict(
                    fixed=common.success_rate(fixed_env, act, 5, 0),
                    random=common.success_rate(common.make_env(task, 0, goal_visible=False), act, args.episodes, FINAL_LAYOUTS))
                print(f"{task:26s} {mode:10s} seed{seed}       fixed {r['fixed']:5.0f}%   random {r['random']:5.0f}%", flush=True)
    os.makedirs(os.path.join(common.HERE, 'results'), exist_ok=True)
    json.dump(dict(episodes=args.episodes, results=out), open(os.path.join(common.HERE, 'results', 'layouts.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
