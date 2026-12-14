#!/usr/bin/env python3
"""Final test for runs that were stopped before the end (no summary.json): their last saved actor
(models/actor_latest.pt, saved at every evaluation) on the same 100 new layouts and on CoRe's fixed layout.

  python eval_saved.py

Writes results/saved_eval.json, keyed task/mode/seed.
"""
import glob
import json
import os

import torch

import common
import train_kaggle as tk
from common import utils
from train import FINAL_LAYOUTS


def main():
    torch.set_num_threads(1)
    out_path = os.path.join(common.HERE, 'results', 'saved_eval.json')
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for d in sorted(glob.glob(os.path.join(common.HERE, 'runs', '*', '*', 'seed*'))):
        task, mode, seed = d.split(os.sep)[-3:]
        actor = os.path.join(d, 'models', 'actor_latest.pt')
        if os.path.exists(os.path.join(d, 'summary.json')) or not os.path.exists(actor):
            continue
        evals = [json.loads(l) for l in open(os.path.join(d, 'eval.jsonl')) if l.strip()]
        env = common.make_env(task, 0)
        agent = tk.make_agent(env.observation_space.shape[0], env.action_space.shape[0], [-1.0, 1.0], 'cpu')
        agent.actor.load_state_dict(torch.load(actor, map_location='cpu'))

        def act(obs, goal):
            with utils.eval_mode(agent):
                return agent.act(obs, sample=False)
        res = dict(step=evals[-1]['step'], final_random_success=common.success_rate(env, act, 100, FINAL_LAYOUTS),
                   final_fixed_layout_success=common.success_rate(common.make_env(task, 0, random_layout=False), act, 5, 0))
        out[f'{task}/{mode}/{seed}'] = res
        print(task, mode, seed, res, flush=True)
        json.dump(out, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    main()
