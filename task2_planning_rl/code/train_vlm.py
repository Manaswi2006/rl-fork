#!/usr/bin/env python3
"""Ours + VLM: train.py's plan mode inside CoRe's own training loop (train_kaggle.py, mode core), so the
VLM's feedback reaches the planning. As in CoRe, from step 20k a VLM (Qwen on the GPU server) compares pairs
of short robot videos every 4k steps, an image reward model (RRM) learns from its answers, and SAC learns from
0.5 x reward code + 0.5 x RRM. As in train.py's plan mode, every action comes from the search (plan.py) on
random layouts with the goal visible, and the actor is trained toward the search's actions.

The imagined futures are scored by the reward code only (drawing every imagined step for the RRM would be far
too slow); the VLM's part reaches the search through the critic, which learns the full reward and scores the
end of every future, as AlphaZero's value network does. The reward code stays CoRe's saved one (no LLM
refinement), as in the other Task 2 versions, so the only change from them is the VLM-trained reward.
With --picture_search (Upgrade A) the search also pictures the last imagined state of its best futures and adds
alpha x the RRM's reward, so the VLM-trained reward reaches the search directly too (at most --picture_max
pictures per move, none while no future moves the objects differently: see plan.py).

  python train_vlm.py --task hammer-v2 --seed 0 --critic_gate        (VLM from VLM_BASE_URL / VLM_MODEL)
  python train_vlm.py --task hammer-v2 --seed 0 --critic_gate --labels scripted --set num_pre_steps=1500 ...
                                                                     (test without a VLM: true preferences)

  python train_vlm.py --task button-press-topdown-v2 --seed 0 --critic_gate --picture_search   (Upgrade A)

Writes <out>/<task>/plan/seed<k>/ in train.py's format (eval.jsonl: success on unseen random layouts every 10k
steps; summary.json), plus CoRe's events.jsonl (label rounds, VLM agreement with the simulator) and done.json.
"""
import argparse
import json
import os
import shutil
import sys
import time

# drawing must be set up before MuJoCo is imported (by common): headless EGL on the Linux server
os.environ.setdefault('MUJOCO_GL', 'egl' if sys.platform.startswith('linux') else 'glfw')
if os.environ['MUJOCO_GL'] in ('egl', 'osmesa'):
    os.environ.setdefault('PYOPENGL_PLATFORM', os.environ['MUJOCO_GL'])
os.environ.setdefault('PSVM_SAVE_VLM_VIDEOS', '0')

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import common  # noqa: E402
from common import utils  # noqa: E402
import train_kaggle as tk  # noqa: E402
from plan import Planner  # noqa: E402
from train import EVAL_LAYOUTS, FINAL_LAYOUTS, guided_actor_update  # noqa: E402


class PlanRun(tk.Run):
    """CoRe's run (reward code + RRM from VLM labels) that acts by planning and trains its actor toward the plans."""
    def __init__(self, args, cfg, run_dir):
        super().__init__(args, cfg, run_dir)
        os.makedirs(os.path.join(run_dir, 'models'), exist_ok=True)
        # random layouts with the goal visible, as in train.py (CoRe: one fixed layout, goal hidden)
        self.env = common.make_env(args.task, args.seed)
        self.eval_env = common.make_env(args.task, args.seed + 1000)
        self.planner = Planner(self.env, self.frm, args.plan_horizon, args.plan_samples, seed=args.seed,
                               gate=args.critic_gate)
        self.planner.draw, self.planner.score = (lambda: self.draw(self.env)), self.picture_rewards
        self.planner.picture_max = args.picture_max
        self.trust = []  # per actor update: share of the batch where the critic preferred the search's action
        self.goal = None

    def on_episode_start(self):
        self.goal = common.target_pos(self.env)
        self.planner.reset()
        if self.step >= self.args.value_from:  # the critic scores the search's end states once it has learned a bit
            self.planner.agent = self.agent

    def choose_action(self, obs):
        self.planner.reward_scale = 1.0 - self.alpha  # the reward code's share of the reward SAC learns from
        self.planner.picture_weight = self.alpha if self.args.picture_search else 0.0  # 0 until the RRM exists
        return self.planner.act(obs, self.goal)

    def draw(self, env):
        """CoRe's picture of the simulator's current state, as the RRM sees it."""
        return tk.render_frame(env, self.task, self.cfg['image_size'])

    def picture_rewards(self, pictures):
        """Upgrade A: the RRM's reward for each imagined end state (CoRe's rrm_reward, for a batch)."""
        x = np.stack(pictures).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        self.RRM.eval()
        r = self.RRM.r_hat_batch(x)
        self.RRM.train()
        return np.asarray(r, dtype=np.float64).reshape(-1)

    def update_agent(self):
        """train.py's update in plan mode; the action stored in the replay buffer is the search's action."""
        a = self.agent
        obs, act, rew, next_obs, _, not_done_no_max = self.replay.sample(a.batch_size)
        a.update_critic(obs, act, rew, next_obs, not_done_no_max, tk.NullLogger(), self.step, False)
        if self.step % a.actor_update_frequency == 0:
            self.trust.append(guided_actor_update(a, obs, act, self.args.copy_weight, gated=False))
        if self.step % a.critic_target_update_frequency == 0:
            utils.soft_update_params(a.critic, a.critic_target, a.critic_tau)

    def policy(self, obs, goal):
        with utils.eval_mode(self.agent):
            return self.agent.act(obs, sample=False)

    def evaluate(self):
        """As train.py: the policy alone on the same unseen random layouts every time."""
        sr = common.success_rate(self.eval_env, self.policy, self.args.eval_episodes, EVAL_LAYOUTS)
        trust = float(np.mean(self.trust)) if self.trust else None
        self.trust = []
        critic_used = None
        if self.planner.critic_used:
            critic_used = float(np.mean(self.planner.critic_used))
            self.planner.critic_used = []
        pictures = None  # Upgrade A: pictures drawn per move (0 when no future moved the objects differently)
        if self.planner.pictures_drawn:
            pictures = float(np.mean(self.planner.pictures_drawn))
            self.planner.pictures_drawn = []
        hours = self.hours_offset + (time.time() - self.start) / 3600
        self.write('eval', step=self.step, success_rate=sr, trust=trust, critic_used=critic_used, hours=hours,
                   labeled_feedback=self.labeled_feedback, rss_gb=tk.rss_gb(), pictures_per_move=pictures)
        print(f"[plan+vlm {self.task} s{self.args.seed}] step {self.step}  success {sr:.0f}%  labels {self.labeled_feedback}  "
              f"{self.step / max(hours * 3600, 1):.1f} steps/s  RSS {tk.rss_gb():.1f} GB", flush=True)
        self.agent.save(os.path.join(self.run_dir, 'models'), 'latest')

    def finish(self):
        """train.py's final tests: the policy alone on 100 new layouts and on CoRe's fixed layout, and with the search."""
        args = self.args
        final_random = common.success_rate(self.eval_env, self.policy, args.final_episodes, FINAL_LAYOUTS)
        fixed_env = common.make_env(args.task, args.seed + 2000, random_layout=False)
        final_fixed = common.success_rate(fixed_env, self.policy, 5, 0)
        search = Planner(self.eval_env, self.frm, args.plan_horizon, args.plan_samples, gate=args.critic_gate)
        search.agent = self.agent if self.step >= args.value_from else None  # as in training
        search.reward_scale = 1.0 - self.alpha
        search.draw, search.score = (lambda: self.draw(self.eval_env)), self.picture_rewards
        search.picture_max = args.picture_max
        search.picture_weight = self.alpha if args.picture_search else 0.0
        with_search = common.success_rate(self.eval_env, search.act, args.plan_eval_episodes, FINAL_LAYOUTS, search.reset)
        summary = dict(vars(args), mode='plan_vlm_a' if args.picture_search else 'plan_vlm', steps_done=self.step, final_random_success=final_random,
                       final_fixed_layout_success=final_fixed, final_random_success_with_search=with_search,
                       labeled_feedback=self.labeled_feedback, hours=self.hours_offset + (time.time() - self.start) / 3600)
        json.dump(summary, open(os.path.join(self.run_dir, 'summary.json'), 'w'), indent=1)
        print(f"done: {final_random:.0f}% on {args.final_episodes} new random layouts ({with_search:.0f}% with the "
              f"search), {final_fixed:.0f}% on CoRe's fixed layout", flush=True)



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=common.TASKS)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=100000)
    p.add_argument('--out', default=None, help='default runs_vlm/, or runs_vlm_a/ with --picture_search')
    p.add_argument('--labels', default='vlm', choices=['vlm', 'scripted'],
                   help="RRM labels: 'vlm' as in CoRe, 'scripted' = true preferences (testing only)")
    p.add_argument('--vlm_workers', type=int, default=4)
    p.add_argument('--device', default='auto', help='auto | cpu | cuda')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--frame_backend', default='png', choices=['ram', 'png', 'disk'])
    p.add_argument('--png_level', type=int, default=1)
    p.add_argument('--plan_horizon', type=int, default=10)
    p.add_argument('--plan_samples', type=int, default=16)
    p.add_argument('--value_from', type=int, default=10000, help='step from which the critic scores the end states')
    p.add_argument('--critic_gate', action='store_true',
                   help='the critic scores the end states only while it ranks the futures like the reward code')
    p.add_argument('--picture_search', action='store_true',
                   help='Upgrade A: the search also scores the last imagined state of its futures with the RRM')
    p.add_argument('--picture_max', type=int, default=4,
                   help='Upgrade A: end states pictured per move at most (each picture costs ~50 ms on the server)')
    p.add_argument('--copy_weight', type=float, default=1.0)
    p.add_argument('--eval_every', type=int, default=10000)
    p.add_argument('--eval_episodes', type=int, default=20)
    p.add_argument('--final_episodes', type=int, default=100)
    p.add_argument('--plan_eval_episodes', type=int, default=20)
    p.add_argument('--time_limit_hours', type=float, default=0)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE',
                   help='override a CoRe setting, e.g. --set num_pre_steps=1500 (tests only; written under _smoke/)')
    args = p.parse_args()
    if args.out is None:
        args.out = os.path.join(common.HERE, 'runs_vlm_a' if args.picture_search else 'runs_vlm')
    # the CoRe loop's own switches: CoRe's mode with its saved reward code (no LLM refinement), no save points
    args.mode, args.llm_refine, args.llm_model = 'core', False, None
    args.success_judge, args.judge_style, args.seed_actor = 'scripted', None, ''
    args.save_every_min, args.save_label_images = 0, False

    cfg = dict(tk.DEFAULTS, num_train_steps=args.steps, eval_frequency=args.eval_every)
    for kv in args.set:
        k, v = kv.split('=', 1)
        if k not in cfg:
            raise SystemExit(f'unknown setting {k}')
        cfg[k] = yaml.safe_load(v)
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.threads:
        torch.set_num_threads(args.threads)

    run_dir = os.path.abspath(os.path.join(args.out, '_smoke' if args.set else '', args.task, 'plan', f'seed{args.seed}'))
    if os.path.exists(os.path.join(run_dir, 'summary.json')) and not args.overwrite:
        print(f'already finished: {run_dir}')
        return
    shutil.rmtree(run_dir, ignore_errors=True)  # an unfinished attempt starts again from step 0
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(dict(args=vars(args), cfg=cfg, vlm_model=os.environ.get('VLM_MODEL'),
                       torch=torch.__version__, cuda=torch.cuda.is_available()), f, indent=2)
    os.chdir(run_dir)  # CoRe writes VLM files relative to the working directory

    tk.import_simulation_modules()
    run = PlanRun(args, cfg, run_dir)
    timed_out = run.run()
    run.finish()
    run.close(timed_out)


if __name__ == '__main__':
    main()
