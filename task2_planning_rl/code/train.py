#!/usr/bin/env python3
"""One training run on MetaWorld with random layouts and a visible goal, rewarded by CoRe's saved
LLM-written reward code (CoRe's FRM row, no VLM, no success signal). SAC is CoRe's agent with CoRe's
settings; the modes differ only in how the LLM-written coach is used:

  scratch   CoRe's way: SAC from zero, random actions for the first 1000 steps
  gated     ours: the first steps follow the coach (plus noise), and the actor copies the coach only in
            states where the critic rates the coach's action above the actor's own (Q-filter)
  always    ablation: same as gated, but the actor copies the coach in every state
  plan      model-based (AlphaZero-style), no coach: every action comes from a search that imagines short
            futures in the simulator and scores them with CoRe's reward code plus the critic's value at
            the end (plan.py); SAC learns from these transitions and the actor is trained toward the
            search's actions. The search improves as the critic learns.

  python train.py --task hammer-v2 --mode gated --seed 0

Writes runs/<task>/<mode>/seed<k>/: eval.jsonl (success on unseen random layouts every 10k steps, and how
often the critic trusted the coach), episodes.jsonl, summary.json and the final actor/critic.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import common
from common import reset_env, step_env, utils
import train_kaggle as tk  # CoRe's agent config (make_agent) and saved reward code (load_frm)
from plan import Planner

MODES = ['scratch', 'gated', 'always', 'plan']
EVAL_LAYOUTS = 2026   # the same unseen layouts at every evaluation
FINAL_LAYOUTS = 99    # a separate, larger set for the final number


class Replay:
    """Uniform replay buffer that also keeps the coach's action for each stored state."""
    def __init__(self, obs_dim, act_dim, capacity, device):
        self.obs = np.empty((capacity, obs_dim), np.float32)
        self.next_obs = np.empty((capacity, obs_dim), np.float32)
        self.act = np.empty((capacity, act_dim), np.float32)
        self.coach = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.empty((capacity, 1), np.float32)
        self.not_done = np.empty((capacity, 1), np.float32)
        self.capacity, self.device, self.idx, self.full = capacity, device, 0, False

    def add(self, obs, act, rew, next_obs, not_done, coach):
        i = self.idx
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.not_done[i] = obs, act, rew, next_obs, not_done
        if coach is not None:
            self.coach[i] = coach
        self.idx = (i + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, n):
        idx = np.random.randint(0, self.capacity if self.full else self.idx, size=n)
        t = lambda x: torch.as_tensor(x[idx], device=self.device)
        return t(self.obs), t(self.act), t(self.rew), t(self.next_obs), t(self.not_done), t(self.coach)


class NullLogger:
    def log(self, *args, **kwargs):
        pass


def guided_actor_update(a, obs, coach, copy_weight, gated):
    """SAC's actor loss plus a pull toward the coach's action, applied where the critic says
    Q(s, coach action) > Q(s, actor's action) (gated), or everywhere (always; plan, where the
    'coach' is the search's action, as AlphaZero trains its policy toward the search).
    Returns the share of the batch where the critic preferred the coach's action."""
    dist = a.actor(obs)
    action = dist.rsample()
    log_prob = dist.log_prob(action).sum(-1, keepdim=True)
    q = torch.min(*a.critic(obs, action))
    sac_loss = (a.alpha.detach() * log_prob - q).mean()

    own = dist.mean
    with torch.no_grad():
        prefer = (torch.min(*a.critic(obs, coach)) > torch.min(*a.critic(obs, own))).float()
        gate = prefer if gated else torch.ones_like(prefer)
        scale = q.abs().mean()  # puts the copying term on the scale of the Q values (as in TD3+BC)
    copy_loss = (gate * ((own - coach) ** 2).sum(-1, keepdim=True)).mean()
    loss = sac_loss + copy_weight * scale * copy_loss
    a.actor_optimizer.zero_grad()
    loss.backward()
    a.actor_optimizer.step()

    if a.learnable_temperature:
        a.log_alpha_optimizer.zero_grad()
        alpha_loss = (a.alpha * (-log_prob - a.target_entropy).detach()).mean()
        alpha_loss.backward()
        a.log_alpha_optimizer.step()
    return float(prefer.mean())


class Run:
    def __init__(self, args):
        self.args = args
        self.dir = os.path.join(args.out, args.task, args.mode, f'seed{args.seed}')
        os.makedirs(os.path.join(self.dir, 'models'), exist_ok=True)
        utils.set_seed_everywhere(args.seed)
        self.env = common.make_env(args.task, args.seed)
        self.eval_env = common.make_env(args.task, args.seed + 1000)
        obs_dim, act_dim = self.env.observation_space.shape[0], self.env.action_space.shape[0]
        self.agent = tk.make_agent(obs_dim, act_dim, [-1.0, 1.0], 'cpu')
        self.frm, _ = tk.load_frm(args.task)
        self.coach = common.load_coach(args.coach or common.coach_path(args.task)) if args.mode in ('gated', 'always') else None
        self.planner = Planner(self.env, self.frm, args.plan_horizon, args.plan_samples, seed=args.seed,
                               gate=args.critic_gate) if args.mode == 'plan' else None
        self.replay = Replay(obs_dim, act_dim, args.replay, 'cpu')
        self.files = {k: open(os.path.join(self.dir, f'{k}.jsonl'), 'a') for k in ('eval', 'episodes')}
        self.trust = []  # per actor update: share of the batch where the critic preferred the coach's action
        self.start = time.time()

    def write(self, kind, **row):
        self.files[kind].write(json.dumps(row) + '\n')
        self.files[kind].flush()

    # ------------------------------------------------------------------ learning
    def update(self, step):
        a, bs = self.agent, self.agent.batch_size
        obs, act, rew, next_obs, not_done, coach = self.replay.sample(bs)
        a.update_critic(obs, act, rew, next_obs, not_done, NullLogger(), step, False)
        if step % a.actor_update_frequency == 0:
            if self.args.mode == 'scratch':
                a.update_actor_and_alpha(obs, NullLogger(), step)
            else:
                self.update_actor_guided(obs, coach)
        if step % a.critic_target_update_frequency == 0:
            utils.soft_update_params(a.critic, a.critic_target, a.critic_tau)

    def update_actor_guided(self, obs, coach):
        self.trust.append(guided_actor_update(self.agent, obs, coach, self.args.copy_weight, self.args.mode == 'gated'))

    # ------------------------------------------------------------------ evaluation
    def policy(self):
        def act(obs, goal):
            with utils.eval_mode(self.agent):
                return self.agent.act(obs, sample=False)
        return act

    def evaluate(self, step):
        sr = common.success_rate(self.eval_env, self.policy(), self.args.eval_episodes, EVAL_LAYOUTS)
        trust = float(np.mean(self.trust)) if self.trust else None
        self.trust = []
        critic_used = None  # plan: share of searches since the last evaluation in which the critic scored the futures
        if self.planner is not None and self.planner.critic_used:
            critic_used = float(np.mean(self.planner.critic_used))
            self.planner.critic_used = []
        hours = (time.time() - self.start) / 3600
        self.write('eval', step=step, success_rate=sr, trust=trust, critic_used=critic_used, hours=hours)
        print(f"[{self.args.mode} {self.args.task} s{self.args.seed}] step {step}  success {sr:.0f}%  "
              f"trust {trust if trust is None else round(trust, 2)}  {step / max(hours * 3600, 1):.0f} steps/s", flush=True)
        self.agent.save(os.path.join(self.dir, 'models'), 'latest')

    # ------------------------------------------------------------------ main loop
    def run(self):
        args, env = self.args, self.env
        max_steps = env._max_episode_steps
        coach_ok = None
        if self.coach is not None:
            coach_ok = common.success_rate(self.eval_env, self.coach, args.eval_episodes, EVAL_LAYOUTS)
            print(f"coach alone on the evaluation layouts: {coach_ok:.0f}%", flush=True)
        step, episode, done = 0, 0, True
        while step < args.steps:
            if done:
                if step > 0:
                    self.write('episodes', episode=episode, step=step, success=ep_succ, reward_return=ep_ret, driver=driver)
                    if step % args.eval_every == 0:
                        self.evaluate(step)
                    if args.time_limit_hours and (time.time() - self.start) / 3600 > args.time_limit_hours:
                        break
                obs, done, t = reset_env(env), False, 0
                goal = common.target_pos(env)
                ep_ret = ep_succ = 0.0
                episode += 1
                if self.planner is not None:
                    driver = 'planner'
                    self.planner.reset()
                    if step >= args.value_from:  # the critic scores the search's end states once it has learned a bit
                        self.planner.agent = self.agent
                elif self.coach is not None and step < args.coach_steps:
                    driver = 'coach'
                elif self.coach is None and step < args.random_steps:
                    driver = 'random'
                else:
                    driver = 'agent'

            coach_action = self.coach(obs, goal) if self.coach is not None else None
            if driver == 'planner':
                action = coach_action = self.planner.act(obs, goal)
            elif driver == 'coach':
                action = np.clip(coach_action + args.coach_noise * np.random.randn(4), -1, 1).astype(np.float32)
            elif driver == 'random':
                action = env.action_space.sample()
            else:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=True)

            if step >= args.random_steps:  # CoRe starts SAC updates after its 1000 seed steps
                self.update(step)

            next_obs, _, done, info = step_env(env, action)
            r, _ = self.frm(next_obs, action, goal)
            r = float(np.clip(r, -1, 1))
            t += 1
            # MetaWorld episodes only end at the time limit, so the critic always bootstraps (CoRe's not_done_no_max)
            self.replay.add(obs, action, r, next_obs, 1.0 if t == max_steps else 1.0 - float(done), coach_action)
            ep_ret += r
            ep_succ = max(ep_succ, float(info['success']))
            obs = next_obs
            step += 1

        self.agent.save(os.path.join(self.dir, 'models'), 'final')
        final_random = common.success_rate(self.eval_env, self.policy(), args.final_episodes, FINAL_LAYOUTS)
        fixed_env = common.make_env(args.task, args.seed + 2000, random_layout=False)
        final_fixed = common.success_rate(fixed_env, self.policy(), 5, 0)
        with_search = None
        if self.planner is not None:  # the trained agent with the search on top, as AlphaZero plays
            search = Planner(self.eval_env, self.frm, args.plan_horizon, args.plan_samples, gate=args.critic_gate)
            search.agent = self.agent if step >= args.value_from else None  # as in training
            with_search = common.success_rate(self.eval_env, search.act, args.plan_eval_episodes, FINAL_LAYOUTS, search.reset)
        summary = dict(vars(args), steps_done=step, coach_eval_success=coach_ok, final_random_success=final_random,
                       final_fixed_layout_success=final_fixed, final_random_success_with_search=with_search,
                       hours=(time.time() - self.start) / 3600)
        json.dump(summary, open(os.path.join(self.dir, 'summary.json'), 'w'), indent=1)
        print(f"done: {final_random:.0f}% on {args.final_episodes} new random layouts, {final_fixed:.0f}% on CoRe's fixed layout", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=common.TASKS)
    p.add_argument('--mode', required=True, choices=MODES)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=300000)
    p.add_argument('--out', default=os.path.join(common.HERE, 'runs'))
    p.add_argument('--coach', default=None, help='coach file (default: coaches/<task>.py)')
    p.add_argument('--random_steps', type=int, default=1000, help="CoRe's num_seed_steps")
    p.add_argument('--coach_steps', type=int, default=10000, help='steps driven by the coach at the start')
    p.add_argument('--coach_noise', type=float, default=0.2)
    p.add_argument('--copy_weight', type=float, default=1.0)
    p.add_argument('--plan_horizon', type=int, default=10)
    p.add_argument('--plan_samples', type=int, default=16)
    p.add_argument('--value_from', type=int, default=10000, help='plan: step from which the critic scores the end states')
    p.add_argument('--critic_gate', action='store_true',
                   help='plan: the critic scores the end states only while it ranks the futures like the reward code')
    p.add_argument('--plan_eval_episodes', type=int, default=20)
    p.add_argument('--replay', type=int, default=200000, help="CoRe's replay_buffer_capacity")
    p.add_argument('--eval_every', type=int, default=10000)
    p.add_argument('--eval_episodes', type=int, default=20)
    p.add_argument('--final_episodes', type=int, default=100)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--time_limit_hours', type=float, default=0)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    Run(args).run()


if __name__ == '__main__':
    main()
