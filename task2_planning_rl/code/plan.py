"""Model-based action selection with the simulator as the model (as AlphaZero uses the game rules) and
CoRe's LLM-written reward as the objective: at every step, imagine N short futures of H steps from the
current state, score each by the reward code (plus, if given, the critic's value at the last state), and
move toward the best ones (MPPI). The real environment is saved and restored around the search.
"""
import mujoco
import numpy as np
import torch

import common

# the MuJoCo state an imagined future can change (everything else is recomputed by the next mj_step)
FIELDS = ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat', 'qacc_warmstart')
# the Sawyer's joints; every other joint belongs to an object
ROBOT_JOINTS = {f'right_j{i}' for i in range(7)} | {'r_close', 'l_close'}


class Planner:
    def __init__(self, env, frm, horizon=10, samples=16, noise=0.5, beta=2.0, discount=0.99, seed=0, gate=False):
        self.env, self.frm = common.inner_env(env), frm
        self.H, self.N, self.noise, self.beta, self.discount = horizon, samples, noise, beta, discount
        self.rng = np.random.default_rng(seed)  # own generator: layouts come from numpy's global one
        self.mean = np.zeros((horizon, 4))
        self.agent = None  # set to the SAC agent to use its critic at the horizon and its actor as one proposal
        # weight on the reward code inside the imagined futures: 1 - CoRe's alpha once the VLM-trained reward
        # model (which the futures cannot see; the critic learns it) takes its share of the reward (train_vlm.py)
        self.reward_scale = 1.0
        # Upgrade A (train_vlm.py --picture_search): picture the last imagined state of the futures and add the
        # picture reward with this weight (CoRe's alpha). draw() pictures the simulator's current state,
        # score(pictures) gives the picture reward of each. CoRe's pictures hide the robot (transparent arm), so
        # a picture depends only on where the objects are: futures that leave them in the same place share one
        # picture, and when none moves them differently all pictures are equal and change nothing. At most
        # picture_max different end states are pictured, those of the best futures by reward code and critic,
        # which carry nearly all of the weight; the others get the lowest picture reward drawn.
        self.picture_weight, self.draw, self.score, self.picture_max = 0.0, None, None, 4
        self.pictures_drawn = []  # per search with pictures on: how many were drawn
        m = self.env.model
        robot = [m.jnt_qposadr[j] for j in range(m.njnt)
                 if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) in ROBOT_JOINTS]
        self.object_q = np.setdiff1d(np.arange(m.nq), robot)
        # gate: the critic scores the futures only while it ranks them, on average, the same way as the reward
        # code (running correlation over about the last 100 searches, kept across episodes)
        self.gate, self.agree, self.critic_used = gate, None, []
        space = self.env.sawyer_observation_space
        self.low, self.high = space.low, space.high

    def reset(self):
        self.mean[:] = 0.0

    def _save(self):
        d = self.env.data
        return {f: np.copy(getattr(d, f)) for f in FIELDS}, d.time, np.copy(self.env._prev_obs)

    def _load(self, snap):
        d = self.env.data
        for f, v in snap[0].items():
            getattr(d, f)[:] = v
        d.time = snap[1]
        self.env._prev_obs = np.copy(snap[2])

    def _imagine(self, a):
        """MetaWorld's step without its own reward and bookkeeping: same physics and observation."""
        e = self.env
        e.set_xyz_action(a[:3])
        e.do_simulation([a[-1], -a[-1]], n_frames=e.frame_skip)
        return np.clip(e._get_obs(), self.low, self.high)

    def _policy_action(self, obs):
        with torch.no_grad():
            o = torch.as_tensor(np.asarray(obs, np.float32)[None], device=self.agent.device)
            return self.agent.actor(o).mean[0].cpu().numpy().astype(np.float64)

    def _picture_rewards(self, ends, returns, snap):
        """Upgrade A: the picture reward of each future's end state (see __init__), 0 for all if they look alike."""
        groups = {}  # end states that look the same (objects within 0.1 mm), best futures first
        for i in np.argsort(-returns):
            key = tuple(np.round(ends[i][0]['qpos'][self.object_q] / 1e-4).astype(np.int64))
            groups.setdefault(key, []).append(i)
        rewards, drawn = np.zeros(len(ends)), 0
        if len(groups) > 1:
            groups = list(groups.values())[:self.picture_max]
            drawn = len(groups)
            pictures = []
            for g in groups:
                self._load(ends[g[0]])
                mujoco.mj_forward(self.env.model, self.env.data)  # positions of the loaded state, for drawing
                pictures.append(self.draw())
            self._load(snap)  # the real environment back again
            mujoco.mj_forward(self.env.model, self.env.data)
            r = self.score(pictures)
            rewards[:] = r.min()
            for g, rg in zip(groups, r):
                rewards[g] = rg
        self.pictures_drawn.append(drawn)
        return rewards

    def act(self, obs, goal):
        H, N = self.H, self.N
        snap = self._save()
        seqs = np.clip(self.mean[None] + self.noise * self.rng.standard_normal((N, H, 4)), -1, 1)
        seqs[0] = self.mean  # the previous plan, unperturbed
        returns = np.zeros(N)
        last_obs, ends = [], []
        for i in range(N):
            self._load(snap)
            o, disc = obs, 1.0
            for t in range(H):
                if i == 1 and self.agent is not None:  # one proposal follows the current policy
                    seqs[i, t] = self._policy_action(o)
                o = self._imagine(seqs[i, t])
                r, _ = self.frm(o, seqs[i, t], goal)
                returns[i] += disc * self.reward_scale * float(np.clip(r, -1, 1))
                disc *= self.discount
            last_obs.append(o)
            if self.picture_weight > 0:
                ends.append(self._save())
        self._load(snap)  # put the real environment back exactly as it was
        mujoco.mj_forward(self.env.model, self.env.data)
        if self.agent is not None:
            with torch.no_grad():
                s = torch.as_tensor(np.asarray(last_obs, np.float32), device=self.agent.device)
                v = torch.min(*self.agent.critic(s, self.agent.actor(s).mean)).cpu().numpy()[:, 0]
            use = True
            if self.gate:
                c = np.corrcoef(returns, v)[0, 1] if returns.std() > 0 and v.std() > 0 else 0.0
                self.agree = c if self.agree is None else 0.99 * self.agree + 0.01 * c
                use = self.agree > 0
            self.critic_used.append(use)
            if use:
                returns += (self.discount ** H) * v
        if ends:  # after the gate, so the gate still compares the critic with the reward code alone
            returns += self.picture_weight * (self.discount ** (H - 1)) * self._picture_rewards(ends, returns, snap)
        w = np.exp(self.beta * (returns - returns.max()) / (returns.std() + 1e-6))
        self.mean = np.einsum('n,nhd->hd', w / w.sum(), seqs)
        action = self.mean[0].copy()
        self.mean = np.concatenate([self.mean[1:], self.mean[-1:]])
        return np.clip(action, -1, 1).astype(np.float32)
