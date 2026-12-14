"""Shared setup: CoRe's code on the path, MetaWorld envs with random layouts and a visible goal,
and the LLM-written coaches. Run everything with CoRe's .venv python."""
import importlib.util
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(os.path.dirname(HERE), 'CoRe')
sys.path.insert(0, CORE)

from psvm.compat import install_hydra_shim, reset_env, step_env  # noqa: E402

install_hydra_shim()
import utils  # noqa: E402  (CoRe's utils: make_metaworld_env, eval_mode, set_seed_everywhere)
from gym.spaces import Box  # noqa: E402

TASKS = ['button-press-topdown-v2', 'hammer-v2', 'peg-insert-side-v2',
         'soccer-v2', 'sweep-into-v2', 'drawer-open-v2', 'dial-turn-v2']

# Original MetaWorld reset ranges, commented out in CoRe's task files, which pin one layout
# (z kept at CoRe's value). Peg: peg x,y,z then box x,y,z; Soccer: ball x,y,z then goal x,y,z;
# Sweep Into: puck x,y,z then the goal (fixed in MetaWorld too); the others: object x,y,z.
RANDOM = {
    'peg-insert-side-v2': ((0.0, 0.5, 0.015, -0.35, 0.4, -0.001), (0.2, 0.7, 0.015, -0.25, 0.7, 0.001)),
    'hammer-v2': ((-0.1, 0.4, 0.03), (0.1, 0.5, 0.03)),
    'button-press-topdown-v2': ((-0.1, 0.8, 0.115), (0.1, 0.9, 0.115)),
    'soccer-v2': ((-0.1, 0.6, 0.03, -0.1, 0.8, 0.0), (0.1, 0.7, 0.03, 0.1, 0.9, 0.0)),
    'sweep-into-v2': ((-0.1, 0.6, 0.02, -0.001, 0.8399, 0.0199), (0.1, 0.7, 0.02, 0.001, 0.8401, 0.0201)),
    'drawer-open-v2': ((-0.1, 0.9, 0.0), (0.1, 0.9, 0.0)),
    'dial-turn-v2': ((-0.1, 0.7, 0.0), (0.1, 0.8, 0.0)),
}


def inner_env(env):
    """The MetaWorld env itself (rlkit's NormalizedBoxEnv forwards attribute reads but not writes)."""
    e = env
    while not hasattr(type(e), 'reset_model'):
        e = getattr(e, '_wrapped_env', None) or getattr(e, 'env')
    return e


def make_env(task, seed, random_layout=True, goal_visible=True):
    """CoRe's env (utils.make_metaworld_env); layouts come from numpy's global generator at reset."""
    env = utils.make_metaworld_env(SimpleNamespace(env=f'metaworld_{task}', seed=seed))
    e = inner_env(env)
    if random_layout:
        lo, hi = RANDOM[task]
        e._random_reset_space = Box(np.array(lo), np.array(hi), dtype=np.float64)
    e._partially_observable = not goal_visible
    return env


def target_pos(env):
    return np.array(inner_env(env)._target_pos, dtype=np.float64).copy()


def coach_path(task):
    return os.path.join(HERE, 'coaches', task.replace('-', '_') + '.py')


def load_coach(path):
    """policy(observation, target_pos) -> [dx, dy, dz, grip], written by the LLM."""
    name = os.path.basename(path)[:-3]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = module.policy

    def act(obs, goal):
        a = np.asarray(policy(np.asarray(obs, dtype=np.float64), goal), dtype=np.float64).reshape(-1)[:4]
        return np.clip(np.nan_to_num(a), -1.0, 1.0).astype(np.float32)
    return act


def success_rate(env, get_action, episodes, layout_seed, on_reset=None):
    """Success on a fixed set of layouts (seeded) without disturbing the training random stream.
    get_action(obs, target_pos) -> action. An episode stops at its first success."""
    state = np.random.get_state()
    np.random.seed(layout_seed)
    wins = 0
    try:
        for _ in range(episodes):
            obs, done = reset_env(env), False
            goal = target_pos(env)
            if on_reset is not None:
                on_reset()
            while not done:
                obs, _, done, info = step_env(env, get_action(obs, goal))
                if info['success']:
                    wins += 1
                    break
    finally:
        np.random.set_state(state)
    return 100.0 * wins / episodes
