#!/usr/bin/env python3
"""The LLM writes the coach: policy(observation, target_pos), from the same environment description and
task text CoRe's reward-writing prompt uses. Each attempt is tested in the simulator and the results go
back to the LLM, which returns a fixed version (CoRe's write-test-refine loop, applied to a controller).

  python gen_coach.py --task peg-insert-side-v2 --rounds 6

Keys come from ../psvm_keys.env (LLM_API_KEY, LLM_BASE_URL, LLM_MODEL). Every attempt is saved to
coaches/attempts/; the best one becomes coaches/<task>.py.
"""
import argparse
import json
import os
import re
import shutil
import time

import numpy as np

import common
from common import CORE, HERE, reset_env, step_env

SYSTEM = """You write Python controllers for a simulated Sawyer robot arm (MetaWorld).
Write exactly one function:

    def policy(observation, target_pos):
        ...
        return action

- observation: numpy array; observation[0:11] is laid out as in the environment code below.
- target_pos: numpy array (3,), the task's target position.
- action: numpy array [dx, dy, dz, grip], each in [-1, 1]. dx, dy, dz move the end-effector;
  the environment scales them by 1/100, so an action of 1 moves the hand about 1 cm per step.
  grip = +1 closes the gripper fingers, grip = -1 opens them.
- The function is called every step (500 steps per attempt) and must not keep state between calls:
  decide the current phase from the observation alone.
- Use only numpy (imported as np). Return the code in one ```python block."""


def load_keys():
    path = os.path.join(os.path.dirname(HERE), 'psvm_keys.env')
    for line in open(path):
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def ask(client, model, messages):
    for attempt in range(6):
        try:
            r = client.chat.completions.create(model=model, messages=messages, temperature=0.7)
            return r.choices[0].message.content
        except Exception as e:
            print('   LLM error, retrying:', str(e)[:160], flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError('LLM unavailable')


def diagnose(task, coach, random_layout, episodes=10, layout_seed=123):
    """Success rate plus what happened in each attempt, in numbers the LLM can act on."""
    state = np.random.get_state()
    np.random.seed(layout_seed)
    env = common.make_env(task, 777, random_layout=random_layout)
    wins, notes, final_dist = 0, [], []
    for _ in range(episodes):
        obs, done, ok = reset_env(env), False, 0.0
        goal = common.target_pos(env)
        obj0 = obs[4:7].copy()
        min_reach, close_step, close_offset, max_lift, min_goal = 9.0, None, None, 0.0, 9.0
        t = 0
        while not done:
            a = coach(obs, goal)
            if close_step is None and a[3] > 0:
                close_step, close_offset = t, obs[0:3] - obs[4:7]
            obs, _, done, info = step_env(env, a)
            t += 1
            min_reach = min(min_reach, float(np.linalg.norm(obs[0:3] - obs[4:7])))
            max_lift = max(max_lift, float(obs[6] - obj0[2]))
            min_goal = min(min_goal, float(np.linalg.norm(obs[4:7] - goal)))
            ok = max(ok, info['success'])
        wins += ok > 0
        final_dist.append(float(np.linalg.norm(obs[4:7] - goal)))
        close = (f"first close command at step {close_step} with hand-minus-object offset "
                 f"{np.round(close_offset, 3).tolist()}" if close_step is not None else "never closed the gripper")
        notes.append(f"success={int(ok > 0)}; object start {np.round(obj0, 3).tolist()}, target {np.round(goal, 3).tolist()}; "
                     f"closest hand-object distance {min_reach:.3f}; {close}; object lifted at most {max_lift:.3f} m; "
                     f"object-target distance closest {min_goal:.3f}, final {final_dist[-1]:.3f}; "
                     f"end: hand {np.round(obs[0:3], 3).tolist()}, gripper opening {obs[3]:.2f}, object {np.round(obs[4:7], 3).tolist()}")
    np.random.set_state(state)
    return 100.0 * wins / episodes, float(np.mean(final_dist)), notes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=common.TASKS)
    p.add_argument('--rounds', type=int, default=6)
    p.add_argument('--model', default=None, help='default: LLM_MODEL from the keys file')
    args = p.parse_args()

    load_keys()
    os.chdir(CORE)  # FRM.code_agent reads its prompts relative to CoRe
    from FRM.code_agent import make_client
    from FRM.reward_code import task_description_prompts
    client, model = make_client('llm'), args.model or os.environ['LLM_MODEL']
    print('LLM:', model, flush=True)

    task = args.task
    info = open(os.path.join(CORE, 'envs', 'env_info', f'metaworld_{task}_info.py')).read()
    desc = task_description_prompts[f'metaworld_{task}']
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': f"Environment code:\n```python\n{info}\n```\nTask: {desc}.\n"
                                            f"The object and target positions change every attempt. Write policy(observation, target_pos)."}]
    os.makedirs(os.path.join(HERE, 'coaches', 'attempts'), exist_ok=True)
    stem = task.replace('-', '_')
    first = len([f for f in os.listdir(os.path.join(HERE, 'coaches', 'attempts')) if f.startswith(stem + '_r')])
    best, log = None, []
    for rnd in range(args.rounds):
        reply = ask(client, model, messages)
        m = re.search(r"```python\n(.*?)```", reply, re.S)
        path = os.path.join(HERE, 'coaches', 'attempts', f'{stem}_r{first + rnd}.py')
        with open(path, 'w') as f:
            f.write('import numpy as np\n' + (m.group(1) if m else reply))
        try:
            coach = common.load_coach(path)
            fixed, _, _ = diagnose(task, coach, False)
            rand, dist, notes = diagnose(task, coach, True)
        except Exception as e:
            fixed, rand, dist, notes = 0.0, 0.0, 9.0, [f'the code failed: {type(e).__name__}: {e}']
        print(f"{task} round {first + rnd}: fixed layout {fixed:.0f}%   random layouts {rand:.0f}%   "
              f"mean final object-target distance {dist:.3f}", flush=True)
        log.append(dict(file=os.path.basename(path), fixed=fixed, random=rand, final_dist=dist))
        key = (rand, fixed, -dist)
        if best is None or key > best[0]:
            best = (key, path)
        if rand >= 90 and fixed >= 90:
            break
        messages += [{'role': 'assistant', 'content': reply},
                     {'role': 'user', 'content': f"Success: {fixed:.0f}% on the default layout, {rand:.0f}% on random layouts. "
                      "What happened in each random-layout attempt:\n- " + "\n- ".join(notes) +
                      "\nFind what goes wrong and return the full improved policy."}]
    shutil.copy(best[1], common.coach_path(task))
    print(json.dumps(dict(task=task, best=os.path.basename(best[1]), rounds=log), indent=1))


if __name__ == '__main__':
    main()
