#!/usr/bin/env python3
"""Tables and charts from runs/ (works while runs are still going: it uses the latest evaluation).

  python summarize.py
  python summarize.py --runs runs_weak_coach --name weak_coach

Writes results/summary.md and three charts of success on unseen random layouts vs training steps:
  curves.png        main result: ours (planning + RL) vs CoRe's way (RL from zero), planner alone dashed
  curves_gate.png   ours with the critic always on vs the critic checked against the reward code (runs_gate/)
  curves_vlm.png    ours (critic gate) vs ours + VLM: the critic also learns CoRe's VLM-trained reward (runs_vlm/)
  curves_vlm_a.png  ours + VLM vs Upgrade A: the search also scores its end states with that reward (runs_vlm_a/)
  curves_coach.png  side experiment: the LLM-written coach (critic-gated vs always copy) vs RL from zero
  search.png        how often the planner's action beats the policy's own (critic's view), for 'plan' runs
With --name, files get that suffix.
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS, OUT, SUFFIX = os.path.join(HERE, 'runs'), os.path.join(HERE, 'results'), ''
TASKS = ['button-press-topdown-v2', 'hammer-v2', 'peg-insert-side-v2',
         'soccer-v2', 'sweep-into-v2', 'drawer-open-v2', 'dial-turn-v2']
NAMES = {'button-press-topdown-v2': 'Button', 'hammer-v2': 'Hammer', 'peg-insert-side-v2': 'Peg Insert',
         'soccer-v2': 'Soccer', 'sweep-into-v2': 'Sweep Into', 'drawer-open-v2': 'Drawer Open', 'dial-turn-v2': 'Dial Turn'}
LABELS = {'plan': 'Ours: planning + RL', 'plan_gate': 'Ours, critic only while it agrees with the reward',
          'plan_novalue': 'Ours, planner without the critic',
          'plan_vlm': "Ours + VLM: critic also learns CoRe's VLM reward",
          'plan_vlm_a': 'Upgrade A: the search also uses the VLM reward',
          'scratch': "CoRe's way: RL from zero",
          'gated': 'Coach, critic decides when to copy', 'always': 'Coach, always copy'}
# categorical slots of the reference palette; each chart uses at most three (validated for all pairs)
COLORS = {'plan': '#2a78d6', 'plan_novalue': '#1baf7a', 'plan_gate': '#1baf7a', 'plan_vlm': '#6250d6', 'plan_vlm_a': '#eda100', 'scratch': '#eb6834', 'gated': '#2a78d6', 'always': '#1baf7a'}
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def load(task, mode):
    """Each run's evaluations and final numbers: summary.json, or for a run stopped early, the test of its
    last saved actor (eval_saved.py). 'plan_novalue' is the plan runs in runs_novalue/ (critic never scores the
    search), 'plan_gate' the plan runs in runs_gate/ (--critic_gate), 'plan_vlm' the runs of train_vlm.py in runs_vlm/,
    'plan_vlm_a' those with --picture_search in runs_vlm_a/."""
    saved_path = os.path.join(OUT, 'saved_eval.json')
    saved = json.load(open(saved_path)) if os.path.exists(saved_path) and not SUFFIX else {}
    other = {'plan_novalue': 'runs_novalue', 'plan_gate': 'runs_gate', 'plan_vlm': 'runs_vlm', 'plan_vlm_a': 'runs_vlm_a'}
    runs_dir, sub = (os.path.join(HERE, other[mode]), 'plan') if mode in other else (RUNS, mode)
    runs = []
    for d in sorted(glob.glob(os.path.join(runs_dir, task, sub, 'seed*'))):
        path = os.path.join(d, 'eval.jsonl')
        rows = [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []
        summ = os.path.join(d, 'summary.json')
        summary = json.load(open(summ)) if os.path.exists(summ) else saved.get(f'{task}/{mode}/{os.path.basename(d)}')
        runs.append(dict(seed=os.path.basename(d), evals=rows, summary=summary))
    return [r for r in runs if r['evals']]


def reference(task, kind):
    """Success without learning: 'coach' (LLM-written controller) or 'planner' (planning with CoRe's reward)."""
    if kind == 'planner':
        path = os.path.join(OUT, 'planner_alone.json')
        return json.load(open(path)).get(task, {}).get('success') if os.path.exists(path) else None
    path = os.path.join(OUT, 'layouts.json')
    if os.path.exists(path) and not SUFFIX:  # layouts.json scores the main coaches
        c = json.load(open(path))['results'].get(task, {}).get('coach')
        if c:
            return c['random']
    vals = [r['summary']['coach_eval_success'] for m in ('gated', 'always') for r in load(task, m) if r['summary']]
    return float(np.mean(vals)) if vals else None


def first_reach(evals, level=80):
    return next((e['step'] for e in evals if e['success_rate'] >= level), None)


def present(modes):
    return [t for t in TASKS if any(load(t, m) for m in modes)]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def curves(modes, ref_kind, filename, only=None):
    tasks = present(modes if only is None else [only])  # only: just the tasks that have this mode
    if not tasks:
        return
    cols = min(len(tasks), 4)  # up to 4 tasks per row
    rows = -(-len(tasks) // cols)
    fig, grid = plt.subplots(rows, cols, figsize=(4.4 * cols, 4 * rows), sharey=True, facecolor=SURFACE, squeeze=False)
    axes = grid.flatten()
    for ax in axes[len(tasks):]:
        ax.set_visible(False)
    for ax, task in zip(axes, tasks):
        style(ax)
        for mode in modes:
            runs = load(task, mode)
            if not runs:
                continue
            n = min(len(r['evals']) for r in runs)
            steps = np.array([e['step'] for e in runs[0]['evals'][:n]]) / 1000
            sr = np.array([[e['success_rate'] for e in r['evals'][:n]] for r in runs])
            ax.fill_between(steps, sr.min(0), sr.max(0), color=COLORS[mode], alpha=0.12, linewidth=0)
            ax.plot(steps, sr.mean(0), color=COLORS[mode], linewidth=2, label=f'{LABELS[mode]} ({len(runs)} seeds)')
        c = reference(task, ref_kind)
        if c is not None:
            ax.axhline(c, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.text(ax.get_xlim()[1], c + 2, f'{ref_kind} alone {c:.0f}%', color=MUTED, fontsize=8, ha='right', va='bottom')
        ax.set_title(NAMES[task], color=INK, fontsize=12, loc='left')
        ax.set_xlabel('training steps (thousands)', color=MUTED, fontsize=9)
        ax.set_ylim(-3, 103)
    for row in grid:
        row[0].set_ylabel('success on unseen random layouts (%)', color=MUTED, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = len(handles) if len(tasks) > 1 else 1
    fig.legend(handles, labels, loc='upper center', ncol=ncol, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if ncol > 1 else 0.8))
    fig.savefig(os.path.join(OUT, f'{filename}{SUFFIX}.png'), dpi=160, facecolor=SURFACE)
    plt.close(fig)


def search_share():
    fig, ax = plt.subplots(figsize=(6.5, 3.6), facecolor=SURFACE)
    style(ax)
    # categorical slots 1-7 in task order (validated as adjacent pairs; low-contrast slots get direct labels)
    shades = dict(zip(TASKS, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6']))
    ends = []
    for task in TASKS:
        runs = load(task, 'plan')
        if not runs:
            continue
        n = min(len(r['evals']) for r in runs)
        steps = np.array([e['step'] for e in runs[0]['evals'][:n]]) / 1000
        tr = np.array([[100 * (e['trust'] or 0) for e in r['evals'][:n]] for r in runs])
        ax.plot(steps, tr.mean(0), color=shades[task], linewidth=2, label=NAMES[task])
        ends.append([tr.mean(0)[-1], steps[-1], NAMES[task]])
    if not ends:
        plt.close(fig)
        return
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 6 points apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 6)
    for y, x, name in ends:
        ax.annotate(name, (x, y), xytext=(6, 0), textcoords='offset points', color=INK, fontsize=8, va='center')
    ax.set_xlim(right=ax.get_xlim()[1] * 1.15)
    ax.set_ylim(0, 100)
    ax.set_xlabel('training steps (thousands)', color=MUTED, fontsize=9)
    ax.set_ylabel("states where the planner's move\nbeats the policy's (%)", color=MUTED, fontsize=9)
    ax.set_title('How often planning still improves on the learned policy', color=INK, fontsize=11, loc='left')
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'search{SUFFIX}.png'), dpi=160, facecolor=SURFACE)
    plt.close(fig)


def table():
    lines = ['| Task | Method | Seeds | Trained to | Success now (last eval, mean) | Final, 100 new layouts (policy alone) | '
             'Final with planning | Steps to 80% |', '|---|---|---|---|---|---|---|---|']
    for task in present(list(LABELS)):
        for kind in ('planner', 'coach'):
            c = reference(task, kind)
            if c is not None:
                lines.append(f'| {NAMES[task]} | {kind.capitalize()} alone (no learning) | - | - | - | - | {c:.0f}% | - |')
        for mode, label in LABELS.items():
            runs = load(task, mode)
            if not runs:
                continue
            last = [r['evals'][-1]['success_rate'] for r in runs]
            done = [r['summary'] for r in runs if r['summary']]
            per_seed = [s['final_random_success'] for s in done]
            final = f"{np.mean(per_seed):.0f}% ({', '.join('%.0f' % x for x in per_seed)})" if done else 'running'
            search = [s.get('final_random_success_with_search') for s in done if s.get('final_random_success_with_search') is not None]
            search_s = f"{np.mean(search):.0f}% ({', '.join('%.0f' % x for x in search)})" if search else '-'
            if mode == 'plan_novalue':  # without the critic the search never uses the networks: it is the planner alone
                search_s = 'same as planner alone'
            reach = ', '.join(f'{x // 1000}k' if x is not None else 'not yet' for x in (first_reach(r['evals']) for r in runs))
            # finished runs train past their last evaluation (summary 'steps_done'; stopped runs: 'step')
            trained = min((r['summary'] or {}).get('steps_done', r['evals'][-1]['step']) for r in runs)
            lines.append(f"| {NAMES[task]} | {label} | {len(runs)} | {trained // 1000}k | "
                         f"{np.mean(last):.0f}% | {final} | {search_s} | {reach} |")
    text = '\n'.join(lines) + '\n'
    open(os.path.join(OUT, f'summary{SUFFIX}.md'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default='runs')
    p.add_argument('--name', default='')
    a = p.parse_args()
    RUNS, SUFFIX = os.path.join(HERE, a.runs), f'_{a.name}' if a.name else ''
    os.makedirs(OUT, exist_ok=True)
    table()
    curves(['plan', 'plan_novalue', 'scratch'], 'planner', 'curves')
    curves(['plan', 'plan_gate', 'scratch'], 'planner', 'curves_gate')
    curves(['plan_gate', 'plan_vlm', 'scratch'], 'planner', 'curves_vlm')
    curves(['plan_gate', 'plan_vlm', 'plan_vlm_a'], 'planner', 'curves_vlm_a', only='plan_vlm_a')
    curves(['gated', 'always', 'scratch'], 'coach', 'curves_coach')
    search_share()
