"""Figures for the Task 1 (CoRe reproduction) LaTeX report.

Reads each run's eval.jsonl and the new-layout results from ../../task1_core_reproduction/results/ in this
repository; paper numbers are CoRe's Table 1. Writes PDFs into figures/.
  python3 make_figures.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures')
T1 = os.path.join(HERE, '..', '..', 'task1_core_reproduction', 'results')
LAYOUTS = os.path.join(T1, 'core_layouts.json')

TASKS = ['soccer-v2', 'sweep-into-v2', 'drawer-open-v2', 'button-press-topdown-v2', 'dial-turn-v2', 'hammer-v2',
         'peg-insert-side-v2']
NAMES = ['Soccer', 'Sweep Into', 'Drawer Open', 'Button Press', 'Dial Turn', 'Hammer', 'Peg Insert']
TICKS = [n.replace(' ', '\n') for n in NAMES]
PAPER = [100, 97.3, 100, 100, 98.0, 98.0, 100]           # CoRe Table 1
AGREE = [75, 65, 87, 82, 46, 64, 55]                      # Qwen vs simulator, weighted by labels kept (core_full.md)

SEED = ['#2a78d6', '#eb6834', '#1baf7a']                  # validated categorical slots (light surface)
INK, MUTED, GRID = '#1f2328', '#59636e', '#d8dee4'

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.bbox': 'tight',
})


def evals(task, seed):
    return [json.loads(line) for line in open(os.path.join(T1, 'run_logs', task, 'core', f'seed{seed}', 'eval.jsonl'))]


runs = {(t, s): evals(t, s) for t in TASKS for s in range(3)}
final = np.array([[runs[t, s][-1]['success_rate'] for s in range(3)] for t in TASKS])
last5 = np.array([[np.mean([e['success_rate'] for e in runs[t, s][-5:]]) for s in range(3)] for t in TASKS])
lay = json.load(open(LAYOUTS))['results']
newl = np.array([[lay[t][f'seed{s}']['random'] for s in range(3)] for t in TASKS])
fixl = np.array([[lay[t][f'seed{s}']['fixed'] for s in range(3)] for t in TASKS])
os.makedirs(OUT, exist_ok=True)


def bars(ax, groups, series, labels, colors, width=0.26, values=True):
    x = np.arange(len(groups))
    for i, (vals, lab, col) in enumerate(zip(series, labels, colors)):
        off = (i - (len(series) - 1) / 2) * width
        b = ax.bar(x + off, vals, width - 0.03, color=col, label=lab, zorder=2)
        for rect, v in zip(b, vals if values else []):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=6.5,
                    color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis='x', visible=False)


# 1. paper vs ours on the fixed layout
fig, ax = plt.subplots(figsize=(7.2, 2.7))
bars(ax, TICKS + ['Average'],
     [PAPER + [np.mean(PAPER)], list(final.mean(1)) + [final.mean()], list(last5.mean(1)) + [last5.mean()]],
     ['CoRe paper (Table 1)', 'Ours: final test (500k)', 'Ours: mean of last 5 tests (460k-500k)'], SEED,
     values=False)
ax.set_ylabel('Success rate (%)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=8)
fig.savefig(os.path.join(OUT, 'paper_vs_ours.pdf'))
plt.close(fig)

# 2. learning curves, one panel per task, 3 seeds + mean
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey=True)
for k, (t, name) in enumerate(zip(TASKS, NAMES)):
    ax = axs.flat[k]
    for s in range(3):
        ev = runs[t, s]
        ax.plot([e['step'] / 1000 for e in ev], [e['success_rate'] for e in ev], color=SEED[s], lw=1.0, alpha=0.9,
                label=f'seed {s}')
    steps = [e['step'] / 1000 for e in runs[t, 1]]
    mean = [np.mean([runs[t, s][i]['success_rate'] for s in range(3) if i < len(runs[t, s])]) for i in range(len(steps))]
    ax.plot(steps, mean, color=INK, lw=1.6, label='mean of 3 seeds')
    ax.axvline(20, color=MUTED, lw=0.7, ls=':')
    ax.set_title(name, fontsize=9, color=INK)
    ax.set_ylim(-5, 105)
    ax.set_yticks([0, 50, 100])
    ax.set_xticks([0, 250, 500])
axs.flat[-1].axis('off')
h, l = axs.flat[6].get_legend_handles_labels()
axs.flat[-1].legend(h, l, loc='center', fontsize=7.5)
fig.supxlabel('Training steps (thousands)', fontsize=9)
fig.supylabel('Test success (%)', fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'learning_curves.pdf'))
plt.close(fig)

# 3. fixed layout vs 100 new random layouts (same final robots)
fig, ax = plt.subplots(figsize=(7.2, 2.6))
bars(ax, TICKS, [list(fixl.mean(1)), list(newl.mean(1))],
     ['Fixed layout (as trained)', '100 new random layouts'], [SEED[0], SEED[1]], width=0.36)
ax.set_ylabel('Success rate (%)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=2, fontsize=8)
fig.savefig(os.path.join(OUT, 'layouts.pdf'))
plt.close(fig)

# 4. label agreement vs final success
fig, ax = plt.subplots(figsize=(4.2, 3.0))
fs = final.mean(1)
ax.scatter(AGREE, fs, s=36, color=SEED[0], edgecolor='white', linewidth=1.5, zorder=3)
nudge = {'Soccer': (-14, 6), 'Drawer Open': (-24, 6), 'Dial Turn': (6, -11), 'Button Press': (6, 3),
         'Hammer': (-34, 5), 'Peg Insert': (-50, 4), 'Sweep Into': (4, -11)}
for a, f, n in zip(AGREE, fs, NAMES):
    ax.annotate(n, (a, f), textcoords='offset points', xytext=nudge[n], fontsize=7.5, color=INK)
ax.axvline(50, color=MUTED, lw=0.8, ls='--')
ax.text(50.8, 8, 'coin flip', fontsize=7, color=MUTED)
ax.set_xlim(40, 95)
ax.set_ylim(0, 115)
ax.set_xlabel('Qwen labels agreeing with the simulator (%)')
ax.set_ylabel('Final success, mean of 3 seeds (%)')
fig.savefig(os.path.join(OUT, 'agreement_vs_success.pdf'))
plt.close(fig)

print('final', final.mean(1).round(1), final.mean().round(1))
print('last5', last5.mean(1).round(1), last5.mean().round(1))
print('new layouts', newl.mean(1).round(1), 'fixed', fixl.mean(1).round(1))
print('hours', [[round(runs[t, s][-1]['hours'], 1) for s in range(3)] for t in TASKS])

# 5. our method (Task 2) vs CoRe on the same 100 new layouts (numbers from coach_rl/results/summary.md, core_full.md)
T2_NAMES = ['Button\nPress', 'Hammer', 'Peg\nInsert', 'Soccer', 'Sweep\nInto', 'Drawer\nOpen', 'Dial\nTurn']
T2 = {
    'CoRe (Task 1 robots), new layouts': [36, 54, 4, 16, 19, 90, 37],
    'RL from zero, random layouts': [12, 50, 0, 26, 39, 98, 59],
    'Method 1: planning + RL (gate), with planning': [75, 92, 5, 83, 100, 100, 38],
    'Method 2: + VLM reward, with planning': [92, 87, 2, 82, 97, 100, 37],
}
fig, ax = plt.subplots(figsize=(7.2, 2.8))
bars(ax, T2_NAMES + ['Average'], [v + [np.mean(v)] for v in T2.values()], list(T2.keys()),
     [SEED[0], SEED[1], SEED[2], '#6250d6'], width=0.2, values=False)
ax.set_ylabel('Success on new layouts (%)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.27), ncol=2, fontsize=7.5)
fig.savefig(os.path.join(OUT, 'task2_vs_core.pdf'))
plt.close(fig)
