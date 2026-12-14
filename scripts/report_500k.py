#!/usr/bin/env python3
"""Recompute 500k final summaries and plots from the transcribed 60-run ledger.
No interpolation of unavailable checkpoint learning curves.
Requires pandas and matplotlib.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
data = root / "experimentation/results/stage500k"
df = pd.read_csv(data / "seed_results.csv")
methods = ["outcome_sparse", "core", "rrm_only", "env_dense", "env_sparse"]
tasks = ["button", "hammer", "dial", "peg"]
assert len(df) == 60 and not df.duplicated(["method", "task", "seed"]).any()
assert set(df.method) == set(methods) and set(df.task) == set(tasks)
assert set(df.seed) == {0, 1, 2}
assert (df.training_steps == 500000).all() and (df.final_eval_episodes == 50).all()
grouped = df.groupby(["method", "task"])
assert (grouped.size() == 3).all()
summary = grouped.agg(n_seeds=("seed", "size"),
    success_mean_pct=("final_success_rate_pct", "mean"),
    success_sample_sd_pct=("final_success_rate_pct", "std"),
    return_mean=("final_true_return", "mean"),
    return_sample_sd=("final_true_return", "std"),
    wall_hours_mean=("wall_hours", "mean"),
    wall_hours_sample_sd=("wall_hours", "std")).reset_index()
out = data / "generated"
out.mkdir(exist_ok=True)
summary.to_csv(out / "seed_averaged.csv", index=False)
for metric, label in [("final_success_rate_pct", "Final success (%)"),
                      ("final_true_return", "Mean episode environment return")]:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for task, ax in zip(tasks, axes.flat):
        for i, method in enumerate(methods):
            v = df.loc[(df.task == task) & (df.method == method), metric]
            ax.bar(i, v.mean(), yerr=v.std(), capsize=3, alpha=.6)
            ax.scatter([i-.09, i, i+.09], v, color="black", s=16, zorder=3)
        ax.set_xticks(range(len(methods)), ["Outcome", "CoRe", "RRM", "Dense", "Sparse"])
        ax.set_title(task.title())
        ax.set_ylabel(label)
        if metric == "final_success_rate_pct":
            ax.set_ylim(0, 165)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("500k final evaluation: mean ± sample SD, n=3")
    fig.savefig(out / (metric + ".png"), dpi=180)
    plt.close(fig)
print("Wrote summaries and plots:", out)
