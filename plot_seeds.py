"""Per-seed figures (the mean curve hides that Push is learned suddenly, at different times per seed).

Usage
  python plot_seeds.py --task push --method her_standard              # all seeds overlaid
  python plot_seeds.py --task push --method her_standard --seed 3     # one seed: success + goal distance

Outputs: figures/<task>_<method>_per_seed.png  and  figures/<task>_<method>_seed<N>_phases.png
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_all(task, method):
    runs = {}
    for f in sorted(glob.glob(os.path.join("results", task, method, "seed*.csv"))):
        runs[int(re.search(r"seed(\d+)", f).group(1))] = pd.read_csv(f)
    if not runs:
        raise SystemExit(f"No CSVs in results/{task}/{method}/")
    return runs


def per_seed(task, method, runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for seed, df in runs.items():
        axes[0].plot(df["timesteps"], df["success_rate"], label=f"seed {seed}")
        axes[1].plot(df["timesteps"], df["mean_final_goal_dist"], label=f"seed {seed}")
    axes[0].set_ylabel("Success rate")
    axes[1].set_ylabel("Final goal distance (m)")
    axes[1].axhline(0.05, ls="--", c="gray", lw=1, label="success threshold (5 cm)")
    for ax in axes:
        ax.set_xlabel("Environment steps")
        ax.grid(alpha=0.3)
        ax.set_xlim(left=0)
    axes[1].legend(fontsize=8)
    fig.suptitle(f"{task}: {method}, individual seeds")
    fig.tight_layout()
    out = os.path.join("figures", f"{task}_{method}_per_seed.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


def phases(task, method, seed, df):
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(df["timesteps"], df["success_rate"], c="tab:blue", label="success rate")
    ax1.set_xlabel("Environment steps")
    ax1.set_ylabel("Success rate", color="tab:blue")
    ax1.set_ylim(-0.02, 1.02)
    ax2 = ax1.twinx()
    ax2.plot(df["timesteps"], df["mean_final_goal_dist"], c="tab:red", label="final goal distance")
    ax2.axhline(0.05, ls="--", c="gray", lw=1)
    ax2.set_ylabel("Final goal distance (m)", color="tab:red")
    ax1.grid(alpha=0.3)
    ax1.set_xlim(left=0)
    fig.suptitle(f"{task}: {method}, seed {seed}")
    fig.tight_layout()
    out = os.path.join("figures", f"{task}_{method}_seed{seed}_phases.png")
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    os.makedirs("figures", exist_ok=True)
    runs = load_all(args.task, args.method)
    if args.seed is None:
        per_seed(args.task, args.method, runs)
    else:
        phases(args.task, args.method, args.seed, runs[args.seed])


if __name__ == "__main__":
    main()
