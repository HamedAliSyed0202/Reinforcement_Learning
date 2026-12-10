"""Aggregate results across seeds: learning curves (mean +/- standard error) and summary table.

Usage:  python analyze.py --task push            # all methods found under results/push/
        python analyze.py --task push --methods sac her
        python analyze.py --task push --methods sac her push_dense/sac   # add dense baseline
Outputs: figures/<task>_success.png, _return.png, _goal_dist.png
         figures/<task>_summary.md and .csv
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed trapz
LABELS = {"sac": "SAC (light)", "her": "SAC+HER (light)", "push_dense/sac": "SAC dense (light)",
          "sac_standard": "SAC", "her_standard": "SAC+HER", "push_dense/sac_standard": "SAC (dense reward)"}
COLORS = {"sac": "tab:orange", "her": "tab:blue", "push_dense/sac": "tab:green",
          "sac_standard": "tab:red", "her_standard": "tab:purple", "push_dense/sac_standard": "tab:olive"}
THRESHOLDS = [0.2, 0.5, 0.8]


def load(task, method):
    # "method" may also be "<other_task>/<method>", e.g. push_dense/sac, to overlay another task
    folder = os.path.join("results", method) if "/" in method else os.path.join("results", task, method)
    files = sorted(glob.glob(os.path.join(folder, "seed*.csv")))
    runs = [pd.read_csv(f) for f in files]
    if not runs:
        return None
    n = min(len(r) for r in runs)  # align on evaluations every seed has completed
    steps = runs[0]["timesteps"].values[:n]
    stack = lambda col: np.stack([r[col].values[:n] for r in runs])  # noqa: E731
    return dict(steps=steps, n_seeds=len(runs), success=stack("success_rate"),
                ret=stack("mean_return"), dist=stack("mean_final_goal_dist"))


def mean_se(x):
    m = x.mean(0)
    se = x.std(0, ddof=1) / np.sqrt(x.shape[0]) if x.shape[0] > 1 else np.zeros_like(m)
    return m, se


def fmt(vals):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return "-"
    se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return f"{vals.mean():.3g} ± {se:.2g}"


def summarize(d):
    row = {"seeds": d["n_seeds"]}
    row["final success (last 3 evals)"] = fmt(d["success"][:, -3:].mean(1))
    for thr in THRESHOLDS:
        reached = []
        for s in d["success"]:
            idx = np.argmax(s >= thr) if np.any(s >= thr) else None
            if idx is not None:
                reached.append(d["steps"][idx])
        label = f"steps to {int(thr*100)}%"
        row[label] = (fmt(reached) + f" ({len(reached)}/{d['n_seeds']})") if reached \
            else f"not reached (0/{d['n_seeds']})"
    span = d["steps"][-1] - d["steps"][0]
    auc = _trapz(d["success"], d["steps"], axis=1) / span if span > 0 else d["success"][:, 0]
    row["normalized AUC"] = fmt(auc)
    row["final return"] = fmt(d["ret"][:, -3:].mean(1))
    row["final goal dist (m)"] = fmt(d["dist"][:, -3:].mean(1))
    return row


def plot(task, data, key, ylabel, fname):
    plt.figure(figsize=(6, 4))
    for method, d in data.items():
        m, se = mean_se(d[key])
        lbl = f"{LABELS.get(method, method)} (n={d['n_seeds']})"
        c = COLORS.get(method)
        plt.plot(d["steps"], m, label=lbl, color=c)
        plt.fill_between(d["steps"], m - se, m + se, alpha=0.25, color=c)
    plt.xlabel("Environment steps")
    plt.ylabel(ylabel)
    plt.title(f"{task}: {ylabel} (mean ± SE over seeds)")
    plt.xlim(left=0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--methods", nargs="*", default=None)
    args = p.parse_args()

    methods = args.methods or sorted(os.listdir(os.path.join("results", args.task)))
    data = {m: d for m in methods if (d := load(args.task, m)) is not None}
    if not data:
        raise SystemExit(f"No results found in results/{args.task}/")

    os.makedirs("figures", exist_ok=True)
    base = os.path.join("figures", args.task)
    plot(args.task, data, "success", "Success rate", base + "_success.png")
    plot(args.task, data, "ret", "Average return", base + "_return.png")
    plot(args.task, data, "dist", "Final goal distance (m)", base + "_goal_dist.png")

    table = pd.DataFrame({LABELS.get(m, m): summarize(d) for m, d in data.items()}).T
    table.to_csv(base + "_summary.csv")
    with open(base + "_summary.md", "w") as f:
        try:
            f.write(table.to_markdown())
        except ImportError:  # tabulate not installed
            f.write(table.to_string())
    print(table.to_string())
    print(f"\nSaved figures and tables to figures/{args.task}_*")


if __name__ == "__main__":
    main()
