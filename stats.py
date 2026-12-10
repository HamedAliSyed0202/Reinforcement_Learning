"""Per-seed numbers and Welch t-tests used in the paper.

Usage:  python stats.py
(needs scipy for p-values:  python -m pip install scipy)
"""
import glob
import os
import re

import numpy as np
import pandas as pd

_trapz = getattr(np, "trapezoid", None) or np.trapz

COMPARISONS = [
    ("reach", "sac", "her"),
    ("push", "sac", "her"),
    ("push", "sac_standard", "her_standard"),
]


def per_seed(task, method):
    rows = []
    for f in sorted(glob.glob(os.path.join("results", task, method, "seed*.csv"))):
        df = pd.read_csv(f)
        s, t = df["success_rate"].values, df["timesteps"].values
        hit50 = t[np.argmax(s >= 0.5)] if np.any(s >= 0.5) else np.nan
        rows.append(dict(seed=int(re.search(r"seed(\d+)", f).group(1)),
                         final_success=s[-3:].mean(),
                         steps_to_50=hit50,
                         auc=_trapz(s, t) / (t[-1] - t[0]),
                         final_goal_dist=df["mean_final_goal_dist"].values[-3:].mean()))
    return pd.DataFrame(rows).set_index("seed")


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return "n/a (fewer than 2 seeds)"
    try:
        from scipy.stats import ttest_ind
        r = ttest_ind(a, b, equal_var=False)
        return f"t = {r.statistic:.2f}, p = {r.pvalue:.3f}"
    except ImportError:
        t = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        return f"t = {t:.2f} (install scipy for p-value)"


for task, m_base, m_her in COMPARISONS:
    if not glob.glob(os.path.join("results", task, m_her, "seed*.csv")):
        continue
    A, B = per_seed(task, m_base), per_seed(task, m_her)
    print(f"\n===== {task}: {m_base} vs {m_her} =====")
    print(f"--- {m_base} per seed ---\n{A.round(3)}")
    print(f"--- {m_her} per seed ---\n{B.round(3)}")
    for col in ["final_success", "auc", "steps_to_50"]:
        print(f"{col:15s}: {m_her} vs {m_base}: {welch(B[col], A[col])}")