"""Run the experiments in parallel, skip runs that already finished, and analyze results.

Usage
  python run_all.py --stage smoke                  # pipeline test (2 short runs)
  python run_all.py --stage secondary --jobs 4     # FetchReach: 10 runs
  python run_all.py --stage core --jobs 4          # FetchPush: 10 runs (required deliverable)
  python run_all.py --stage optional --jobs 4      # dense SAC: 5 runs
  python run_all.py --stage stretch --jobs 4       # HER ablations: 9 runs
  python run_all.py --stage required --jobs 4      # secondary + core in one go
  python run_all.py --stage core --dry-run         # just show what would run
  python run_all.py --stage core_standard --jobs 5 --device cuda   # standard profile on GPU

Safe to re-run: finished runs (CSV reaches the full budget) are skipped, and
unfinished ones restart from scratch. Logs go to logs/<run>.log.
Works on Windows, macOS and Linux.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config

SEEDS = config.SEEDS          # 5 seeds for core / secondary / optional
STRETCH_SEEDS = SEEDS[:3]     # 3 seeds for stretch ablations


def R(task, method, seed, steps=None, tag="", extra=(), profile="light"):
    return dict(task=task, method=method, seed=seed, steps=steps, tag=tag, extra=list(extra),
                profile=profile)


STAGES = {
    "smoke": [R("reach", m, 0, steps=20_000, tag="smoke") for m in ("her", "sac")],
    "secondary": [R("reach", m, s) for s in SEEDS for m in ("her", "sac")],
    "core": [R("push", m, s) for s in SEEDS for m in ("her", "sac")],
    "optional": [R("push_dense", "sac", s) for s in SEEDS],
    "stretch": [r for s in STRETCH_SEEDS for r in (
        R("push", "her", s, tag="k1", extra=["--k", "1"]),
        R("push", "her", s, tag="k8", extra=["--k", "8"]),
        R("push", "her", s, tag="final", extra=["--strategy", "final"]),
    )],
}
STAGES["required"] = STAGES["secondary"] + STAGES["core"]
# Second attempt with the standard (RL Zoo) profile on GPU. Push first: it is the long one.
# HER seeds first: if HER is not learning after a few hours, stop before spending GPU time on SAC.
STAGES["core_standard"] = [R("push", m, s, profile="standard") for m in ("her", "sac") for s in SEEDS]
STAGES["secondary_standard"] = [R("reach", m, s, profile="standard") for s in SEEDS for m in ("her", "sac")]
STAGES["optional_standard"] = [R("push_dense", "sac", s, profile="standard") for s in SEEDS]

ANALYSIS = {
    "smoke": [["--task", "reach", "--methods", "sac_smoke", "her_smoke"]],
    "secondary": [["--task", "reach", "--methods", "sac", "her"]],
    "core": [["--task", "push", "--methods", "sac", "her"]],
    "optional": [["--task", "push", "--methods", "sac", "her", "push_dense/sac"]],
    "stretch": [["--task", "push", "--methods", "sac", "her", "her_k1", "her_k8", "her_final"]],
    "required": [["--task", "reach", "--methods", "sac", "her"],
                 ["--task", "push", "--methods", "sac", "her"]],
    "core_standard": [["--task", "push", "--methods", "sac", "her", "sac_standard", "her_standard"]],
    "secondary_standard": [["--task", "reach", "--methods", "sac", "her", "sac_standard", "her_standard"]],
    "optional_standard": [["--task", "push", "--methods", "sac_standard", "her_standard",
                           "push_dense/sac_standard"]],
}


def run_name(r):
    prof = f"_{r['profile']}" if r["profile"] != "light" else ""
    return r["method"] + prof + (f"_{r['tag']}" if r["tag"] else "")


def label(r):
    return f"{r['task']}/{run_name(r)}/seed{r['seed']}"


def is_done(r):
    path = os.path.join("results", r["task"], run_name(r), f"seed{r['seed']}.csv")
    if not os.path.exists(path):
        return False
    budget = r["steps"] or config.BUDGETS[r["task"]]
    try:
        with open(path) as f:
            last = f.read().strip().splitlines()[-1]
        return int(last.split(",")[0]) >= budget
    except (ValueError, IndexError):
        return False


def command(r, threads, device="auto"):
    cmd = [sys.executable, "train.py", "--task", r["task"], "--method", r["method"],
           "--seed", str(r["seed"]), "--threads", str(threads), "--profile", r["profile"],
           "--device", device]
    if r["steps"]:
        cmd += ["--steps", str(r["steps"])]
    if r["tag"]:
        cmd += ["--tag", r["tag"]]
    return cmd + r["extra"]


def launch(r, threads, device):
    os.makedirs("logs", exist_ok=True)
    log = os.path.join("logs", label(r).replace("/", "__") + ".log")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    print(f"[start] {label(r)}  (log: {log})", flush=True)
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(command(r, threads, device), stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    return r, rc, time.time() - t0, log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=list(STAGES), required=True)
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                   help="runs at the same time (about one per physical CPU core)")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    runs = STAGES[args.stage]
    todo = [r for r in runs if not is_done(r)]
    print(f"Stage '{args.stage}': {len(runs)} runs, {len(runs) - len(todo)} already done, "
          f"{len(todo)} to run, {args.jobs} at a time.")
    threads = 1 if args.jobs > 1 else max(1, (os.cpu_count() or 2) // 2)

    if args.dry_run:
        for r in todo:
            print("  ", " ".join(command(r, threads, args.device)[1:]))
        return

    failures, t_start = [], time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = []
        for r in todo:
            futures.append(pool.submit(launch, r, threads, args.device))
        for i, fut in enumerate(as_completed(futures), 1):
            r, rc, dt, log = fut.result()
            status = "done " if rc == 0 else "FAILED"
            print(f"[{status}] {label(r)} in {dt/3600:.2f} h  ({i}/{len(todo)}, "
                  f"elapsed {(time.time()-t_start)/3600:.2f} h)", flush=True)
            if rc != 0:
                failures.append((label(r), log))

    if failures:
        print("\nFailed runs (see logs, fix, then re-run the same command to retry only these):")
        for name, log in failures:
            print(f"  {name}: {log}")
    else:
        print("\nAll runs finished. Analyzing...")
    for a in ANALYSIS[args.stage]:
        subprocess.run([sys.executable, "analyze.py"] + a)


if __name__ == "__main__":
    main()
