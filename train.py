"""Train SAC (baseline) or SAC+HER on a Fetch task and log evaluation metrics.

Examples
  python train.py --task reach --method her --seed 0
  python train.py --task push  --method sac --seed 3
  python train.py --task push_dense --method sac --seed 0     # optional dense baseline
  python train.py --task push --method her --seed 0 --k 8 --tag k8   # stretch ablation
  python train.py --task reach --method her --seed 0 --steps 20000   # quick smoke test

Output: results/<task>/<method>[_<tag>]/seed<seed>.csv  (one row per evaluation)
        models/<task>/<method>[_<tag>]/seed<seed>.zip
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

import config
from envs import make_env


class FetchEvalCallback(BaseCallback):
    """Every eval_freq env steps, run n_episodes deterministic episodes and log:
    success rate (primary), mean return, mean final achieved-to-desired goal distance."""

    def __init__(self, eval_env, eval_freq, n_episodes, csv_path, eval_seed):
        super().__init__()
        self.eval_env, self.eval_freq, self.n_episodes = eval_env, eval_freq, n_episodes
        self.csv_path, self.eval_seed = csv_path, eval_seed
        self.t0 = None

    def _evaluate(self):
        successes, returns, dists = [], [], []
        for ep in range(self.n_episodes):
            # Fixed eval seeds -> every checkpoint and method sees the same goals
            obs, info = self.eval_env.reset(seed=self.eval_seed + ep)
            done, ep_ret = False, 0.0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = self.eval_env.step(action)
                ep_ret += float(r)
                done = term or trunc
            successes.append(float(info.get("is_success", 0.0)))
            returns.append(ep_ret)
            dists.append(float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])))
        return np.mean(successes), np.mean(returns), np.mean(dists)

    def _log(self):
        sr, ret, dist = self._evaluate()
        row = [self.num_timesteps, sr, ret, dist, time.time() - self.t0]
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"[eval] steps={self.num_timesteps:>8d}  success={sr:.2f}  "
              f"return={ret:7.2f}  final_dist={dist:.3f}  ({row[-1]/60:.1f} min)", flush=True)

    def _on_training_start(self):
        self.t0 = time.time()
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "success_rate", "mean_return",
                                    "mean_final_goal_dist", "wall_time_s"])
        self._log()  # step-0 evaluation (untrained policy)

    def _on_step(self):
        if self.num_timesteps % 1000 == 0:  # lightweight heartbeat with training speed
            el = time.time() - self.t0
            print(f"[progress] steps={self.num_timesteps:>8d}  {self.num_timesteps/el:6.1f} steps/s  "
                  f"({el/60:.1f} min)", flush=True)
        if self.num_timesteps % self.eval_freq == 0:
            self._log()
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(config.ENVS), required=True)
    p.add_argument("--method", choices=["sac", "her"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="override planned budget")
    p.add_argument("--k", type=int, default=None, help="HER n_sampled_goal (ablation)")
    p.add_argument("--strategy", choices=["future", "final", "episode"], default=None)
    p.add_argument("--tag", default="", help="suffix for ablation runs, e.g. k8")
    p.add_argument("--profile", choices=list(config.PROFILES), default="light",
                   help="hyperparameter profile; non-light profiles are stored as <method>_<profile>")
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=None,
                   help="torch CPU threads; use 1 when running several jobs in parallel")
    args = p.parse_args()

    env_id = config.ENVS[args.task]
    steps = args.steps or config.BUDGETS[args.task]
    run_name = args.method + (f"_{args.profile}" if args.profile != "light" else "") \
        + (f"_{args.tag}" if args.tag else "")
    out_dir = os.path.join("results", args.task, run_name)
    model_dir = os.path.join("models", args.task, run_name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    if args.threads:
        torch.set_num_threads(args.threads)
    set_random_seed(args.seed)
    torch.manual_seed(args.seed)
    env = make_env(env_id, seed=args.seed)
    eval_env = make_env(env_id, seed=10_000 + args.seed)

    sac_kwargs = dict(config.PROFILES[args.profile])
    if args.method == "her":
        her_kwargs = dict(config.HER_KWARGS)
        if args.k is not None:
            her_kwargs["n_sampled_goal"] = args.k
        if args.strategy is not None:
            her_kwargs["goal_selection_strategy"] = args.strategy
        sac_kwargs.update(replay_buffer_class=HerReplayBuffer, replay_buffer_kwargs=her_kwargs)
        print("HER settings:", her_kwargs)
    # method "sac": default DictReplayBuffer, no relabeling. Everything else identical.

    model = SAC("MultiInputPolicy", env, seed=args.seed, device=args.device, verbose=0, **sac_kwargs)

    cb = FetchEvalCallback(eval_env, config.EVAL_FREQ[args.task], config.N_EVAL_EPISODES,
                           os.path.join(out_dir, f"seed{args.seed}.csv"), eval_seed=10_000)
    print(f"Training {run_name} on {env_id}, seed {args.seed}, {steps:,} steps, "
          f"profile={args.profile}, device={model.device}")
    model.learn(total_timesteps=steps, callback=cb)
    model.save(os.path.join(model_dir, f"seed{args.seed}"))
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
