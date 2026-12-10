"""Independent check of hindsight relabeling (the "small validation script" from the proposal).

Part A - my own 'future' relabeling on raw trajectories:
    shows how relabeling turns all-failure episodes into transitions with reward 0.
Part B - audit of Stable-Baselines3's HerReplayBuffer:
    (1) every sampled reward equals compute_reward(next achieved goal, sampled desired goal)
    (2) the fraction of relabeled samples is close to k/(k+1) (0.8 for k=4)
    (3) every relabeled goal is a goal that was actually achieved in the buffer

Usage:  python validate_her.py --task push
"""
import argparse

import numpy as np
from stable_baselines3 import HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv

import config
from envs import make_env


def collect_episodes(env, n_episodes, rng):
    """Random-policy episodes as lists of (achieved_goal_after_step, desired_goal, reward)."""
    episodes = []
    for _ in range(n_episodes):
        obs, info = env.reset(seed=int(rng.integers(1e9)))
        ep, done = [], False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            ep.append((obs["achieved_goal"].copy(), obs["desired_goal"].copy(), float(r)))
            done = term or trunc
        episodes.append(ep)
    return episodes


def future_relabel(episode, compute_reward, rng):
    """For each transition t, pick j uniformly from t..T-1 and use achieved_goal(j) as the goal."""
    T = len(episode)
    new_rewards = []
    for t in range(T):
        j = rng.integers(t, T)
        g_new = episode[j][0]
        new_rewards.append(float(compute_reward(episode[t][0], g_new, {})))
    return new_rewards


def part_a(env, rng, n_episodes=50):
    print("\n--- Part A: my own 'future' relabeling on random-policy episodes ---")
    eps = collect_episodes(env, n_episodes, rng)
    orig = np.array([r for ep in eps for (_, _, r) in ep])
    relab = np.array([r for ep in eps for r in future_relabel(ep, env.unwrapped.compute_reward, rng)])
    ep_success = np.mean([ep[-1][2] == 0.0 for ep in eps])
    print(f"episodes reaching the real goal         : {ep_success:.2%}")
    print(f"transitions with reward 0 (original)    : {np.mean(orig == 0):.2%}")
    print(f"transitions with reward 0 (relabeled)   : {np.mean(relab == 0):.2%}")
    print("-> relabeling creates the non-(-1) learning signal that sparse SAC lacks.")


def part_b(env_id, rng, k=4, n_episodes=40, n_samples=20_000):
    print(f"\n--- Part B: auditing SB3 HerReplayBuffer (k={k}, future) ---")
    venv = DummyVecEnv([lambda: make_env(env_id)])
    venv.seed(int(rng.integers(1e6)))
    buf = HerReplayBuffer(
        buffer_size=n_episodes * 60, observation_space=venv.observation_space,
        action_space=venv.action_space, env=venv, device="cpu",
        n_sampled_goal=k, goal_selection_strategy="future",
    )
    obs = venv.reset()
    finished = 0
    while finished < n_episodes:
        action = np.array([venv.action_space.sample()])
        next_obs, reward, done, infos = venv.step(action)
        real_next = {key: v.copy() for key, v in next_obs.items()}
        if done[0]:  # VecEnv auto-resets; the true last observation is in the info dict
            for key, v in infos[0]["terminal_observation"].items():
                real_next[key][0] = v
            finished += 1
        buf.add(obs, real_next, action, reward, done, infos)
        obs = next_obs

    s = buf.sample(n_samples)
    desired = s.observations["desired_goal"].cpu().numpy()
    next_ach = s.next_observations["achieved_goal"].cpu().numpy()
    rewards = s.rewards.cpu().numpy().ravel()

    # (1) reward consistency
    recomputed = venv.envs[0].unwrapped.compute_reward(next_ach, desired, {})
    mismatch = np.sum(~np.isclose(rewards, recomputed))
    print(f"(1) reward mismatches                    : {mismatch} / {n_samples}")

    # (2) relabel fraction
    stored_goals = buf.observations["desired_goal"][: buf.pos, 0]
    stored_ach = buf.next_observations["achieved_goal"][: buf.pos, 0]
    orig_set = {tuple(np.round(g, 8)) for g in stored_goals}
    is_relabeled = np.array([tuple(np.round(g, 8)) not in orig_set for g in desired])
    print(f"(2) relabeled fraction                   : {is_relabeled.mean():.3f} "
          f"(expected ~ {k/(k+1):.3f})")

    # (3) relabeled goals were actually achieved
    ach_set = {tuple(np.round(g, 8)) for g in stored_ach}
    ok = np.mean([tuple(np.round(g, 8)) in ach_set for g in desired[is_relabeled]])
    print(f"(3) relabeled goals found among achieved : {ok:.2%}")
    print(f"    reward 0 among relabeled / original  : "
          f"{np.mean(rewards[is_relabeled] == 0):.2%} / {np.mean(rewards[~is_relabeled] == 0):.2%}")
    venv.close()
    passed = mismatch == 0 and abs(is_relabeled.mean() - k / (k + 1)) < 0.05 and ok > 0.999
    print("\nRESULT:", "PASS" if passed else "CHECK OUTPUT ABOVE")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="push", choices=list(config.ENVS))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    env_id = config.ENVS[args.task]
    env = make_env(env_id, seed=args.seed)
    print(f"Validating HER on {env_id}")
    part_a(env, rng)
    part_b(env_id, rng, k=config.HER_KWARGS["n_sampled_goal"])
    env.close()


if __name__ == "__main__":
    main()
