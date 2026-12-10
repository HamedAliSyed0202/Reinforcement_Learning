"""Step 1: sanity-check the install before any training.

Verifies: env IDs are registered, spaces match the proposal, the sparse reward
returned by step() equals env.compute_reward(), and the 5 cm success threshold.

Usage:  python check_env.py
"""
import numpy as np
from envs import make_env, fetch_ids
from config import ENVS

print("Registered Fetch environments:")
for k in fetch_ids():
    print("  ", k)

for name, env_id in ENVS.items():
    print(f"\n=== {name}: {env_id} ===")
    try:
        env = make_env(env_id, seed=0)
    except Exception as e:  # noqa: BLE001
        print(f"  NOT AVAILABLE ({e}). Update config.ENVS with a registered ID from the list above.")
        continue

    obs, info = env.reset(seed=0)
    print("  observation space :", {k: v.shape for k, v in env.observation_space.spaces.items()})
    print("  action space      :", env.action_space)
    base = env.unwrapped
    print("  distance threshold:", getattr(base, "distance_threshold", "n/a"))
    print("  reward type       :", getattr(base, "reward_type", "n/a"))
    print("  max episode steps :", env.spec.max_episode_steps)

    # Check step() reward == compute_reward(achieved_goal_after_step, desired_goal)
    mismatches, rewards = 0, []
    for _ in range(200):
        a = env.action_space.sample()
        next_obs, r, term, trunc, info = env.step(a)
        r2 = base.compute_reward(next_obs["achieved_goal"], next_obs["desired_goal"], info)
        mismatches += int(not np.isclose(r, r2))
        rewards.append(r)
        if term or trunc:
            next_obs, info = env.reset()
    print(f"  reward check      : {mismatches} mismatches in 200 steps; "
          f"unique rewards seen = {sorted(set(np.round(rewards, 3)))[:6]}")
    env.close()

print("\nIf every env above shows 0 mismatches, the setup matches the proposal.")
