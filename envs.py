"""Helper to create Fetch environments regardless of gymnasium-robotics version."""
import gymnasium as gym

try:
    import gymnasium_robotics
    if hasattr(gym, "register_envs"):      # gymnasium >= 1.0
        gym.register_envs(gymnasium_robotics)
except ImportError as e:
    raise ImportError("Install gymnasium-robotics: pip install gymnasium-robotics") from e


def make_env(env_id: str, seed: int | None = None):
    env = gym.make(env_id)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def fetch_ids():
    return sorted(k for k in gym.registry.keys() if k.startswith("Fetch"))
