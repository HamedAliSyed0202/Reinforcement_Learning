"""Shared settings. SAC and SAC+HER use IDENTICAL values so HER is the only independent variable.

Starting point loosely follows the RL Baselines3 Zoo settings for the Fetch tasks.
Change values here only (never per-method) and only after pilot runs.
"""

# --- Environments -----------------------------------------------------------
# Confirm these IDs with check_env.py; if your install registers a different
# version (e.g. -v3), change them here and everywhere stays consistent.
ENVS = {
    "reach": "FetchReach-v4",
    "push": "FetchPush-v4",
    "push_dense": "FetchPushDense-v4",
    "pickplace": "FetchPickAndPlace-v4",
}

# Planned training budgets (fair common limits, not convergence guarantees).
# These are the proposal's original budgets. A pilot run measured ~90 steps/s per
# run on the project machine (32 logical CPUs), so all runs fit when run in parallel.
BUDGETS = {
    "reach": 100_000,
    "push": 500_000,
    "push_dense": 1_000_000,
    "pickplace": 1_000_000,
}

# Evaluation every N env steps, with N_EVAL_EPISODES deterministic episodes
EVAL_FREQ = {"reach": 2_000, "push": 10_000, "push_dense": 10_000, "pickplace": 10_000}
N_EVAL_EPISODES = 50

SEEDS = [0, 1, 2, 3, 4]

# --- SAC hyperparameters (shared by every method) ---------------------------
# Two profiles. Within a profile, SAC and SAC+HER use IDENTICAL values.
#  "light":    reduced update budget used for the first full run (0.4 updates per
#              env step, 2x256 networks). Results stored as results/<task>/sac, her.
#  "standard": the RL Baselines3 Zoo setting for FetchPush (1 update per env step,
#              3x512 networks, batch 512, gamma 0.98, tau 0.005). Needs a GPU.
#              Results stored as results/<task>/sac_standard, her_standard.
PROFILES = {
    "light": dict(
        learning_rate=1e-3,
        buffer_size=1_000_000,
        batch_size=256,
        gamma=0.95,
        tau=0.05,
        learning_starts=1_000,
        train_freq=(1, "episode"),   # 20 updates after each 50-step episode
        gradient_steps=20,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
    ),
    "standard": dict(
        learning_rate=1e-3,
        buffer_size=500_000,
        batch_size=512,
        gamma=0.98,
        tau=0.005,
        learning_starts=1_000,
        train_freq=1,                # 1 update per env step
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[512, 512, 512]),
    ),
}
SAC_KWARGS = PROFILES["light"]  # backward compatibility

# --- HER settings (only used by method "her") -------------------------------
# SB3 convention: n_sampled_goal=k means each sampled transition is relabeled
# with probability k/(k+1) (k=4 -> 0.8). It does NOT store k extra copies.
HER_KWARGS = dict(
    n_sampled_goal=4,
    goal_selection_strategy="future",
)
