"""A2C (Stable-Baselines3) on the Gymnasium examples, rl-zoo3 tuned hyperparameters.

Usage (from the repo root):
    example/gymnasium/run.sh train a2c cartpole 0
"""

from __future__ import annotations

from typing import Any

from stable_baselines3 import A2C

from ..lib.sb3_eval import run

# rl-baselines3-zoo hyperparams/a2c.yml (unlisted keys = SB3 defaults)
HYPER: dict[str, dict[str, Any]] = {
    "cartpole": {"n_envs": 8, "n_timesteps": 500_000, "ent_coef": 0.0},
    "acrobot": {"normalize": True, "n_envs": 16, "n_timesteps": 500_000, "ent_coef": 0.0},
    "mountaincar": {"normalize": True, "n_envs": 16, "n_timesteps": 1_000_000, "ent_coef": 0.0},
    "lunarlander": {
        "n_envs": 8, "n_timesteps": 200_000, "gamma": 0.995, "n_steps": 5,
        "learning_rate": "lin_0.00083", "ent_coef": 0.00001,
    },
}  # fmt: skip

TRAIN_KEYS: dict[str, str] = {
    "value_loss": "train/value_loss",
    "policy_loss": "train/policy_loss",
    "entropy_loss": "train/entropy_loss",
}

if __name__ == "__main__":
    run("a2c", A2C, HYPER, TRAIN_KEYS)
