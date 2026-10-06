"""PPO (Stable-Baselines3) on the Gymnasium examples, rl-zoo3 tuned hyperparameters.

Usage (from the repo root):
    example/gymnasium/run.sh train ppo cartpole 0
"""

from __future__ import annotations

from typing import Any

from stable_baselines3 import PPO

from ..lib.sb3_eval import run

# rl-baselines3-zoo hyperparams/ppo.yml
HYPER: dict[str, dict[str, Any]] = {
    "cartpole": {
        "n_envs": 8, "n_timesteps": 100_000, "n_steps": 32, "batch_size": 256,
        "gae_lambda": 0.8, "gamma": 0.98, "n_epochs": 20, "ent_coef": 0.0,
        "learning_rate": "lin_0.001", "clip_range": "lin_0.2",
    },
    "acrobot": {
        "normalize": True, "n_envs": 16, "n_timesteps": 1_000_000, "n_steps": 256,
        "gae_lambda": 0.94, "gamma": 0.99, "n_epochs": 4, "ent_coef": 0.0,
    },
    "mountaincar": {
        "normalize": True, "n_envs": 16, "n_timesteps": 1_000_000, "n_steps": 16,
        "gae_lambda": 0.98, "gamma": 0.99, "n_epochs": 4, "ent_coef": 0.0,
    },
    "lunarlander": {
        "n_envs": 16, "n_timesteps": 1_000_000, "n_steps": 1024, "batch_size": 64,
        "gae_lambda": 0.98, "gamma": 0.999, "n_epochs": 4, "ent_coef": 0.01,
    },
}  # fmt: skip

TRAIN_KEYS: dict[str, str] = {
    "loss": "train/loss",
    "value_loss": "train/value_loss",
    "entropy_loss": "train/entropy_loss",
}

if __name__ == "__main__":
    run("ppo", PPO, HYPER, TRAIN_KEYS)
