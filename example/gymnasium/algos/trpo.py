"""TRPO (sb3-contrib) on the Gymnasium examples, rl-zoo3 tuned hyperparameters.

Usage (from the repo root):
    example/gymnasium/run.sh train trpo cartpole 0
"""

from __future__ import annotations

from typing import Any

from sb3_contrib import TRPO

from ..lib.sb3_eval import run

# rl-baselines3-zoo hyperparams/trpo.yml (unlisted keys = sb3-contrib defaults)
HYPER: dict[str, dict[str, Any]] = {
    "cartpole": {
        "n_envs": 2, "n_timesteps": 100_000, "n_steps": 512, "batch_size": 512,
        "cg_damping": 1e-3, "gae_lambda": 0.98, "gamma": 0.99,
        "learning_rate": 1e-3, "n_critic_updates": 20,
    },
    "acrobot": {"normalize": True, "n_envs": 2, "n_timesteps": 100_000, "n_steps": 1024},
    "mountaincar": {
        "normalize": True, "n_envs": 2, "n_timesteps": 100_000, "n_steps": 1024,
        "n_critic_updates": 20,
    },
    "lunarlander": {
        "n_envs": 2, "n_timesteps": 200_000, "n_steps": 512, "cg_damping": 0.01,
        "gae_lambda": 0.98, "gamma": 0.99, "learning_rate": 1e-3,
        "n_critic_updates": 15,
    },
}  # fmt: skip

TRAIN_KEYS: dict[str, str] = {
    "value_loss": "train/value_loss",
    "kl": "train/kl_divergence_loss",
}

if __name__ == "__main__":
    run("trpo", TRPO, HYPER, TRAIN_KEYS)
