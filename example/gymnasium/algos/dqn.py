"""DQN (Stable-Baselines3) on the Gymnasium examples, rl-zoo3 tuned hyperparameters.

Usage (from the repo root):
    example/gymnasium/run.sh train dqn cartpole 0
"""

from __future__ import annotations

from typing import Any

from stable_baselines3 import DQN

from ..lib.sb3_eval import run

# rl-baselines3-zoo hyperparams/dqn.yml
HYPER: dict[str, dict[str, Any]] = {
    "cartpole": {
        "n_timesteps": 50_000, "learning_rate": 2.3e-3, "batch_size": 64,
        "buffer_size": 100_000, "learning_starts": 1_000, "gamma": 0.99,
        "target_update_interval": 10, "train_freq": 256, "gradient_steps": 128,
        "exploration_fraction": 0.16, "exploration_final_eps": 0.04,
        "policy_kwargs": {"net_arch": [256, 256]},
    },
    "acrobot": {
        "n_timesteps": 100_000, "learning_rate": 6.3e-4, "batch_size": 128,
        "buffer_size": 50_000, "learning_starts": 0, "gamma": 0.99,
        "target_update_interval": 250, "train_freq": 4, "gradient_steps": -1,
        "exploration_fraction": 0.12, "exploration_final_eps": 0.1,
        "policy_kwargs": {"net_arch": [256, 256]},
    },
    "mountaincar": {
        "n_timesteps": 120_000, "learning_rate": 4e-3, "batch_size": 128,
        "buffer_size": 10_000, "learning_starts": 1_000, "gamma": 0.98,
        "target_update_interval": 600, "train_freq": 16, "gradient_steps": 8,
        "exploration_fraction": 0.2, "exploration_final_eps": 0.07,
        "policy_kwargs": {"net_arch": [256, 256]},
    },
    "lunarlander": {
        "n_timesteps": 100_000, "learning_rate": 6.3e-4, "batch_size": 128,
        "buffer_size": 50_000, "learning_starts": 0, "gamma": 0.99,
        "target_update_interval": 250, "train_freq": 4, "gradient_steps": -1,
        "exploration_fraction": 0.12, "exploration_final_eps": 0.1,
        "policy_kwargs": {"net_arch": [256, 256]},
    },
}  # fmt: skip

TRAIN_KEYS: dict[str, str] = {
    "loss": "train/loss",
    "epsilon": "rollout/exploration_rate",
}

if __name__ == "__main__":
    run("dqn", DQN, HYPER, TRAIN_KEYS)
