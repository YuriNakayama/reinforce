"""Run a uniformly random policy on a Gymnasium example env and report returns.

Usage (from the repo root):
    example/gymnasium/run.sh random cartpole
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import gymnasium as gym
import numpy as np

from ..envs import ENVS

logger = logging.getLogger(__name__)


def run_episode(env: gym.Env[Any, Any], seed: int) -> tuple[float, int]:
    """Play one episode with random actions; return (total reward, steps)."""
    env.reset(seed=seed)
    env.action_space.seed(seed)
    total_reward, steps, done = 0.0, 0, False
    while not done:
        _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        total_reward += float(reward)
        steps += 1
        done = terminated or truncated
    return total_reward, steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=sorted(ENVS), default="cartpole")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    env = gym.make(ENVS[args.env].gym_id)
    logger.info("obs: %s / action: %s", env.observation_space, env.action_space)
    returns = []
    for ep in range(args.episodes):
        ret, steps = run_episode(env, seed=args.seed + ep)
        returns.append(ret)
        logger.info("episode %2d  return=%7.1f  steps=%4d", ep, ret, steps)
    env.close()
    arr = np.asarray(returns)
    logger.info(
        "mean=%.1f  std=%.1f  min=%.1f  max=%.1f",
        arr.mean(),
        arr.std(),
        arr.min(),
        arr.max(),
    )


if __name__ == "__main__":
    main()
