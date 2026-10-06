"""SB3 glue: build an agent from rl-zoo3 hyperparameters, then evaluate + log +
film every `eval_interval` env steps.

Stable-Baselines3 (and torch) are not project deps; run.sh adds them with
`uv run --with ...`.
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import KVWriter, Logger
from stable_baselines3.common.vec_env import VecNormalize

from ..envs import ENVS, EnvSpec
from .common import eval_and_log, prepare_run_dir

# rl-zoo3 keys that configure the run rather than the algorithm.
RUN_KEYS: tuple[str, ...] = ("n_timesteps", "n_envs", "normalize")
EVAL_POINTS: int = 20  # evaluations per run unless --eval-interval is given


class LastValues(KVWriter):
    """Logger sink that keeps the most recently dumped value of every key."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}

    def write(
        self,
        key_values: dict[str, Any],
        key_excluded: dict[str, tuple[str, ...]],
        step: int = 0,
    ) -> None:
        self.values.update(key_values)

    def close(self) -> None:
        pass


class EvalLogCallback(BaseCallback):
    """Run eval_and_log whenever num_timesteps crosses a multiple of the interval.

    `train_keys` maps a metrics.jsonl column to an SB3 logger key
    (e.g. {"loss": "train/loss"}); SB3's own console output is replaced by it.
    """

    def __init__(
        self,
        spec: EnvSpec,
        run_dir: Path,
        eval_interval: int,
        eval_episodes: int,
        video: bool,
        train_keys: dict[str, str],
    ) -> None:
        super().__init__()
        self.spec = spec
        self.run_dir = run_dir
        self.eval_interval = eval_interval
        self.eval_episodes = eval_episodes
        self.video = video
        self.train_keys = train_keys
        self.capture = LastValues()
        self.last_eval = 0
        self.n_episodes = 0  # finished training episodes (all envs)
        self.start = time.perf_counter()

    def _init_callback(self) -> None:
        self.model.set_logger(Logger(folder=None, output_formats=[self.capture]))

    def _on_step(self) -> bool:
        self.n_episodes += int(np.sum(self.locals["dones"]))
        if (
            self.num_timesteps // self.eval_interval
            > self.last_eval // self.eval_interval
        ):
            self._evaluate()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self.last_eval:
            self._evaluate()

    def _normalize(self, obs: np.ndarray) -> np.ndarray:
        vn = self.model.get_vec_normalize_env()
        return vn.normalize_obs(obs) if vn is not None else obs  # type: ignore[return-value]

    def _act(self, obs: np.ndarray) -> int:
        action, _ = self.model.predict(self._normalize(obs), deterministic=True)
        return int(action)

    def _value(self, obs: np.ndarray) -> float:
        """The agent's own V(s): critic for actor-critic, greedy max Q for DQNs.

        With VecNormalize the critic learns scaled rewards, so scale back.
        """
        policy: Any = self.model.policy
        tensor, _ = policy.obs_to_tensor(self._normalize(obs))
        with torch.no_grad():
            if hasattr(policy, "predict_values"):  # PPO / A2C / TRPO
                v = policy.predict_values(tensor)
            elif hasattr(policy, "quantile_net"):  # QR-DQN: mean over quantiles
                v = policy.quantile_net(tensor).mean(dim=1).max(dim=1).values
            else:  # DQN
                v = policy.q_net(tensor).max(dim=1).values
        scale = 1.0
        vn = self.model.get_vec_normalize_env()
        if vn is not None and vn.norm_reward:
            scale = float(np.sqrt(vn.ret_rms.var + vn.epsilon))
        return float(v.flatten()[0]) * scale

    def _evaluate(self) -> None:
        step = self.num_timesteps
        recent = [ep["r"] for ep in list(self.model.ep_info_buffer or [])[-20:]]
        train_stats = {
            "train_episodes": float(self.n_episodes),
            "train_return": float(np.mean(recent)) if recent else float("nan"),
            **{
                col: float(self.capture.values.get(key, float("nan")))
                for col, key in self.train_keys.items()
            },
            "sps": step / (time.perf_counter() - self.start),
        }
        eval_and_log(
            self.spec,
            self._act,
            self.run_dir,
            step,
            self.eval_episodes,
            self.video,
            train_stats,
            value_fn=self._value,
            gamma=float(getattr(self.model, "gamma", 0.99)),
        )
        self.last_eval = step


def algo_kwargs(hyper: dict[str, Any]) -> dict[str, Any]:
    """rl-zoo3 values -> SB3 kwargs ("lin_x" becomes a linear schedule x -> 0)."""
    out: dict[str, Any] = {}
    for k, v in hyper.items():
        if k in RUN_KEYS:
            continue
        if isinstance(v, str) and v.startswith("lin_"):
            v = _linear(float(v.removeprefix("lin_")))
        # Copy: SB3 / sb3-contrib mutate policy_kwargs (e.g. add optimizer_class).
        out[k] = copy.deepcopy(v)
    return out


def _linear(start: float) -> Any:
    return lambda progress_remaining: progress_remaining * start


def run(
    algo: str,
    cls: type[BaseAlgorithm],
    hyper: dict[str, dict[str, Any]],
    train_keys: dict[str, str],
) -> None:
    """CLI entry shared by every algorithm module."""
    parser = argparse.ArgumentParser(description=f"{algo} on a Gymnasium example env")
    parser.add_argument("--env", choices=sorted(hyper), default="cartpole")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(1)  # several runs share the CPU in parallel

    spec = ENVS[args.env]
    hp = hyper[args.env]
    total = int(args.total_timesteps or hp["n_timesteps"])
    interval = int(args.eval_interval or max(1, total // EVAL_POINTS))
    env = make_vec_env(spec.gym_id, n_envs=int(hp.get("n_envs", 1)), seed=args.seed)
    if hp.get("normalize"):
        env = VecNormalize(env, gamma=float(hp.get("gamma", 0.99)))
    model = cls("MlpPolicy", env, seed=args.seed, **algo_kwargs(hp))
    config = {
        "env": spec.key,
        "gym_id": spec.gym_id,
        "algo": algo,
        "seed": args.seed,
        "total_timesteps": total,
        "eval_interval": interval,
        "eval_episodes": args.eval_episodes,
        "gamma": float(getattr(model, "gamma", 0.99)),
        "hyperparams": hp,
    }
    run_dir = prepare_run_dir(spec.key, algo, args.seed, config)
    callback = EvalLogCallback(
        spec, run_dir, interval, args.eval_episodes, not args.no_video, train_keys
    )
    model.learn(total, callback=callback)
