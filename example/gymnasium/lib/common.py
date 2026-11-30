"""Shared pieces for the Gymnasium examples: evaluation, run outputs."""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from ..envs import EnvSpec, Trajectory

logger = logging.getLogger(__name__)

# Frozen evaluation seeds, disjoint from any training seed range we use.
EVAL_SEED_BASE: int = 10_000

# Outputs of the examples (gitignored): runs/<env>/<algo>/seed<k>/.
RUNS_DIR: Path = Path(__file__).parents[1] / "runs"

Act = Callable[[np.ndarray], int]
ValueFn = Callable[[np.ndarray], float]  # the agent's own estimate of V(s)


@dataclass(frozen=True)
class EpisodeStats:
    """What one greedy evaluation episode looked like."""

    seed: int
    steps: int
    ret: float  # undiscounted return
    outcome: str
    behavior: dict[str, float]
    # Value-function probe (None without a value_fn). Targets use the same
    # bootstrap as training: a time-limit cut adds gamma^n * V(final obs).
    v0_pred: float | None = None
    g0: float | None = None
    value_mae: float | None = None  # mean |V(s_t) - G_t| over the episode
    values: list[float] | None = None  # per-step V(s_t), episode 0 only
    targets: list[float] | None = None  # per-step G_t, episode 0 only


def discounted_targets(rewards: np.ndarray, gamma: float, v_final: float) -> np.ndarray:
    """G_t = r_t + gamma * G_{t+1}, bootstrapped from v_final after the last step."""
    g = np.empty(len(rewards))
    acc = v_final
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        g[t] = acc
    return g


def run_episode(
    spec: EnvSpec,
    env: gym.Env[Any, Any],
    act: Act,
    seed: int,
    value_fn: ValueFn | None = None,
    gamma: float = 0.99,
    keep_trace: bool = False,
) -> EpisodeStats:
    obs, _ = env.reset(seed=seed)
    observations, actions, rewards, values = [obs], [], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        if value_fn is not None:
            values.append(value_fn(obs))
        action = act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(obs)
        actions.append(action)
        rewards.append(float(reward))
    tr = Trajectory(
        obs=np.asarray(observations),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        terminated=bool(terminated),
    )
    probe: dict[str, Any] = {}
    if value_fn is not None:
        v_final = value_fn(obs) if not terminated else 0.0
        targets = discounted_targets(tr.rewards, gamma, v_final)
        probe = {
            "v0_pred": values[0],
            "g0": float(targets[0]),
            "value_mae": float(np.mean(np.abs(np.asarray(values) - targets))),
            "values": [round(v, 3) for v in values] if keep_trace else None,
            "targets": [round(float(g), 3) for g in targets] if keep_trace else None,
        }
    return EpisodeStats(
        seed=seed,
        steps=len(actions),
        ret=float(tr.rewards.sum()),
        outcome=spec.classify(tr),
        behavior=spec.behavior(tr),
        **probe,
    )


def evaluate(
    spec: EnvSpec,
    act: Act,
    episodes: int,
    video_dir: Path | None = None,
    name: str = "",
    value_fn: ValueFn | None = None,
    gamma: float = 0.99,
) -> list[EpisodeStats]:
    """Greedy episodes on seeds EVAL_SEED_BASE + i; optionally film episode 0.

    Filming needs moviepy (+ pygame via gymnasium's extras), which are not
    project deps: run with `uv run --project backend --with moviepy ...`.
    """
    render_mode = "rgb_array" if video_dir is not None else None
    env: gym.Env[Any, Any] = gym.make(spec.gym_id, render_mode=render_mode)
    if video_dir is not None:
        env = gym.wrappers.RecordVideo(
            env,
            str(video_dir),
            episode_trigger=lambda i: i == 0,
            name_prefix=name,
            disable_logger=True,
        )
    stats = [
        run_episode(
            spec, env, act, EVAL_SEED_BASE + i, value_fn, gamma, keep_trace=i == 0
        )
        for i in range(episodes)
    ]
    env.close()
    return stats


def summarize(spec: EnvSpec, episodes: list[EpisodeStats]) -> dict[str, float]:
    rets = np.array([e.ret for e in episodes])
    outcomes = [e.outcome for e in episodes]
    out = {
        "eval_mean": float(rets.mean()),
        "eval_std": float(rets.std()),
        "eval_min": float(rets.min()),
        "eval_max": float(rets.max()),
        "steps_mean": float(np.mean([e.steps for e in episodes])),
        **{
            f"{o.key}_rate": outcomes.count(o.key) / len(episodes)
            for o in spec.outcomes
        },
        **{
            m.key: float(np.mean([e.behavior[m.key] for e in episodes]))
            for m in spec.metrics
        },
    }
    if all(e.v0_pred is not None for e in episodes):
        out["v0_pred"] = float(np.mean([e.v0_pred for e in episodes]))
        out["g0"] = float(np.mean([e.g0 for e in episodes]))
        out["value_mae"] = float(np.mean([e.value_mae for e in episodes]))
    return out


def prepare_run_dir(env_key: str, algo: str, seed: int, config: dict[str, Any]) -> Path:
    """Recreate runs/<env>/<algo>/seed<k>/ (old outputs removed), write config.json."""
    run_dir = RUNS_DIR / env_key / algo / f"seed{seed}"
    shutil.rmtree(run_dir, ignore_errors=True)
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "metrics.jsonl").write_text("")
    return run_dir


def eval_and_log(
    spec: EnvSpec,
    act: Act,
    run_dir: Path,
    step: int,
    episodes: int,
    video: bool,
    train_stats: dict[str, float],
    value_fn: ValueFn | None = None,
    gamma: float = 0.99,
) -> None:
    """Evaluate at `step`: per-episode JSON, one metrics.jsonl row, an mp4."""
    video_dir = run_dir / "videos" if video else None
    stats = evaluate(spec, act, episodes, video_dir, f"step{step}", value_fn, gamma)
    (run_dir / "eval" / f"step{step}.json").write_text(
        json.dumps([dataclasses.asdict(e) for e in stats])
    )
    record = {"step": float(step), **summarize(spec, stats), **train_stats}
    with (run_dir / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    logger.info("  ".join(f"{k}={v:.6g}" for k, v in record.items()))
