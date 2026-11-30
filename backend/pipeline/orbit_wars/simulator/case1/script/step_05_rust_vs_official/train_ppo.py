"""Experiment 5-2 preparation: PPO weights from the middle of training (agent f).

Trains step 4's PPO (the same network, hyper-parameters and Rust-path rollout
as `script/step_04_jax_vs_rust/ppo.py` `run_rust` without `--overlap`) on the
Mac CPU, until `--iters` iterations or `--minutes` of wall time, whichever
comes first. Self-play on the Rust BatchEnv over the scenario pool seeds from
576 on (disjoint from the seeds the comparison games use). The weights are
written after every iteration with `eqx.tree_serialise_leaves`, together with
the iteration count, so an interrupted run still leaves usable weights.

    uv run --group orbit-wars-rust python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.train_ppo
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.model import (  # noqa: E501
    F32,
    Hyper,
    Policy,
    Rollout,
    act,
    decode_obs,
    last_value,
    make_update,
)
from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.record import (  # noqa: E501
    AGENTS,
    BLOCK,
    OUT_DIR,
    POOL,
)
from simulate.orbit_wars.bench_policy import load_pool

logger = logging.getLogger(__name__)

Array = jax.Array
TRAIN_SEED0 = len(AGENTS) * BLOCK  # 576: first pool seed not used for comparison


def _sync(x: Any) -> Any:
    return jax.block_until_ready(x)  # type: ignore[no-untyped-call]


def train(args: argparse.Namespace) -> dict[str, Any]:
    from simulate.orbit_wars.rust.env import make_batch

    h = Hyper()
    pool = load_pool(args.pool)[TRAIN_SEED0:]
    env = make_batch(pool, args.games, seed=0, threads=args.threads)
    key = jax.random.PRNGKey(0)
    net = Policy(jax.random.PRNGKey(1))
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(h.lr))
    opt_state = opt.init(eqx.filter(net, eqx.is_array))
    update = make_update(h, opt)

    @eqx.filter_jit
    def decide(n: Policy, k: Array, pl: Array, gl: Array) -> tuple[Array, ...]:
        target, frac, logp, value = act(n, k, pl, gl)
        return target, frac, logp, value, decode_obs(pl, target, frac)

    v_last_fn = eqx.filter_jit(last_value)
    args.out.mkdir(parents=True, exist_ok=True)
    weights = args.out / "ppo_mid.eqx"
    meta_path = args.out / "ppo_mid.json"
    rows: list[dict[str, float]] = []
    obs = env.observe()
    t_start = time.perf_counter()
    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        steps = []
        for _ in range(args.rollout):
            pl, gl = jax.device_put(obs)
            key, sub = jax.random.split(key)
            out = decide(net, sub, pl, gl)
            done, rew = env.step(np.asarray(out[4], dtype=np.float64))
            obs = env.observe()
            steps.append((pl, gl, *out[:4], rew, done))
        cols = list(zip(*steps, strict=True))
        r = Rollout(
            planets=jnp.stack(cols[0]),
            globals_=jnp.stack(cols[1]),
            target=jnp.stack(cols[2]),
            frac=jnp.stack(cols[3]),
            logp=jnp.stack(cols[4]),
            value=jnp.stack(cols[5]),
            reward=jnp.asarray(np.stack(cols[6]), F32),
            done=jnp.asarray(np.stack(cols[7])),
        )
        del steps, cols
        v_last = v_last_fn(net, *jax.device_put(obs))
        t1 = time.perf_counter()
        key, sub = jax.random.split(key)
        net, opt_state, loss = update(net, opt_state, r, v_last, sub)
        _sync((net, loss))
        t2 = time.perf_counter()
        finished = np.asarray(r.done)
        wins = np.asarray(r.reward)[..., 0][finished]
        row = {
            "iter": it,
            "rollout_s": t1 - t0,
            "update_s": t2 - t1,
            "loss": float(loss),
            "episodes": int(finished.sum()),
            "p0_reward_mean": float(wins.mean()) if wins.size else 0.0,
        }
        rows.append(row)
        eqx.tree_serialise_leaves(weights, net)
        meta = {
            "iterations": it,
            "games": args.games,
            "rollout": args.rollout,
            "hyper": h.__dict__,
            "train_pool_seeds": f"{TRAIN_SEED0}-{TRAIN_SEED0 + len(pool) - 1}",
            "init_key": 1,
            "rollout_key": 0,
            "wall_s": time.perf_counter() - t_start,
            "stop": None,
            "iters": rows,
        }
        logger.info("iter %d: %s", it, {k: round(v, 3) for k, v in row.items()})
        elapsed = time.perf_counter() - t_start
        if it == args.iters or elapsed >= args.minutes * 60:
            meta["stop"] = "iters" if it == args.iters else "minutes"
            meta_path.write_text(json.dumps(meta, indent=1))
            return meta
        meta_path.write_text(json.dumps(meta, indent=1))
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    meta = train(args)
    logger.info(
        "stopped (%s) after %d iterations, %.0f s -> %s",
        meta["stop"],
        meta["iterations"],
        meta["wall_s"],
        args.out / "ppo_mid.eqx",
    )


if __name__ == "__main__":
    main()
