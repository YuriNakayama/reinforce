"""Experiment 4-3 check: does the PPO policy fit in the JAX fleet capacity?

Plays the PPO policy at its initial weights (the same `Policy(PRNGKey(1))` that
`ppo.py` times) on the JAX batch with each `--f-max`, and records per finished
game its peak of live fleets and whether a launch found no free fleet slot
(`overflow`, sticky until the game resets). With a capacity no game reaches,
the peaks show how large a capacity an exact match would need.

The peak and the flag are read after every turn, before a finished game's
reset is visible, so a game's final turn is not counted.

    uv run python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_04_jax_vs_rust.fleets \\
        --games 64 --turns 1100 --f-max 512,4096
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import numpy as np

from pipeline.orbit_wars.simulator.case1.script.step_04_jax_vs_rust.model import (
    Policy,
    observe,
)
from pipeline.orbit_wars.simulator.case1.script.step_04_jax_vs_rust.ppo import (
    act,
    env_step,
)
from simulate.orbit_wars.bench_policy import load_pool
from simulate.orbit_wars.jax import batch as jb

logger = logging.getLogger(__name__)

STEP = "step_04_jax_vs_rust"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT: Path = CASE_DIR / "output" / STEP / "ppo_fleets.json"
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)


def run(pool_path: Path, games: int, turns: int, f_max: int) -> dict[str, Any]:
    jb.enable("f64")
    pool = jb.make_pool(load_pool(pool_path), "f64", f_max=f_max)
    carry = jb.init_carry(pool, games, seed=0)
    net = Policy(jax.random.PRNGKey(1))

    @eqx.filter_jit
    def turn(n: Policy, c: jb.Carry, k: jax.Array) -> tuple[Any, ...]:
        planets, globals_ = observe(c.states)
        target, frac, _, _ = act(n, k, planets, globals_)
        c, done, _ = env_step(pool, c, target, frac)
        st = c.states
        return c, st.f_exists.sum(-1), st.overflow, st.step, done

    key = jax.random.PRNGKey(0)
    peak = np.zeros(games, np.int64)
    ever = np.zeros(games, bool)
    first = np.full(games, -1, np.int64)
    finished: list[tuple[int, bool, int]] = []
    t0 = time.perf_counter()
    for _ in range(turns):
        key, sub = jax.random.split(key)
        carry, n, ov, stp, done = turn(net, carry, sub)
        n, ov, stp, done = (np.asarray(x) for x in (n, ov, stp, done))
        for g in np.nonzero(done)[0]:
            finished.append((int(peak[g]), bool(ever[g]), int(first[g])))
            peak[g], ever[g], first[g] = 0, False, -1
        live = ~done
        peak[live] = np.maximum(peak[live], n[live])
        new = live & ov & ~ever
        first[new] = stp[new]
        ever |= live & ov
    peaks = np.array([f[0] for f in finished]) if finished else np.zeros(1, int)
    firsts = [f[2] for f in finished if f[1]]
    return {
        "f_max": f_max,
        "games": games,
        "turns": turns,
        "finished": len(finished),
        "overflowed": sum(f[1] for f in finished),
        "overflowed_rate": sum(f[1] for f in finished) / max(len(finished), 1),
        "first_overflow_turn_median": float(np.median(firsts)) if firsts else None,
        "peak_mean": float(peaks.mean()),
        "peak_p50": float(np.percentile(peaks, 50)),
        "peak_p99": float(np.percentile(peaks, 99)),
        "peak_max": int(peaks.max()),
        "peak_over": {str(t): int((peaks > t).sum()) for t in (256, 512, 1024, 2048)},
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--turns", type=int, default=1100)
    p.add_argument("--f-max", default="512,4096", help="comma list")
    p.add_argument("--pool", type=Path, default=POOL)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    results = []
    for f in (int(x) for x in a.f_max.split(",")):
        r = run(a.pool, a.games, a.turns, f)
        logger.info("%s", r)
        results.append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    machine = {
        "platform": platform.platform(),
        "jax": jax.__version__,
        "device": str(jax.devices()[0]),
    }
    a.out.write_text(json.dumps({"machine": machine, "results": results}, indent=1))
    logger.info("wrote %s", a.out)


if __name__ == "__main__":
    main()
