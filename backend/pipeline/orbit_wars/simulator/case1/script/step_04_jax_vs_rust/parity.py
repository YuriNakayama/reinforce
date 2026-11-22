"""Experiment 4-1: does JAX float64 on the GPU keep outcomes and game progress
identical to the official engine?

  batch     the JAX batch on the default device (GPU on the pod) and the Rust
            batch (bit-identical to the official engine) play the same games with
            the benchmark load policy; every turn compares which games ended,
            their rewards and the live fleets of each game, and every
            `--check-every` turns the full state of every game (discrete values
            exactly, floats within 1e-9).
  official  the three comparisons against recorded official games
            (`simulate.orbit_wars.parity`, seeds 0-99 x 3 agent pairs) on the
            default device; needs `--with kaggle-environments==1.33.0`.

    uv sync --group orbit-wars-rust
    M=pipeline.orbit_wars.simulator.case1.script.step_04_jax_vs_rust.parity
    uv run python -m $M batch
    uv run --with kaggle-environments==1.33.0 python -m $M official
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from simulate.orbit_wars.bench_policy import LOAD_LEVELS, load_pool
from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.jax import batch as jb
from simulate.orbit_wars.python.env import Config

logger = logging.getLogger(__name__)

STEP = "step_04_jax_vs_rust"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT_DIR: Path = CASE_DIR / "output" / STEP
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)


def batch_parity(args: argparse.Namespace) -> dict[str, Any]:
    from simulate.orbit_wars.rust.env import batch_state, make_batch

    pool = load_pool(args.pool)
    thr = LOAD_LEVELS[args.load]
    rs = make_batch(pool, args.games, args.seed)
    jp = jb.make_pool(pool, "f64", f_max=args.f_max)
    carry = jb.init_carry(jp, args.games, args.seed)
    step = jb.compiled_step(Config(), "f64")
    rep: dict[str, Any] = {
        "device": str(jax.devices()[0]),
        "games": args.games,
        "turns": args.turns,
        "load": args.load,
        "f_max": args.f_max,
        "episodes": 0,
        "turn_mismatches": 0,
        "first_turn_mismatch": None,
        "state_checks": 0,
        "state_mismatches": 0,
        "max_float_err": 0.0,
        "overflow_turns": 0,
    }
    t0 = time.perf_counter()
    for turn in range(1, args.turns + 1):
        d_rs, r_rs = rs.step_load(thr)
        carry, st = step(jp, carry, jnp.uint32(thr))
        d_jx = np.asarray(st.done)
        f_rs = rs.fleet_counts()
        f_jx = np.asarray(st.fleets)
        live = ~d_rs  # finished slots already hold their next episode in Rust
        same = (
            np.array_equal(d_rs, d_jx)
            and np.array_equal(r_rs, np.asarray(st.rewards))
            and np.array_equal(f_rs[live], f_jx[live])
        )
        rep["episodes"] += int(d_rs.sum())
        rep["overflow_turns"] += int(np.asarray(st.overflow).sum())
        if not same:
            rep["turn_mismatches"] += 1
            rep["first_turn_mismatch"] = rep["first_turn_mismatch"] or turn
        if turn % args.check_every == 0 or turn == args.turns:
            for i in range(args.games):
                cmp = compare_states(jb.batch_state(pool, carry, i), batch_state(rs, i))
                rep["state_checks"] += 1
                rep["state_mismatches"] += not cmp.discrete_equal
                rep["max_float_err"] = max(rep["max_float_err"], cmp.max_float_err)
            logger.info("turn %d: %s", turn, rep)
    rep["wall_s"] = time.perf_counter() - t0
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("batch", "official"))
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--turns", type=int, default=1500, help="~3 episodes")
    parser.add_argument("--load", default="high")
    parser.add_argument("--f-max", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-every", type=int, default=100)
    parser.add_argument("--seeds", default="0:100", help="official: a:b")
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.what == "official":
        lo, _, hi = args.seeds.partition(":")
        out = args.out or OUT_DIR / f"official_jax_f64_seeds{lo}-{int(hi) - 1}.json"
        cmd = [
            sys.executable,
            "-m",
            "simulate.orbit_wars.parity",
            "--impl",
            "jax",
            "--dtype",
            "f64",
            "--seeds",
            args.seeds,
            "--out",
            str(out),
        ]
        logger.info(" ".join(cmd))
        subprocess.run(cmd, check=True)
        return
    jb.enable("f64")
    rep = batch_parity(args)
    out = args.out or OUT_DIR / f"batch_parity_{args.load}_g{args.games}.json"
    out.write_text(json.dumps(rep, indent=1))
    logger.info("wrote %s: %s", out, rep)


if __name__ == "__main__":
    main()
