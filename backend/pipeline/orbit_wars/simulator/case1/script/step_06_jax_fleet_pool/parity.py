"""Experiment 6-2: the shared-pool JAX port against the official engine.

Replays the games recorded in verification 5 (`output/step_05_rust_vs_official/
games/<agent>.jsonl`: seed + every turn's moves of both players) on
`simulate.orbit_wars.jax.pool` and on the official engine (kaggle_environments
1.33.0), turn by turn, and compares every game's state after every turn
(discrete values exactly, floats as the largest error).

Games are played `--group` at a time in one pool, so the pooling across games
is exercised too; the official engines of the group are stepped in lockstep and
each turn is compared and dropped (no game is held in memory). The pool starts
at `--capacity` slots; when a turn overflows it is redone with twice the slots
(the result then equals an unbounded pool). Launch orders are padded to the
next power of two of the turn's total.

    M=pipeline.orbit_wars.simulator.case1.script.step_06_jax_fleet_pool.parity
    uv run --with kaggle-environments==1.33.0 python -m $M --workers 6
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import jax

from simulate.orbit_wars.bench import machine_info
from simulate.orbit_wars.bench_policy import load_pool
from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.jax import pool as jp
from simulate.orbit_wars.python.env import Move, Scenario, reset

logger = logging.getLogger(__name__)

STEP = "step_06_jax_fleet_pool"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT: Path = CASE_DIR / "output" / STEP / "parity.json"
GAMES_DIR: Path = CASE_DIR / "output" / "step_05_rust_vs_official" / "games"
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)
AGENTS: tuple[str, ...] = (
    "starter",
    "load_low",
    "load_standard",
    "load_high",
    "ppo_init",
    "ppo_mid",
    "max_passive",
    "max_starter",
    "max_self",
    "max_passive_peak",  # the 21,327-fleet game (seed 67)
)
BINS: tuple[tuple[int, int | None], ...] = (
    (0, 255),
    (256, 1023),
    (1024, 4095),
    (4096, 8191),
    (8192, None),
)


def bin_label(lo: int, hi: int | None) -> str:
    return f"{lo}-{hi}" if hi is not None else f">={lo}"


def bin_of(fleets: int) -> str:
    for lo, hi in BINS:
        if fleets >= lo and (hi is None or fleets <= hi):
            return bin_label(lo, hi)
    raise ValueError(fleets)


def pow2_at_least(n: int, floor: int = 64) -> int:
    cap = floor
    while cap < n:
        cap *= 2
    return cap


def read_games(agent: str) -> list[dict[str, Any]]:
    path = GAMES_DIR / f"{agent}.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


_STEP: Any = None


def _step() -> Any:
    global _STEP
    if _STEP is None:
        jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
        _STEP = jax.jit(jp.pool_step)
    return _STEP


def play_group(
    agent: str,
    games: Sequence[dict[str, Any]],
    scenarios: Sequence[Scenario],
    capacity: int,
) -> list[dict[str, Any]]:
    """Play `games` in one pool next to their official engines; one record per
    game (first divergence, transitions per fleet bin, largest float error)."""
    from kaggle_environments import make

    from simulate.orbit_wars.kaggle.official import state_from_official

    step = _step()
    n = len(games)
    envs = []
    for g in games:
        e = make("orbit_wars", configuration={"seed": g["seed"]})
        e.reset(2)
        envs.append(e)
    sc, ps = jp.to_pool(list(scenarios), [reset(s) for s in scenarios], capacity)
    rec: list[dict[str, Any]] = [
        {
            "agent": agent,
            "seed": g["seed"],
            "turns": 0,
            "first_divergence": None,
            "diffs": [],
            "max_float_err": 0.0,
            "max_fleets": 0,
            "bins": {},
            "official_rewards": None,
            "pool_rewards": None,
        }
        for g in games
    ]
    live = [True] * n
    t0 = time.perf_counter()
    jax_s = 0.0
    grows = 0
    t = 0
    while any(live):
        acts: list[list[list[Move]]] = []
        for i, g in enumerate(games):
            if live[i] and t < len(g["actions"]):
                acts.append(g["actions"][t])
            else:
                acts.append([[], []])
        n_orders = sum(len(m) for a in acts for m in a)
        orders = jp.orders_from_moves(acts, pow2_at_least(n_orders))
        a = time.perf_counter()
        while True:
            out = step(sc, ps, orders)
            if not bool(out.overflow):
                break
            capacity *= 2
            grows += 1
            ps = jp.grow(ps, capacity)
        jax_s += time.perf_counter() - a
        ps = out
        for i, g in enumerate(games):
            if not live[i]:
                continue
            e = envs[i]
            if e.done or t >= len(g["actions"]):
                live[i] = False
                continue
            e.step([list(m) for m in g["actions"][t]])
            official = state_from_official(e.steps[-1])
            e.steps[-2] = None  # the engine derives obs.step from len(steps)
            mine = jp.game_state(scenarios[i], ps, i)
            c = compare_states(mine, official)
            r = rec[i]
            r["turns"] += 1
            fleets = max(len(official.fleets), len(mine.fleets))
            r["max_fleets"] = max(r["max_fleets"], len(official.fleets))
            b = r["bins"].setdefault(bin_of(fleets), [0, 0])
            b[0] += 1
            r["max_float_err"] = max(r["max_float_err"], c.max_float_err)
            if not c.discrete_equal:
                b[1] += 1
                r["first_divergence"] = t + 1
                r["diffs"] = c.discrete_diffs[:10]
                live[i] = False
            if official.done:
                r["official_rewards"] = official.rewards
                r["pool_rewards"] = mine.rewards
                live[i] = False
        t += 1
    wall = time.perf_counter() - t0
    for r in rec:
        r["group_wall_s"] = wall
        r["group_jax_s"] = jax_s
        r["group_size"] = n
        r["final_capacity"] = capacity
        r["grows"] = grows
    return rec


def _job(args: tuple[str, list[dict[str, Any]], int]) -> list[dict[str, Any]]:
    agent, games, capacity = args
    pool = load_pool(POOL)
    return play_group(agent, games, [pool[g["seed"]] for g in games], capacity)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    agents: dict[str, Any] = {}
    bins: dict[str, list[int]] = {bin_label(lo, hi): [0, 0] for lo, hi in BINS}
    for r in records:
        a = agents.setdefault(
            r["agent"],
            {
                "games": 0,
                "turns": 0,
                "diverged_games": 0,
                "outcome_mismatches": 0,
                "max_fleets": 0,
                "max_float_err": 0.0,
                "first_divergences": [],
                "max_capacity": 0,
            },
        )
        a["games"] += 1
        a["turns"] += r["turns"]
        a["max_fleets"] = max(a["max_fleets"], r["max_fleets"])
        a["max_float_err"] = max(a["max_float_err"], r["max_float_err"])
        a["max_capacity"] = max(a["max_capacity"], r["final_capacity"])
        if r["first_divergence"] is not None:
            a["diverged_games"] += 1
            a["first_divergences"].append(r["first_divergence"])
        if r["official_rewards"] != r["pool_rewards"]:
            a["outcome_mismatches"] += 1
        for k, (n, bad) in r["bins"].items():
            bins[k][0] += n
            bins[k][1] += bad
    return {
        "agents": agents,
        "bins": {
            k: {"transitions": n, "diverged": bad} for k, (n, bad) in bins.items()
        },
        "total": {
            "games": len(records),
            "turns": sum(r["turns"] for r in records),
            "diverged_games": sum(r["first_divergence"] is not None for r in records),
            "outcome_mismatches": sum(
                r["official_rewards"] != r["pool_rewards"] for r in records
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", default=",".join(AGENTS))
    parser.add_argument("--group", type=int, default=8, help="games per pool")
    parser.add_argument("--group-max", type=int, default=4, help="for max_* agents")
    parser.add_argument("--capacity", type=int, default=1024, help="initial slots")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    jobs = []
    for agent in args.agents.split(","):
        games = read_games(agent)
        size = args.group_max if agent.startswith("max_") else args.group
        jobs += [
            (agent, games[i : i + size], args.capacity)
            for i in range(0, len(games), size)
        ]
    jobs.sort(key=lambda j: not j[0].startswith("max_"))  # long jobs first
    start = time.perf_counter()
    records: list[dict[str, Any]] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(_job, jobs):
            records += res
            bad = sum(r["first_divergence"] is not None for r in res)
            logger.info(
                "%s seeds %s: diverged %d, max fleets %d (%.0f s)",
                res[0]["agent"],
                [r["seed"] for r in res],
                bad,
                max(r["max_fleets"] for r in res),
                res[0]["group_wall_s"],
            )
            out = {
                "wall_s": time.perf_counter() - start,
                **summarize(records),
                "games": records,
                "machine": machine_info(),
            }
            args.out.write_text(json.dumps(out, indent=1))
    logger.info(json.dumps(summarize(records)["total"]))


if __name__ == "__main__":
    main()
