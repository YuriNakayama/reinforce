"""Experiment 5-2 (part 1): play games with Rust and record every move sent.

Agents (player 0 vs player 1), seeds from a disjoint block of the scenario pool
per agent (`record.AGENTS`):
  starter        official starter rule (`parity.starter_policy`) on States,
                 Rust stepped with `rust.env.step`
  load_*         bench load policy low / standard / high on States
                 (`load_moves(state, game_key(0, slot, 0), threshold)`)
  ppo_init       PPO `Policy(PRNGKey(1))`, self-play, sampled actions on the
                 Rust BatchEnv (observe -> act -> decode_obs -> step), as
                 step_04's `run_rust`
  ppo_mid        the same with the weights saved by `train_ppo.py`
  max_*          fleet maximizer (best step_02 params) vs passive / starter
                 (from observations) / itself, on the BatchEnv

Each game is recorded from reset until Rust reports it done (BatchEnv slots
start on the agent's scenarios in order; what a slot plays after its reset is
not recorded).

    uv sync --group orbit-wars-rust
    uv run python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.generate
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.adversary import (  # noqa: E501
    BEST,
    _view,
    maximizer_moves,
    to_array,
)
from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.record import (  # noqa: E501
    AGENTS,
    OUT_DIR,
    POOL,
    AgentSpec,
    GameRecord,
    agent_spec,
    clean_moves,
    moves_from_rows,
    write_games,
)
from simulate.orbit_wars.bench_policy import (
    LOAD_LEVELS,
    game_key,
    load_moves,
    load_pool,
)
from simulate.orbit_wars.parity import starter_policy
from simulate.orbit_wars.python.env import Move, Scenario, State, make_scenario

logger = logging.getLogger(__name__)

TURN_LIMIT = 1000  # safety stop; an episode ends after 499 turns
PPO_WEIGHTS: Path = OUT_DIR / "ppo_mid.eqx"
Decide = Callable[[int, npt.NDArray[np.float32], npt.NDArray[np.float32]], Any]


# --- State policies, stepped with rust.env.step ---------------------------------


def play_state_game(
    scenario: Scenario, policy: Callable[[State], list[list[Move]]]
) -> tuple[list[list[list[Move]]], State]:
    from simulate.orbit_wars.rust import env as rust

    state = rust.reset(scenario)
    actions: list[list[list[Move]]] = []
    while not state.done and len(actions) < TURN_LIMIT:
        moves = [clean_moves(m) for m in policy(state)]
        actions.append(moves)
        state = rust.step(scenario, state, moves)
    return actions, state


def state_policy(spec: AgentSpec, slot: int) -> Callable[[State], list[list[Move]]]:
    if spec.name == "starter":
        return lambda s: [starter_policy(s, p) for p in range(len(s.rewards))]
    threshold = LOAD_LEVELS[spec.name.removeprefix("load_")]
    key = game_key(0, slot, 0)
    return lambda s: load_moves(s, key, threshold)


def run_state_agent(spec: AgentSpec, pool: list[Scenario]) -> list[GameRecord]:
    out = []
    for slot, seed in enumerate(spec.seeds):
        t0 = time.perf_counter()
        actions, final = play_state_game(pool[seed], state_policy(spec, slot))
        out.append(
            GameRecord(
                agent=spec.name,
                seed=seed,
                slot=slot,
                actions=actions,
                rust_steps=len(actions),
                rust_rewards=list(final.rewards),
                rust_wall_s=time.perf_counter() - t0,
                orders_max=_orders_max(actions),
            )
        )
    return out


# --- Batch policies, stepped on the Rust BatchEnv --------------------------------


def play_batch(
    scenarios: list[Scenario], decide: Decide, threads: int
) -> list[tuple[list[list[list[Move]]], int, list[int]]]:
    """Every slot's first game: (actions, steps, final rewards)."""
    from simulate.orbit_wars.rust.env import make_batch

    b = len(scenarios)
    env = make_batch(scenarios, b, seed=0, threads=threads)
    active = np.ones(b, bool)
    actions: list[list[list[list[Move]]]] = [[] for _ in range(b)]
    steps = [0] * b
    rewards: list[list[int]] = [[] for _ in range(b)]
    for turn in range(TURN_LIMIT):
        planets, globals_ = env.observe()
        arr = np.ascontiguousarray(decide(turn, planets, globals_), dtype=np.float64)
        for g in np.flatnonzero(active):
            actions[g].append([moves_from_rows(arr[g, p]) for p in range(2)])
        done, rew = env.step(arr)
        for g in np.flatnonzero(active & done):
            steps[g] = turn + 1
            rewards[g] = [int(x) for x in rew[g]]
        active &= ~done
        if not active.any():
            break
    return list(zip(actions, steps, rewards, strict=True))


def maximizer_decide(opponent: str) -> Decide:
    prm = BEST[opponent]

    def decide(turn: int, planets: Any, _: Any) -> npt.NDArray[np.float64]:
        v = _view(planets)
        return to_array(maximizer_moves(v, turn, prm, opponent), planets.shape[0])

    return decide


def ppo_decide(weights: Path | None) -> Decide:
    import equinox as eqx
    import jax

    from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.model import (  # noqa: E501
        Policy,
        act,
        decode_obs,
    )

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    net = Policy(jax.random.PRNGKey(1))
    if weights is not None:
        net = eqx.tree_deserialise_leaves(weights, net)

    @eqx.filter_jit
    def step(n: Policy, k: jax.Array, pl: jax.Array, gl: jax.Array) -> jax.Array:
        target, frac, _, _ = act(n, k, pl, gl)
        out: jax.Array = decode_obs(pl, target, frac)
        return out

    state = {"key": jax.random.PRNGKey(0)}

    def decide(turn: int, planets: Any, globals_: Any) -> npt.NDArray[np.float64]:
        state["key"], sub = jax.random.split(state["key"])
        pl, gl = jax.device_put((planets, globals_))
        return np.asarray(step(net, sub, pl, gl), dtype=np.float64)

    return decide


def run_batch_agent(
    spec: AgentSpec, pool: list[Scenario], threads: int, weights: Path
) -> list[GameRecord]:
    if spec.name.startswith("max_"):
        decide = maximizer_decide(spec.name.removeprefix("max_"))
    else:
        decide = ppo_decide(weights if spec.name == "ppo_mid" else None)
    t0 = time.perf_counter()
    games = play_batch([pool[s] for s in spec.seeds], decide, threads)
    share = (time.perf_counter() - t0) / len(games)
    return [
        GameRecord(
            agent=spec.name,
            seed=seed,
            slot=slot,
            actions=actions,
            rust_steps=steps,
            rust_rewards=rewards,
            rust_wall_s=share,
            orders_max=_orders_max(actions),
        )
        for slot, (seed, (actions, steps, rewards)) in enumerate(
            zip(spec.seeds, games, strict=True)
        )
    ]


def _orders_max(actions: list[list[list[Move]]]) -> list[int]:
    return [max((len(t[p]) for t in actions), default=0) for p in range(2)]


def check_pool(pool: list[Scenario], seeds: list[int]) -> dict[str, bool]:
    """Pool index i must be `make_scenario(i)` (the official seed of the game)."""
    return {
        str(s): dataclasses.asdict(pool[s]) == dataclasses.asdict(make_scenario(s))
        for s in seeds
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", default=",".join(AGENTS))
    parser.add_argument("--games", type=int, default=None, help="override per agent")
    parser.add_argument("--max-games", type=int, default=None, help="max_* agents")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--weights", type=Path, default=PPO_WEIGHTS)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    pool = load_pool(args.pool)
    meta_path = args.out / "generate.json"
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text()) if meta_path.exists() else {"agents": {}}
    )
    meta["pool"] = args.pool.name
    meta["pool_check"] = check_pool(pool, [0, 1, 577])
    if not all(meta["pool_check"].values()):
        raise RuntimeError(f"pool index != make_scenario seed: {meta['pool_check']}")
    for name in args.agents.split(","):
        games = args.max_games if name.startswith("max_") else args.games
        spec = agent_spec(name, games or None)
        t0 = time.perf_counter()
        if name in ("starter", "load_low", "load_standard", "load_high"):
            records = run_state_agent(spec, pool)
        else:
            records = run_batch_agent(spec, pool, args.threads, args.weights)
        wall = time.perf_counter() - t0
        write_games(args.out / "games" / f"{name}.jsonl", records)
        meta["agents"][name] = {
            "label": spec.label,
            "games": len(records),
            "seeds": spec.seeds,
            "wall_s": wall,
            "steps": [r.rust_steps for r in records],
            "orders_max": max(max(r.orders_max) for r in records),
        }
        meta_path.write_text(json.dumps(meta, indent=1))
        logger.info(
            "%s: %d games in %.1f s, steps %d..%d, orders/player/turn max %d",
            name,
            len(records),
            wall,
            min(r.rust_steps for r in records),
            max(r.rust_steps for r in records),
            meta["agents"][name]["orders_max"],
        )


if __name__ == "__main__":
    main()
