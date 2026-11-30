"""`simulate.orbit_wars.jax.rollout`: chunked pool rollout with overflow rerun,
and the uncapped `jax/env.py` interface built on the pool."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.jax import env as jax_env
from simulate.orbit_wars.jax import pool as jp
from simulate.orbit_wars.jax import rollout as jr
from simulate.orbit_wars.jax.env import N_PLAYERS, P_MAX
from simulate.orbit_wars.python import env as py_env
from simulate.orbit_wars.python.env import Move, State

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]


Array = jax.Array


def half_policy(env: jp.PoolState, key: Array) -> tuple[jp.PoolOrders, Any]:
    """Every owned planet with >= 2 ships sends half of them at a random angle."""
    g = env.games
    b = g.p_exists.shape[0]
    players = jnp.arange(N_PLAYERS)[None, :, None]
    owner = g.p_owner[:, None, :]
    valid = g.p_exists[:, None, :] & (owner == players) & (g.p_ships[:, None, :] >= 2)
    angle = jax.random.uniform(key, (b, N_PLAYERS, P_MAX), jnp.float64, -3.14, 3.14)
    shape = (b, N_PLAYERS, P_MAX)
    orders = jp.PoolOrders(
        valid=valid.reshape(-1),
        game=jnp.broadcast_to(jnp.arange(b)[:, None, None], shape).reshape(-1),
        player=jnp.broadcast_to(players, shape).reshape(-1),
        from_id=jnp.broadcast_to(jnp.arange(P_MAX)[None, None, :], shape).reshape(-1),
        angle=angle.reshape(-1),
        ships=jnp.broadcast_to(g.p_ships[:, None, :] // 2, shape).reshape(-1),
    )
    return orders, valid.sum()


def swarm_moves(state: State) -> list[list[Move]]:
    """Up to 20 one-ship fleets from every owned planet: many fleets fast."""
    out: list[list[Move]] = [[], []]
    for p in sorted(state.planets, key=lambda q: q[0]):
        pid, owner, ships = p[0], p[1], p[5]
        if owner < 0:
            continue
        for j in range(min(int(ships) - 1, 20)):
            out[owner].append([pid, (pid * 0.7 + j * 0.31 + state.step) % 6.28, 1])
    return out


def _play(base: int, games: int, chunks: int) -> tuple[jr.Carry, list[Any], int]:
    scenarios = [py_env.make_scenario(s) for s in range(3)]
    tables = jr.make_tables(scenarios)
    carry = jr.init_carry(tables, games, base)
    runner = jr.ChunkRunner(jr.make_chunk(half_policy, tables, length=8), base)
    key = jax.random.PRNGKey(0)
    recs, attempts = [], 0
    for _ in range(chunks):
        carry, rec, key, stats = runner.run(carry, key)
        recs.append(rec)
        attempts += stats.attempts - 1
    return carry, recs, attempts


def test_small_pool_reruns_and_equals_a_large_pool() -> None:
    small, rec_s, reruns = _play(base=64, games=4, chunks=6)
    large, rec_l, reruns_l = _play(base=1 << 15, games=4, chunks=6)

    assert reruns > 0 and reruns_l == 0
    for a, b in zip(rec_s, rec_l, strict=True):
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    for x, y in zip(
        jax.tree.leaves(small.env.games), jax.tree.leaves(large.env.games), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert int(jp.live_fleets(small.env)) == int(jp.live_fleets(large.env))


def test_pool_returns_to_base_tier_after_a_chunk() -> None:
    carry, _, reruns = _play(base=64, games=4, chunks=3)

    live = int(jp.live_fleets(carry.env))
    assert reruns > 0
    assert jr.capacity_of(carry) == jr.tier(64, live)


def test_base_capacity_is_mean_peak_times_games_times_margin() -> None:
    assert jr.base_capacity(1024) == round(761 * 1024 * 1.3)
    assert jr.tier(100, 350) == 400


def test_env_step_has_no_fleet_cap() -> None:
    """`jax/env.py` used to stop at F_MAX = 256 fleets; the pooled interface
    follows the reference past it."""
    scenario = py_env.make_scenario(1)
    ref = py_env.reset(scenario)
    turns = 0
    while len(ref.fleets) <= 2 * jax_env.F_MAX and turns < 200:
        moves = swarm_moves(ref)
        out = jax_env.step(scenario, ref, moves)
        ref = py_env.step(scenario, ref, moves)
        c = compare_states(out, ref)
        assert c.discrete_diffs == [], f"turn {turns + 1}"
        assert c.max_float_err < 1e-9
        turns += 1
    assert len(ref.fleets) > jax_env.F_MAX
