"""Shared fleet pool (`simulate.orbit_wars.jax.pool`) vs the Python reference."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from simulate.orbit_wars.bench_policy import LOAD_LEVELS, game_key, load_moves
from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.jax import pool as jp
from simulate.orbit_wars.python import env as py_env
from simulate.orbit_wars.python.env import Move, Scenario, State

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

GAMES = 3
TURNS = 120
STEP: Callable[..., Any] = jax.jit(jp.pool_step)


@pytest.fixture(scope="module")
def games() -> tuple[list[Scenario], list[list[State]], list[list[list[list[Move]]]]]:
    """Reference trajectories of high-load games and the moves played."""
    scenarios = [py_env.make_scenario(s) for s in range(GAMES)]
    states = [py_env.reset(sc) for sc in scenarios]
    traj, moves = [states], []
    for _ in range(TURNS):
        acts = [
            load_moves(s, game_key(0, i, 0), LOAD_LEVELS["high"])
            for i, s in enumerate(states)
        ]
        moves.append(acts)
        states = [
            py_env.step(sc, s, a)
            for sc, s, a in zip(scenarios, states, acts, strict=True)
        ]
        traj.append(states)
    return scenarios, traj, moves


def _assert_equal(
    scenarios: list[Scenario], ps: jp.PoolState, ref: list[State]
) -> None:
    for b, sc in enumerate(scenarios):
        c = compare_states(jp.game_state(sc, ps, b), ref[b])
        assert c.discrete_diffs == [], f"game {b}"
        assert c.max_float_err < 1e-9


def _play(
    sc: Any, ps: jp.PoolState, moves: list[list[list[list[Move]]]]
) -> jp.PoolState:
    for acts in moves:
        ps = STEP(sc, ps, jp.orders_from_moves(acts, 256))
    return ps


def test_each_transition_matches_reference(games: Any) -> None:
    scenarios, traj, moves = games
    for t in range(0, TURNS, 7):
        sc, ps = jp.to_pool(scenarios, traj[t], 1024)

        out = STEP(sc, ps, jp.orders_from_moves(moves[t], 256))

        assert not bool(out.overflow)
        _assert_equal(scenarios, out, traj[t + 1])


def test_pool_play_matches_reference_and_ignores_pool_size(games: Any) -> None:
    scenarios, traj, moves = games
    sc, ps = jp.to_pool(scenarios, traj[0], 1024)

    small = _play(sc, ps, moves)
    large = _play(sc, jp.grow(ps, 4096), moves)

    assert not bool(small.overflow) and not bool(large.overflow)
    _assert_equal(scenarios, small, traj[-1])
    _assert_equal(scenarios, large, traj[-1])


def test_overflow_is_flagged_and_a_rerun_with_a_larger_pool_is_exact(
    games: Any,
) -> None:
    scenarios, traj, moves = games
    sc, ps = jp.to_pool(scenarios, traj[0], 16)

    tiny = _play(sc, ps, moves)
    rerun = _play(sc, jp.grow(ps, 1024), moves)

    assert bool(tiny.overflow)
    assert not bool(rerun.overflow)
    _assert_equal(scenarios, rerun, traj[-1])


def test_compact_keeps_every_live_fleet(games: Any) -> None:
    scenarios, traj, _ = games
    sc, ps = jp.to_pool(scenarios, traj[60], 2048)
    live = int(jp.live_fleets(ps))

    small = jp.compact(ps, live)

    assert int(jp.live_fleets(small)) == live
    _assert_equal(scenarios, small, traj[60])


def test_rejected_move_then_smaller_move_from_same_planet(games: Any) -> None:
    """The official rule is sequential: after a rejected move, a later smaller
    move from the same planet can still launch (exact fallback path)."""
    scenarios, traj, _ = games
    state = traj[40][0]
    planet = next(p for p in state.planets if p[1] == 0 and p[5] >= 3)
    ships = planet[5]
    acts: list[list[Move]] = [
        [[planet[0], 0.3, ships + 5], [planet[0], 1.0, ships - 1], [planet[0], 2.0, 1]],
        [],
    ]
    ref = py_env.step(scenarios[0], state, acts)
    sc, ps = jp.to_pool([scenarios[0]], [state], 512)

    out = STEP(sc, ps, jp.orders_from_moves([acts], 8))

    _assert_equal([scenarios[0]], out, [ref])
    assert ref.next_fleet_id - state.next_fleet_id == 2  # two of three launched


def test_finished_game_is_left_unchanged(games: Any) -> None:
    scenarios, traj, moves = games
    done = traj[0][0]
    done = py_env.State(**{**done.__dict__, "done": True})
    sc, ps = jp.to_pool(scenarios[:1], [done], 64)

    out = STEP(sc, ps, jp.orders_from_moves([moves[0][0]], 64))

    assert jp.game_state(scenarios[0], out, 0) == jp.game_state(scenarios[0], ps, 0)
    assert jnp.array_equal(out.games.step, ps.games.step)
