"""Verification 6: the pooled PPO rollout plays exactly the per-game rollout."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from pipeline.orbit_wars.simulator.case1.script.step_06_jax_fleet_pool import ppo
from pipeline.orbit_wars.simulator.case1.script.step_06_jax_fleet_pool.model import (
    Policy,
    decode_pool,
    decode_state,
    observe,
    observe_pool,
)
from simulate.orbit_wars.jax import pool as jp
from simulate.orbit_wars.python import env as py_env

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

GAMES = 4
TURNS = 24


@pytest.fixture(scope="module")
def setup() -> dict[str, Any]:
    scenarios = [py_env.make_scenario(s) for s in range(GAMES)]
    out: dict[str, Any] = {"scenarios": scenarios}
    for name, impl in (("game", ppo.GAME), ("pool", ppo.POOL_IMPL)):
        t = ppo.make_tables(scenarios, impl)
        idx = jnp.arange(GAMES, dtype=jnp.int32)
        env = ppo.init_env_for(t, idx, impl, 512)
        out[name] = (impl, t, ppo.Carry(env, idx, jnp.asarray(0, jnp.int32)))
    return out


def _roll(setup: dict[str, Any], name: str, cap_grow: int | None = None) -> Any:
    impl, t, carry = setup[name]
    if cap_grow is not None:
        carry = carry._replace(env=impl.grow(carry.env, cap_grow))
    net = Policy(jax.random.PRNGKey(1))
    params, static = eqx.partition(net, eqx.is_array)
    chunk = jax.jit(ppo.make_chunk(impl.step_fn, impl.obs_fn), static_argnums=(1, 5))
    return chunk(params, static, t, carry, jax.random.PRNGKey(0), TURNS)


def test_pooled_rollout_equals_per_game_rollout(setup: dict[str, Any]) -> None:
    c_game, r_game, _, live_game = _roll(setup, "game")
    c_pool, r_pool, _, live_pool = _roll(setup, "pool")

    assert not bool(c_game.env.overflow.any()) and not bool(c_pool.env.overflow)
    assert jnp.array_equal(live_game, live_pool)
    for a, b in zip(r_game, r_pool, strict=True):
        assert jnp.array_equal(a, b)
    for g in range(GAMES):
        sc = setup["scenarios"][int(c_pool.scenario_index[g])]
        assert jp.game_state(sc, c_pool.env, g) == jp.game_state(
            sc, ppo.POOL_IMPL.grow(c_pool.env, 512), g
        )


def test_pool_size_does_not_change_the_rollout(setup: dict[str, Any]) -> None:
    _, r_small, _, live_small = _roll(setup, "pool")
    _, r_large, _, live_large = _roll(setup, "pool", cap_grow=4096)

    assert jnp.array_equal(live_small, live_large)
    for a, b in zip(r_small, r_large, strict=True):
        assert jnp.array_equal(a, b)


def test_observe_and_decode_match_per_game_versions(setup: dict[str, Any]) -> None:
    _, _, c_game = setup["game"]
    _, _, c_pool = setup["pool"]
    target = jax.random.randint(jax.random.PRNGKey(3), (GAMES, 2, 48), 0, 49)
    frac = jax.random.randint(jax.random.PRNGKey(4), (GAMES, 2, 48), 0, 4)

    obs_g, obs_p = observe(c_game.env), observe_pool(c_pool.env)
    per_game = jax.vmap(lambda s, a, b: decode_state(s, a, b, jnp.float64))(
        c_game.env, target, frac
    )
    pooled = decode_pool(c_pool.env.games, target, frac, jnp.float64)

    assert all(jnp.array_equal(a, b) for a, b in zip(obs_g, obs_p, strict=True))
    n = 48
    assert jnp.array_equal(per_game.valid[..., :n].reshape(-1), pooled.valid)
    assert jnp.array_equal(per_game.ships[..., :n].reshape(-1), pooled.ships)
    assert jnp.array_equal(per_game.angle[..., :n].reshape(-1), pooled.angle)


def test_tier_is_the_smallest_power_of_two_multiple() -> None:
    assert ppo._tier(100, 50) == 100
    assert ppo._tier(100, 100) == 100
    assert ppo._tier(100, 101) == 200
    assert ppo._tier(100, 399) == 400
