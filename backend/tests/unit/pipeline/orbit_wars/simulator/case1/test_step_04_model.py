from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("orbit_wars_rs")

from pipeline.orbit_wars.simulator.case1.script.step_04_jax_vs_rust import (  # noqa: E402
    model,
    ppo,
)
from simulate.orbit_wars.bench_policy import LOAD_LEVELS, build_pool  # noqa: E402
from simulate.orbit_wars.jax import batch as jb  # noqa: E402
from simulate.orbit_wars.python.env import Config, Scenario  # noqa: E402
from simulate.orbit_wars.rust.env import make_batch  # noqa: E402

GAMES = 4


@pytest.fixture(scope="module")
def pool() -> list[Scenario]:
    return build_pool(range(3))


@pytest.fixture(scope="module")
def played(pool: list[Scenario]) -> tuple[jb.Carry, object]:
    """The same games after 60 turns (comets, fleets) on the JAX and Rust batches."""
    thr = LOAD_LEVELS["high"]
    jp = jb.make_pool(pool, "f64")
    carry = jb.init_carry(jp, GAMES, seed=2)
    step = jb.compiled_step(Config(), "f64")
    rs = make_batch(pool, GAMES, 2)
    for _ in range(60):
        carry, _ = step(jp, carry, jnp.uint32(thr))
        rs.step_load(thr)
    return carry, rs


def test_jax_observation_matches_rust(played: tuple[jb.Carry, object]) -> None:
    carry, rs = played
    pl_j, gl_j = model.observe(carry.states)
    pl_r, gl_r = rs.observe()  # type: ignore[attr-defined]

    assert pl_j.shape == pl_r.shape == (GAMES, 2, model.P_OBS, model.PLANET_FEATURES)
    assert gl_j.shape == gl_r.shape == (GAMES, 2, model.GLOBAL_FEATURES)
    np.testing.assert_allclose(np.asarray(pl_j), pl_r, rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(gl_j), gl_r, rtol=0, atol=1e-6)
    assert pl_r[..., 9].sum() > 0  # comets are on the board


def test_decoders_agree_on_moves(played: tuple[jb.Carry, object]) -> None:
    carry, _ = played
    planets, _ = model.observe(carry.states)
    key = jax.random.PRNGKey(0)
    target = jax.random.randint(key, (GAMES, 2, model.P_OBS), 0, model.N_TARGETS)
    frac = jax.random.randint(key, (GAMES, 2, model.P_OBS), 0, len(model.FRACTIONS))

    rust_rows = np.asarray(model.decode_obs(planets, target, frac))
    for g in range(GAMES):
        s = jax.tree.map(lambda x, g=g: x[g], carry.states)
        a = model.decode_state(s, target[g], frac[g], jnp.float64)
        ships = np.asarray(jnp.where(a.valid, a.ships, 0))[:, : model.P_OBS]
        np.testing.assert_array_equal(ships, rust_rows[g, :, :, 2])
        moved = ships > 0
        assert moved.any()
        np.testing.assert_allclose(
            np.asarray(a.angle)[:, : model.P_OBS][moved],
            rust_rows[g, :, :, 1][moved],
            atol=1e-4,
        )


def test_policy_samples_only_own_planets(played: tuple[jb.Carry, object]) -> None:
    carry, _ = played
    planets, globals_ = model.observe(carry.states)
    net = model.Policy(jax.random.PRNGKey(1))
    target, frac, logp, value = ppo.act(net, jax.random.PRNGKey(3), planets, globals_)

    assert 0.5e6 < model.num_params(net) < 1.5e6
    assert target.shape == frac.shape == (GAMES, 2, model.P_OBS)
    assert logp.shape == value.shape == (GAMES, 2)
    assert bool(jnp.all(logp <= 0))
    exists = np.asarray(planets[..., 0]) > 0.5
    chosen = np.asarray(target)
    picked_planet = chosen < model.NOOP
    targets_exist = np.take_along_axis(
        exists, np.where(picked_planet, chosen, 0), axis=-1
    )
    assert np.all(~picked_planet | targets_exist)
