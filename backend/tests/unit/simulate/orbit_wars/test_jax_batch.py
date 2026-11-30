"""JAX batch (load policy + auto-reset in one jit) vs the reference batch.

float64: every discrete value equal, floats within the port's error.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from simulate.orbit_wars.bench_policy import LOAD_LEVELS, ReferenceBatch, build_pool
from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.jax import batch as jb
from simulate.orbit_wars.jax.env import state_to_jax
from simulate.orbit_wars.python.env import Config, Scenario, reset

SHORT = Config(episode_steps=40)
GAMES = 5


@pytest.fixture(scope="module")
def pool() -> list[Scenario]:
    return build_pool(range(3))


def test_mix32_matches_reference() -> None:
    from simulate.orbit_wars.bench_policy import mix32

    xs = [0, 1, 2, 12345, 2**31, 2**32 - 1]
    got = np.asarray(jb.mix32(jnp.asarray(xs, jnp.uint32))).tolist()
    assert got == [mix32(x) for x in xs]


@pytest.mark.parametrize("load", sorted(LOAD_LEVELS))
def test_batch_step_matches_reference_batch(pool: list[Scenario], load: str) -> None:
    thr = LOAD_LEVELS[load]
    jp = jb.make_pool(pool, "f64")
    step = jb.compiled_step(SHORT, "f64")
    ref = ReferenceBatch(pool, GAMES, seed=7, config=SHORT)
    carry = jb.init_carry(jp, GAMES, seed=7)
    worst = 0.0
    for _ in range(3 * SHORT.episode_steps + 5):
        d_ref, r_ref = ref.step_load(thr)
        carry, st = step(jp, carry, jnp.uint32(thr))
        assert np.asarray(st.done).tolist() == d_ref
        assert np.asarray(st.rewards).tolist() == r_ref
        assert not np.asarray(st.overflow).any()
        for i in range(GAMES):
            cmp = compare_states(jb.batch_state(pool, carry, i), ref.states[i])
            assert cmp.discrete_equal, cmp.discrete_diffs
            worst = max(worst, cmp.max_float_err)
    assert worst < 1e-9
    assert np.asarray(carry.scenario_index).tolist() == ref.scenario_index
    assert np.asarray(carry.episode).tolist() == ref.episode


def test_full_length_episodes_match_reference(pool: list[Scenario]) -> None:
    """Default 500-step games: comets, early ends, resets out of step; seed wraps."""
    seed, games, thr = 2**32 - 2, 4, LOAD_LEVELS["high"]
    jp = jb.make_pool(pool, "f64")
    step = jb.compiled_step(Config(), "f64")
    ref = ReferenceBatch(pool, games, seed=seed)
    carry = jb.init_carry(jp, games, seed)
    saw_comet = False
    for t in range(1100):
        d_ref, r_ref = ref.step_load(thr)
        carry, st = step(jp, carry, jnp.uint32(thr))
        assert np.asarray(st.done).tolist() == d_ref
        assert np.asarray(st.rewards).tolist() == r_ref
        assert not np.asarray(st.overflow).any()
        saw_comet |= any(s.comets for s in ref.states)
        if t % 10 == 0 or any(d_ref):
            for i in range(games):
                cmp = compare_states(jb.batch_state(pool, carry, i), ref.states[i])
                assert cmp.discrete_equal, (t, i, cmp.discrete_diffs)
                assert cmp.max_float_err < 1e-9
    assert saw_comet
    assert min(ref.episode) >= 2


@pytest.mark.parametrize("threshold", [0, 65536])
def test_policy_threshold_extremes(pool: list[Scenario], threshold: int) -> None:
    from simulate.orbit_wars.bench_policy import load_moves

    jd = jb.enable("f64")
    state = reset(pool[0])
    js = state_to_jax(pool[0], state, jd)
    acts = jb.load_actions(js, jnp.uint32(9), jnp.uint32(threshold), jd)
    ref = load_moves(state, 9, threshold)
    for p in range(2):
        valid = np.asarray(acts.valid[p])
        assert np.asarray(acts.from_id[p])[valid].tolist() == [m[0] for m in ref[p]]
        assert np.asarray(acts.ships[p])[valid].tolist() == [m[2] for m in ref[p]]
    assert bool(np.asarray(acts.valid).any()) == (threshold > 0)


def test_policy_with_fewer_than_two_planets_does_nothing() -> None:
    planet = [0, 0, 90.0, 90.0, 1.0, 10, 1]
    sc = Scenario(
        num_agents=2, angular_velocity=0.03, planets=[planet], initial_planets=[planet]
    )
    jd = jb.enable("f64")
    js = state_to_jax(sc, reset(sc), jd)
    acts = jb.load_actions(js, jnp.uint32(1), jnp.uint32(65536), jd)
    assert not np.asarray(acts.valid).any()


# f64 first: it turns on jax_enable_x64, under which f32 must still keep the
# scan carry's int32 dtypes (argmax used to promote comet indices to int64).
@pytest.mark.parametrize("dtype", ["f64", "f32"])
def test_compiled_run_counts_steps(pool: list[Scenario], dtype: str) -> None:
    jp = jb.make_pool(pool, dtype)
    run = jb.compiled_run(SHORT, dtype, 50)
    carry, totals = run(jp, jb.init_carry(jp, 4, 0), jnp.uint32(LOAD_LEVELS["low"]))
    # 39 turns per episode with episode_steps=40: one reset per slot within 50 turns
    assert int(totals["episodes"]) == 4
    assert np.asarray(carry.episode).tolist() == [1, 1, 1, 1]


def test_fleet_capacity_is_configurable(pool: list[Scenario]) -> None:
    """A smaller capacity overflows under high load; a larger one replays the same
    games as the reference with the extra slots."""
    thr = jnp.uint32(LOAD_LEVELS["high"])
    small = jb.make_pool(pool, "f64", f_max=4)
    big = jb.make_pool(pool, "f64", f_max=512)
    assert small.initial.f_exists.shape[-1] == 4
    assert big.initial.f_exists.shape[-1] == 512

    run = jb.compiled_run(SHORT, "f64", SHORT.episode_steps)
    _, tot_small = run(small, jb.init_carry(small, GAMES, seed=3), thr)
    c_big, tot_big = run(big, jb.init_carry(big, GAMES, seed=3), thr)
    assert int(tot_small["overflow"]) > 0
    assert int(tot_big["overflow"]) == 0

    ref = ReferenceBatch(pool, GAMES, seed=3, config=SHORT)
    for _ in range(SHORT.episode_steps):
        ref.step_load(LOAD_LEVELS["high"])
    for i in range(GAMES):
        cmp = compare_states(jb.batch_state(pool, c_big, i), ref.states[i])
        assert cmp.discrete_equal, cmp.discrete_diffs


def test_state_to_jax_rejects_more_fleets_than_capacity(pool: list[Scenario]) -> None:
    sc = pool[0]
    st = reset(sc)
    st.fleets = [[k, 0, 10.0, 10.0, 0.0, 0, 1] for k in range(3)]
    with pytest.raises(ValueError, match="f_max"):
        state_to_jax(sc, st, f_max=2)
