"""JAX port vs the Python reference over the opening turns (no official engine)."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.jax import env as jax_env
from simulate.orbit_wars.parity import seeded_random_policy, starter_policy
from simulate.orbit_wars.python import env as py_env

TURNS = 60


@pytest.mark.parametrize("seed", [0, 7])
def test_jax_float64_matches_reference_turn_by_turn(seed: int) -> None:
    scenario = py_env.make_scenario(seed)
    policies = [starter_policy, seeded_random_policy(seed)]
    ref = py_env.reset(scenario)

    for t in range(TURNS):
        moves = [pol(ref, i) for i, pol in enumerate(policies)]
        out = jax_env.step(scenario, ref, moves, dtype="f64")
        ref = py_env.step(scenario, ref, moves)

        c = compare_states(out, ref)
        assert c.discrete_diffs == [], f"turn {t + 1}"
        assert c.max_float_err < 1e-9


def test_state_round_trip_is_lossless_in_float64() -> None:
    scenario = py_env.make_scenario(3)
    ref = py_env.reset(scenario)
    for _ in range(80):  # past the first comet spawn at turn 50
        moves = [starter_policy(ref, 0), starter_policy(ref, 1)]
        ref = py_env.step(scenario, ref, moves)
    jax_env.reset(scenario, dtype="f64")  # enables float64 for the arrays below

    arrays = jax_env.state_to_jax(scenario, ref, jnp.float64)
    back = jax_env.state_from_jax(scenario, arrays)

    assert back == ref
