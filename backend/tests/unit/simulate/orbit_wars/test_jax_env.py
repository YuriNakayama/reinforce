"""JAX port vs the Python reference over the opening turns (no official engine)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from simulate.orbit_wars import make_scenario, reset, step
from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.jax import env as J
from simulate.orbit_wars.parity import seeded_random_policy, starter_policy

TURNS = 60


@pytest.mark.parametrize("seed", [0, 7])
def test_jax_float64_matches_reference_turn_by_turn(seed: int) -> None:
    scenario = make_scenario(seed)
    policies = [starter_policy, seeded_random_policy(seed)]
    with jax.enable_x64(True):
        jsc = J.scenario_to_jax(scenario, jnp.float64)
        jstep = J.make_step(dtype=jnp.float64)
        ref = reset(scenario)

        for t in range(TURNS):
            moves = [pol(ref, i) for i, pol in enumerate(policies)]
            js = J.state_to_jax(scenario, ref, jnp.float64)
            out = J.state_from_jax(
                scenario, jstep(jsc, js, J.actions_to_jax(moves, jnp.float64))
            )
            ref = step(scenario, ref, moves)

            c = compare_states(out, ref)
            assert c.discrete_diffs == [], f"turn {t + 1}"
            assert c.max_float_err < 1e-9


def test_state_round_trip_is_lossless_in_float64() -> None:
    scenario = make_scenario(3)
    ref = reset(scenario)
    for _ in range(80):  # past the first comet spawn at turn 50
        ref = step(scenario, ref, [starter_policy(ref, 0), starter_policy(ref, 1)])
    with jax.enable_x64(True):
        back = J.state_from_jax(scenario, J.state_to_jax(scenario, ref, jnp.float64))

    assert back == ref
