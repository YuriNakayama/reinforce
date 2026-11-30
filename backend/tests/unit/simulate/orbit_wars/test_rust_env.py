"""Rust port vs the Python reference: bit-identical, transition by transition.

Needs the extension: `uv sync --group orbit-wars-rust` (skipped otherwise).
"""

from __future__ import annotations

import pytest

pytest.importorskip("orbit_wars_rs")

from simulate.orbit_wars.parity import (  # noqa: E402
    Policy,
    seeded_random_policy,
    starter_policy,
)
from simulate.orbit_wars.python import env as py_env  # noqa: E402
from simulate.orbit_wars.python.env import State  # noqa: E402
from simulate.orbit_wars.rust import env as rust_env  # noqa: E402

SEEDS = [0, 3, 7, 11]


def _policies(seed: int) -> list[Policy]:
    return [starter_policy, seeded_random_policy(seed)]


@pytest.mark.parametrize("seed", SEEDS)
def test_every_transition_is_bit_identical(seed: int) -> None:
    scenario = py_env.make_scenario(seed)
    policies = _policies(seed)
    states: list[State] = [py_env.reset(scenario)]
    actions = []
    while not states[-1].done:
        moves = [pol(states[-1], i) for i, pol in enumerate(policies)]
        actions.append(moves)
        states.append(py_env.step(scenario, states[-1], moves))

    outs = rust_env.step_many(scenario, states[:-1], actions)

    bad = [t + 1 for t, out in enumerate(outs) if out != states[t + 1]]
    assert bad == []


@pytest.mark.parametrize("seed", SEEDS)
def test_free_running_episode_is_bit_identical(seed: int) -> None:
    scenario = py_env.make_scenario(seed)
    ref_pols, rust_pols = _policies(seed), _policies(seed)
    ref, cand = py_env.reset(scenario), rust_env.reset(scenario)

    while not ref.done:
        ref = py_env.step(scenario, ref, [p(ref, i) for i, p in enumerate(ref_pols)])
        cand = rust_env.step(
            scenario, cand, [p(cand, i) for i, p in enumerate(rust_pols)]
        )
        assert cand == ref, f"turn {ref.step}"

    assert cand.done and cand.rewards == ref.rewards
