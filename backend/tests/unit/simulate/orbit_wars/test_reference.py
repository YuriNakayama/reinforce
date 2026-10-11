from __future__ import annotations

import copy

import pytest

from simulate.orbit_wars import Scenario, make_scenario, reset, step
from simulate.orbit_wars.python.reference import COMET_SPAWN_STEPS


@pytest.fixture(scope="module")
def scenario() -> Scenario:
    return make_scenario(seed=3)


def test_make_scenario_is_deterministic(scenario: Scenario) -> None:
    again = make_scenario(seed=3)

    assert again == scenario


def test_reset_assigns_two_home_planets_with_ten_ships(scenario: Scenario) -> None:
    state = reset(scenario)

    homes = [p for p in state.planets if p[1] != -1]
    assert sorted(p[1] for p in homes) == [0, 1]
    assert all(p[5] == 10 for p in homes)
    assert state.step == 0 and not state.done and state.rewards == [0, 0]


def test_comet_spawns_use_fresh_ids_on_spawn_steps(scenario: Scenario) -> None:
    max_planet_id = max(p[0] for p in scenario.planets)

    for spawn in scenario.comet_spawns:
        assert spawn.spawn_step in COMET_SPAWN_STEPS
        assert len(spawn.planet_ids) == len(spawn.paths) == 4
        assert min(spawn.planet_ids) > max_planet_id


def test_step_does_not_modify_its_input(scenario: Scenario) -> None:
    state = reset(scenario)
    home = next(p for p in state.planets if p[1] == 0)
    before = copy.deepcopy(state)

    step(scenario, state, [[[home[0], 0.0, 5]], []])

    assert state == before


def test_launch_moves_ships_from_owned_planet_only(scenario: Scenario) -> None:
    state = reset(scenario)
    home0 = next(p for p in state.planets if p[1] == 0)
    home1 = next(p for p in state.planets if p[1] == 1)

    after = step(
        scenario,
        state,
        [[[home0[0], 0.0, 4], [home1[0], 0.0, 4], [home0[0], 0.0, 99]], []],
    )

    assert [(f[1], f[5], f[6]) for f in after.fleets] == [(0, home0[0], 4)]
    new_home0 = next(p for p in after.planets if p[0] == home0[0])
    assert new_home0[5] == 10 - 4 + home0[6]  # launch, then production


def test_idle_episode_ends_at_step_499_in_a_tie(scenario: Scenario) -> None:
    state = reset(scenario)

    while not state.done:
        state = step(scenario, state, [[], []])

    assert state.step == 499
    assert state.rewards == [1, 1]
