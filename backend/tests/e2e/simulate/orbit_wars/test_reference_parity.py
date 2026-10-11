"""The scenario-driven Python reference must match the official engine bit for bit.

Requires the official engine:
    uv run --directory backend --with kaggle-environments==1.33.0 \
        pytest tests/e2e/simulate/orbit_wars -q
"""

from __future__ import annotations

import dataclasses

import pytest

pytest.importorskip("kaggle_environments")

from simulate.orbit_wars import make_scenario, reset, step  # noqa: E402
from simulate.orbit_wars.kaggle.official import (  # noqa: E402
    OfficialEpisode,
    run_official,
)
from simulate.orbit_wars.python.reference import State  # noqa: E402

SEEDS = list(range(10))
AGENT_PAIRS = [["starter", "starter"], ["random", "random"], ["random", "starter"]]


def diff_fields(actual: State, expected: State) -> list[str]:
    a, e = dataclasses.asdict(actual), dataclasses.asdict(expected)
    return [k for k in a if a[k] != e[k]]


@pytest.fixture(
    scope="module", params=[(s, tuple(p)) for s in SEEDS for p in AGENT_PAIRS]
)
def episode(request: pytest.FixtureRequest) -> OfficialEpisode:
    seed, agents = request.param
    return run_official(seed, list(agents))


def test_scenario_initial_state_matches_official(episode: OfficialEpisode) -> None:
    scenario = make_scenario(episode.seed)

    initial = reset(scenario)

    assert diff_fields(initial, episode.states[0]) == []


def test_scenario_comets_match_official(episode: OfficialEpisode) -> None:
    scenario = make_scenario(episode.seed)
    # A group is first seen with path_index 0 in the state right after it spawns.
    # Comet ids are reused once earlier comets expire, so key on the step too.
    official = []
    for t, s in enumerate(episode.states):
        planets = {p[0]: p for p in s.planets}
        for group in s.comets:
            if group["path_index"] == 0:
                ids = group["planet_ids"]
                official.append((t, ids, group["paths"], planets[ids[0]][5]))

    # Episodes can end early by elimination; later spawns never reach the replay.
    last = len(episode.states) - 1
    ours = [
        (c.spawn_step, c.planet_ids, c.paths, c.ships)
        for c in scenario.comet_spawns
        if c.spawn_step <= last
    ]

    assert ours == official


def test_full_episode_replay_matches_official(episode: OfficialEpisode) -> None:
    scenario = make_scenario(episode.seed)
    state = reset(scenario)

    for t, moves in enumerate(episode.actions):
        state = step(scenario, state, moves)
        assert diff_fields(state, episode.states[t + 1]) == [], f"turn {t + 1}"


def test_every_transition_from_recorded_state_matches_official(
    episode: OfficialEpisode,
) -> None:
    scenario = make_scenario(episode.seed)

    mismatches = [
        (
            t + 1,
            diff_fields(
                step(scenario, episode.states[t], moves), episode.states[t + 1]
            ),
        )
        for t, moves in enumerate(episode.actions)
    ]

    assert [m for m in mismatches if m[1]] == []
