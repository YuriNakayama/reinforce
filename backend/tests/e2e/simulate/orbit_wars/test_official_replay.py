"""`replay_official` must reproduce an official episode from its action stream.

Requires the official engine:
    uv run --directory backend --with kaggle-environments==1.33.0 \
        pytest tests/e2e/simulate/orbit_wars/test_official_replay.py -q
"""

from __future__ import annotations

import dataclasses
import math

import pytest

pytest.importorskip("kaggle_environments")

from simulate.orbit_wars.kaggle.official import (  # noqa: E402
    replay_official,
    run_official,
)
from simulate.orbit_wars.python.env import Move  # noqa: E402


@pytest.mark.parametrize("seed", [0, 7])
def test_replay_reproduces_starter_game(seed: int) -> None:
    # Arrange
    recorded = run_official(seed, ["starter", "starter"])

    # Act
    replayed = replay_official(seed, recorded.actions)

    # Assert
    assert len(replayed.states) == len(recorded.states)
    assert replayed.actions == recorded.actions
    for t, (a, b) in enumerate(zip(replayed.states, recorded.states, strict=True)):
        assert dataclasses.asdict(a) == dataclasses.asdict(b), f"turn {t}"
    assert replayed.states[-1].done


def test_replay_accepts_more_than_10k_orders_per_turn() -> None:
    # Arrange: 12,000 one-ship orders from player 0's home planet (10 ships at
    # turn 0). The engine must accept them all; only 10 can launch.
    start = replay_official(0, []).states[0]
    home = next(p for p in start.planets if p[1] == 0)
    orders: list[Move] = [[home[0], 0.25 * math.pi, 1] for _ in range(12_000)]

    # Act
    ep = replay_official(0, [[orders, []]])

    # Assert
    after = ep.states[-1]
    assert after.step == 1
    assert after.next_fleet_id == home[5]
    assert next(p[5] for p in after.planets if p[0] == home[0]) == home[6]
