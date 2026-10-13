"""Orbit Wars Rust port, behind the interface shared by every `env.py`.

    reset(scenario, config=None) -> State
    step(scenario, state, actions, config=None) -> State
    step_many(scenario, states, actions_list, config=None) -> list[State]

The rules run in the `orbit_wars_rs` extension built from this directory's
Cargo crate (`uv sync --group orbit-wars-rust`). States cross the boundary as
JSON of the reference dataclasses; floats keep every bit (Python writes the
shortest round-trip repr, the crate parses with `float_roundtrip`), so results
are comparable bit for bit.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import orbit_wars_rs

from simulate.orbit_wars.python.env import Config, Move, Scenario, State

_rs: Any = orbit_wars_rs

# One-slot cache that holds the Scenario itself: keying on id() is unsafe
# because a freed Scenario's id is reused by the next one.
_cached: tuple[Scenario, str] | None = None


def _scenario_json(scenario: Scenario) -> str:
    global _cached
    if _cached is None or _cached[0] is not scenario:
        _cached = (scenario, json.dumps(dataclasses.asdict(scenario)))
    return _cached[1]


def _config_kwargs(config: Config | None) -> dict[str, Any]:
    cfg = config or Config()
    return {"episode_steps": cfg.episode_steps, "ship_speed": cfg.ship_speed}


def reset(scenario: Scenario, config: Config | None = None) -> State:
    """State before the first turn (the official observation at step 0)."""
    return State(**json.loads(_rs.reset_json(_scenario_json(scenario))))


def step(
    scenario: Scenario,
    state: State,
    actions: list[list[Move]],
    config: Config | None = None,
) -> State:
    """One turn: (scenario, state, actions) -> next state."""
    out = _rs.step_json(
        _scenario_json(scenario),
        json.dumps(dataclasses.asdict(state)),
        json.dumps(actions),
        **_config_kwargs(config),
    )
    return State(**json.loads(out))


def step_many(
    scenario: Scenario,
    states: list[State],
    actions: list[list[list[Move]]],
    config: Config | None = None,
) -> list[State]:
    """Independent transitions, computed in one native call."""
    out = _rs.step_many_json(
        _scenario_json(scenario),
        json.dumps([dataclasses.asdict(s) for s in states]),
        json.dumps(actions),
        **_config_kwargs(config),
    )
    return [State(**d) for d in json.loads(out)]
