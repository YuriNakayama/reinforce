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
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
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


# --- fast path: games held in Rust memory ---------------------------------------


class RustBatch(Protocol):
    """`orbit_wars_rs.BatchEnv` (see `rust/src/lib.rs`)."""

    num_games: int
    num_threads: int
    scenario_index: list[int]
    episode: list[int]

    def step_load(
        self, threshold: int
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]: ...
    def step(
        self, actions: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]: ...
    def stats(self) -> tuple[int, int, int, int]: ...
    def reset_stats(self) -> None: ...
    def fleet_counts(self) -> npt.NDArray[np.int64]: ...
    def take_episode_fleet_max(self) -> npt.NDArray[np.uint64]: ...
    def observe(
        self,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
    def state_json(self, slot: int) -> str: ...


def make_batch(
    scenarios: list[Scenario],
    num_games: int,
    seed: int,
    *,
    threads: int = 0,
    config: Config | None = None,
) -> RustBatch:
    """`orbit_wars_rs.BatchEnv`: N games stepped on a rayon pool (threads=0: all cores).

    `step_load(threshold)` plays the benchmark load policy, `step(actions)` takes
    a float64 array (N, players, moves, 3); both return (done[N], rewards[N, players])
    and reset finished games in the order of `bench_policy.ReferenceBatch`.
    `stats()` -> (turns, episodes, fleet_sum, fleet_max) since `reset_stats()`.
    """
    out: RustBatch = _rs.BatchEnv(
        json.dumps([dataclasses.asdict(s) for s in scenarios]),
        num_games,
        seed,
        threads,
        **_config_kwargs(config),
    )
    return out


def batch_state(batch: RustBatch, slot: int) -> State:
    """One slot's state as a reference State."""
    return State(**json.loads(batch.state_json(slot)))
