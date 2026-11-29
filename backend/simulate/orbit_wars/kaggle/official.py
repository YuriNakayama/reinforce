"""Run the official kaggle_environments engine and convert its steps to `State`.

kaggle-environments is not a project dependency (it pulls in a large stack);
callers run with `uv run --with kaggle-environments==1.33.0 ...`.

  run_official(seed, agents)     play named agents with `env.run`
  replay_official(seed, actions) feed a recorded action stream to `env.step`
                                 (no agents, no act timeouts)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from simulate.orbit_wars.python.env import Move, State

OFFICIAL_VERSION: str = "1.33.0"


@dataclass(frozen=True)
class OfficialEpisode:
    seed: int
    agents: list[str]
    states: list[State]  # states[t] = observation after t transitions
    actions: list[list[list[Move]]]  # actions[t] = per-player moves applied at t


def plain(x: Any) -> Any:
    """kaggle Struct / dict / tuple -> plain dict / list for exact comparison."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [plain(v) for v in x]
    return x


def state_from_official(step_state: list[Any]) -> State:
    """One entry of `env.steps` (all agents) -> State."""
    obs = step_state[0].observation
    done = all(s.status != "ACTIVE" for s in step_state)
    return State(
        planets=plain(obs.planets),
        initial_planets=plain(obs.initial_planets),
        fleets=plain(obs.fleets),
        next_fleet_id=int(obs.next_fleet_id),
        comets=plain(obs.comets),
        comet_planet_ids=plain(obs.comet_planet_ids),
        angular_velocity=float(obs.angular_velocity),
        step=int(obs.step),
        done=done,
        rewards=[int(s.reward or 0) for s in step_state],
    )


def _check_version() -> None:
    import kaggle_environments

    if kaggle_environments.__version__ != OFFICIAL_VERSION:
        raise RuntimeError(
            f"expected kaggle-environments {OFFICIAL_VERSION}, "
            f"got {kaggle_environments.__version__}"
        )


def run_official(seed: int, agents: list[str]) -> OfficialEpisode:
    """Play one episode with the official engine and record states and actions."""
    from kaggle_environments import make

    _check_version()
    # The official `random` agent draws from the global `random` module, so
    # seed it too; otherwise golden episodes differ from run to run.
    random.seed(f"orbit_wars-agents-{seed}-{','.join(agents)}")
    env = make("orbit_wars", configuration={"seed": seed})
    env.run(agents)
    steps = env.steps
    states = [state_from_official(s) for s in steps]
    actions = [
        [plain(steps[t + 1][i].action) or [] for i in range(len(agents))]
        for t in range(len(steps) - 1)
    ]
    return OfficialEpisode(seed=seed, agents=agents, states=states, actions=actions)


def replay_official(
    seed: int,
    actions: list[list[list[Move]]],
    agents: list[str] | None = None,
) -> OfficialEpisode:
    """Replay a recorded action stream in the official engine.

    `actions[t]` holds every player's moves for turn t (`[from_id, angle,
    ships]`, ids and ships as int: the official action schema rejects floats
    there). The engine is driven with `env.reset()` / `env.step(...)` directly,
    so no agent runs and no act timeout applies; the replay stops when the
    episode is done (remaining actions are ignored) or the actions run out.
    A player whose action the engine marks INVALID / ERROR is an error: the
    recorded stream did not replay as recorded.

    Each turn is converted to a `State` right away and its `env.steps` entry is
    replaced by None (the list keeps its length, from which the engine derives
    `observation.step`), so a game with tens of thousands of fleets does not
    hold every turn twice.
    """
    from kaggle_environments import make

    _check_version()
    n = len(actions[0]) if actions else 2
    env = make("orbit_wars", configuration={"seed": seed})
    env.reset(n)
    states = [state_from_official(env.steps[-1])]
    applied: list[list[list[Move]]] = []
    for t, moves in enumerate(actions):
        if env.done:
            break
        out = env.step([list(m) for m in moves])
        bad = [(i, s.status) for i, s in enumerate(out) if s.status in _BAD_STATUS]
        if bad:
            raise RuntimeError(f"seed {seed} turn {t}: engine rejected actions {bad}")
        states.append(state_from_official(env.steps[-1]))
        applied.append(moves)
        env.steps[-2] = None  # keep len(env.steps): the engine derives obs.step from it
    return OfficialEpisode(
        seed=seed, agents=agents or ["replay"] * n, states=states, actions=applied
    )


_BAD_STATUS: frozenset[str] = frozenset({"INVALID", "ERROR", "TIMEOUT"})
