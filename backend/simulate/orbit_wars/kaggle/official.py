"""Run the official kaggle_environments engine and convert its steps to `State`.

kaggle-environments is not a project dependency (it pulls in a large stack);
callers run with `uv run --with kaggle-environments==1.33.0 ...`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from simulate.orbit_wars.python.reference import Move, State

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


def run_official(seed: int, agents: list[str]) -> OfficialEpisode:
    """Play one episode with the official engine and record states and actions."""
    import kaggle_environments
    from kaggle_environments import make

    if kaggle_environments.__version__ != OFFICIAL_VERSION:
        raise RuntimeError(
            f"expected kaggle-environments {OFFICIAL_VERSION}, "
            f"got {kaggle_environments.__version__}"
        )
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
