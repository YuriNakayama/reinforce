"""Orbit Wars (Kaggle) simulators.

`reference` is a Python port of the official `kaggle_environments` 1.33.0
`orbit_wars` rules that takes a precomputed `Scenario` instead of a seed, so
other implementations (JAX, Rust, ...) can be compared against it without
reproducing Python's RNG. See
`backend/pipeline/orbit_wars/simulator/case1/report/00_plan.md`.
"""

from simulate.orbit_wars.python.env import (
    CometSpawn,
    Config,
    Scenario,
    State,
    make_scenario,
    reset,
    step,
)

__all__ = [
    "CometSpawn",
    "Config",
    "Scenario",
    "State",
    "make_scenario",
    "reset",
    "step",
]
