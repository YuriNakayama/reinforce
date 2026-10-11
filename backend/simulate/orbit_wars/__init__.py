"""Orbit Wars (Kaggle) simulators.

`reference` is a Python port of the official `kaggle_environments` 1.33.0
`orbit_wars` rules that takes a precomputed `Scenario` instead of a seed, so
other implementations (JAX, Rust, ...) can be compared against it without
reproducing Python's RNG. See
`docs/experiment/orbit-wars/simulator/20261006_case1_simulator/plan.md`.
"""

from simulate.orbit_wars.python.reference import (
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
