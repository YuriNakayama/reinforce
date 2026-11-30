"""`simulate.orbit_wars.compare`: a NaN float is never reported as a match."""

from __future__ import annotations

import dataclasses
import math

from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.parity import starter_policy
from simulate.orbit_wars.python import env as py_env


def test_nan_float_counts_as_infinite_error() -> None:
    scenario = py_env.make_scenario(0)
    ref = py_env.reset(scenario)
    while not ref.fleets:
        ref = py_env.step(
            scenario, ref, [starter_policy(ref, 0), starter_policy(ref, 1)]
        )
    fleets = [list(f) for f in ref.fleets]
    fleets[0][2] = math.nan
    bad = dataclasses.replace(ref, fleets=fleets)

    assert compare_states(bad, ref).max_float_err == math.inf
    assert compare_states(ref, bad).max_float_err == math.inf
    assert compare_states(ref, ref).max_float_err == 0.0
