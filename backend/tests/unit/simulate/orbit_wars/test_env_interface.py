"""Every implementation's env.py exposes the same reset / step / step_many."""

from __future__ import annotations

import importlib
import importlib.util
import inspect

import pytest

from simulate.orbit_wars.parity import IMPLS, load_env
from simulate.orbit_wars.python import env as py_env

SIGNATURES: dict[str, list[str]] = {
    "reset": ["scenario", "config"],
    "step": ["scenario", "state", "actions", "config"],
    "step_many": ["scenario", "states", "actions", "config"],
}


def _skip_if_unavailable(impl: str) -> None:
    if impl == "rust" and importlib.util.find_spec("orbit_wars_rs") is None:
        pytest.skip("orbit_wars_rs not built (uv sync --group orbit-wars-rust)")


@pytest.mark.parametrize("impl", IMPLS)
def test_env_module_has_the_shared_signatures(impl: str) -> None:
    _skip_if_unavailable(impl)
    module = importlib.import_module(f"simulate.orbit_wars.{impl}.env")

    for name, expected in SIGNATURES.items():
        params = inspect.signature(getattr(module, name)).parameters.values()
        positional = [p.name for p in params if p.kind != p.KEYWORD_ONLY]
        assert positional == expected, f"{impl}.{name}"


@pytest.mark.parametrize("impl", IMPLS)
def test_reset_and_one_step_agree_with_the_reference(impl: str) -> None:
    _skip_if_unavailable(impl)
    env = load_env(impl)
    scenario = py_env.make_scenario(5)
    ref0 = py_env.reset(scenario)
    home = next(p for p in ref0.planets if p[1] == 0)
    moves = [[[home[0], 0.5, 4]], []]

    state0 = env.reset(scenario)
    state1 = env.step(scenario, state0, moves)
    (many,) = env.step_many(scenario, [state0], [moves])

    assert state0 == ref0
    assert state1.fleets[0][6] == 4 and state1.step == 1
    assert many == state1
