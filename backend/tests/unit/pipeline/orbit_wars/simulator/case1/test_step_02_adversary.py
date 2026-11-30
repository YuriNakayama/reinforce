from __future__ import annotations

import numpy as np
import pytest

from pipeline.orbit_wars.simulator.case1.script.step_02_jax_ship_maximum_size import (
    adversary,
    bound,
)
from simulate.orbit_wars.bench_policy import build_pool


def _ray(angle: float) -> tuple[np.ndarray, ...]:
    return (
        np.array([20.0]),
        np.array([50.0]),
        np.array([np.cos(angle)]),
        np.array([np.sin(angle)]),
    )


def test_ray_to_edge_and_circle() -> None:
    sx, sy, ux, uy = _ray(0.0)  # from (20, 50) towards +x
    assert bound.ray_to_edge(sx, sy, ux, uy)[0] == pytest.approx(80.0)
    assert bound.ray_to_circle(sx, sy, ux, uy, 50.0, 50.0, 10.0)[0] == pytest.approx(
        20.0
    )
    sx, sy, ux, uy = _ray(np.pi)  # away from the sun
    assert np.isinf(bound.ray_to_circle(sx, sy, ux, uy, 50.0, 50.0, 10.0)[0])
    assert bound.ray_to_circle(sx, sy, ux, uy, 20.0, 50.0, 1.0)[0] == 0.0  # inside


def test_longest_path_avoids_the_sun() -> None:
    # a planet left of the sun: the best path leaves along the diagonal, not across
    life = bound.longest_path(20.0, 50.0, 2.0)
    assert 50.0 < life < np.hypot(100, 100)


def test_bounds_are_ordered() -> None:
    b = bound.scenario_bounds(build_pool([0])[0])
    assert b["production"] > 0
    assert b["flow_bound"] <= b["total_bound"]


def test_maximizer_floods_and_never_attacks() -> None:
    pytest.importorskip("orbit_wars_rs")  # play() runs on the Rust batch
    pool = build_pool([0])
    res = adversary.play(
        pool, 2, adversary.Params(switch=100, reserve=0, cap=0), "passive"
    )

    assert res["peak_max"] > 256  # far above the JAX capacity
    assert res["orders_peak_per_player"][0] > 64  # far above M_MAX
    assert res["orders_peak_per_player"][1] == 0  # passive opponent


def test_to_array_pads_rows() -> None:
    arr = adversary.to_array([[[1.0, 0.5, 1.0]], [], [], [[2.0, 0.1, 3.0]] * 2], 2)
    assert arr.shape == (2, 2, 2, 3)
    assert arr[0, 1].sum() == 0
    assert arr[1, 1, 1].tolist() == [2.0, 0.1, 3.0]
