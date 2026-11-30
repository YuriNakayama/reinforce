from __future__ import annotations

from pipeline.orbit_wars.simulator.case1.script.step_02_jax_ship_maximum_size import (
    capacity,
    fleet_max,
)
from pipeline.orbit_wars.simulator.case1.script.step_03_parallel_setting import run


def test_summarize_counts_games_over_each_capacity() -> None:
    s = fleet_max.summarize([10, 20, 300, 600])

    assert s["games"] == 4
    assert s["max"] == 600
    assert s["over"] == {"256": 2, "512": 1, "1024": 0}
    assert s["quantiles"]["1.0"] == 600.0
    assert sum(s["hist16"].values()) == 4


def test_games_ladder_doubles_up_to_the_limit() -> None:
    assert capacity.games_ladder(1024, 5000) == [1024, 2048, 4096]


def test_thread_ladder_ends_at_the_cpu_count() -> None:
    assert run.thread_ladder(12) == [1, 2, 4, 8, 12]
    assert run.thread_ladder(8) == [1, 2, 4, 8]
    assert run.thread_ladder(1) == [1]


def test_pool_paths_point_at_the_shared_scenarios() -> None:
    suffix = "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
    for module in (fleet_max, capacity, run):
        assert module.POOL.as_posix().endswith(suffix)
        assert (module.POOL.parents[6] / "backend" / "pipeline").is_dir()
