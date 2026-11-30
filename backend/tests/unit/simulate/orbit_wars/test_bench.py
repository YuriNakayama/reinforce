"""Benchmark CLI smoke test: every implementation writes a result record."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from simulate.orbit_wars import bench

IMPLS = ["python", "jax"] + (
    ["rust"] if importlib.util.find_spec("orbit_wars_rs") else []
)


@pytest.fixture(scope="module")
def pool_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("pool") / "pool.json"
    bench.main(["pool", "--seeds", "0:2", "--out", str(path)])
    return path


@pytest.mark.parametrize("impl", IMPLS)
def test_run_writes_results(pool_path: Path, tmp_path: Path, impl: str) -> None:
    out = tmp_path / f"{impl}.json"
    bench.main(
        ["run", "--impl", impl, "--dtype", "f32", "--games", "2", "--threads", "1",
         "--load", "low,high", "--steps", "3", "--repeats", "2",
         "--pool", str(pool_path), "--out", str(out)]
    )  # fmt: skip
    record = json.loads(out.read_text())
    assert record["pool"]["size"] == 2
    assert record["machine"]["cpu_count"]
    results = record["results"]
    assert [r["load"] for r in results] == ["low", "high"]
    for r in results:
        assert r["impl"] == impl
        assert r["steps_per_s"] > 0
        assert len(r["repeats"]) == 2
        assert r["peak_rss_mb"] > 0


def _stats(pool_path: Path, tmp_path: Path, impl: str) -> tuple[int, float, int]:
    out = tmp_path / f"{impl}.json"
    bench.main(
        ["run", "--impl", impl, "--games", "3", "--threads", "1", "--load", "high",
         "--steps", "40", "--warmup", "20", "--repeats", "2",
         "--pool", str(pool_path), "--out", str(out)]
    )  # fmt: skip
    r = json.loads(out.read_text())["results"][0]
    return r["episodes"], r["fleets_mean"], r["fleets_max"]


def test_implementations_count_the_same_games(pool_path: Path, tmp_path: Path) -> None:
    """Same protocol and counting rule: one-process python == rust == jax (f64)."""
    ref = _stats(pool_path, tmp_path, "python")
    assert ref[1] > 0
    for impl in IMPLS[1:]:
        assert _stats(pool_path, tmp_path, impl) == ref, impl
