"""Experiment 2-1: how many live fleets can one game reach?

Distribution of the per-game peak of live fleets (counted after every turn,
before the reset), for

  * the official agents (starter / random) on the Python reference, which is
    bit-identical to the official engine, one game per pool scenario and pair;
  * the benchmark load policy at its three levels on the Rust batch (bit-identical
    to the reference), `--games` games for `--turns` turns.

    uv sync --group orbit-wars-rust
    uv run python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_02_jax_ship_maximum_size.fleet_max
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from simulate.orbit_wars.bench_policy import LOAD_LEVELS, load_pool
from simulate.orbit_wars.parity import seeded_random_policy, starter_policy
from simulate.orbit_wars.python.env import Scenario, reset, step

logger = logging.getLogger(__name__)

STEP = "step_02_jax_ship_maximum_size"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT: Path = CASE_DIR / "output" / STEP / "fleet_max.json"
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)
PAIRS: tuple[tuple[str, str], ...] = (
    ("starter", "starter"),
    ("random", "starter"),
    ("random", "random"),
)
CAPACITIES: tuple[int, ...] = (256, 512, 1024)
QUANTILES: tuple[float, ...] = (0.5, 0.9, 0.99, 0.999, 1.0)


def summarize(peaks: Sequence[int]) -> dict[str, Any]:
    """Quantiles, counts above each capacity and a histogram of per-game peaks."""
    a = np.asarray(peaks, dtype=np.int64)
    hist = np.bincount(a // 16)
    return {
        "games": int(a.size),
        "mean": float(a.mean()),
        "quantiles": {str(q): float(np.quantile(a, q)) for q in QUANTILES},
        "max": int(a.max()),
        "over": {str(c): int((a > c).sum()) for c in CAPACITIES},
        "hist16": {str(16 * i): int(n) for i, n in enumerate(hist) if n},
    }


def _official_peak(args: tuple[Scenario, int, tuple[str, str]]) -> int:
    scenario, game, pair = args
    policies = [
        starter_policy if name == "starter" else seeded_random_policy(game * 2 + p)
        for p, name in enumerate(pair)
    ]
    s = reset(scenario)
    peak = 0
    while not s.done:
        s = step(scenario, s, [pol(s, p) for p, pol in enumerate(policies)])
        peak = max(peak, len(s.fleets))
    return peak


def official_peaks(
    pool: Sequence[Scenario], pair: tuple[str, str], workers: int
) -> list[int]:
    jobs = [(sc, g, pair) for g, sc in enumerate(pool)]
    with ProcessPoolExecutor(workers or None) as ex:
        return list(ex.map(_official_peak, jobs, chunksize=8))


def load_peaks(
    pool: Sequence[Scenario], load: str, games: int, turns: int
) -> list[int]:
    from simulate.orbit_wars.rust.env import make_batch

    b = make_batch(list(pool), games, seed=0)
    thr = LOAD_LEVELS[load]
    for _ in range(turns):
        b.step_load(thr)
    return [int(x) for x in b.take_episode_fleet_max()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--games", type=int, default=8192, help="load policy games")
    parser.add_argument("--turns", type=int, default=2000, help="load policy turns")
    parser.add_argument("--official-games", type=int, default=0, help="0 = pool size")
    parser.add_argument("--workers", type=int, default=0, help="0 = all cores")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    pool = load_pool(args.pool)
    official = pool[: args.official_games or len(pool)]
    record: dict[str, Any] = {"pool": str(args.pool), "results": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runs: list[tuple[str, Any]] = [(f"official:{a},{b}", (a, b)) for a, b in PAIRS]
    runs += [(f"load:{lv}", lv) for lv in ("low", "standard", "high")]
    for name, what in runs:
        t0 = time.perf_counter()
        if name.startswith("official"):
            peaks = official_peaks(official, what, args.workers)
        else:
            peaks = load_peaks(pool, what, args.games, args.turns)
        record["results"][name] = {
            **summarize(peaks),
            "wall_s": time.perf_counter() - t0,
        }
        args.out.write_text(json.dumps(record, indent=1))
        r = record["results"][name]
        logger.info(
            "%s: %d games, peak mean %.1f, p99.9 %.0f, max %d, over %s",
            name,
            r["games"],
            r["mean"],
            r["quantiles"]["0.999"],
            r["max"],
            r["over"],
        )


if __name__ == "__main__":
    main()
