"""Experiment 2-3: an upper bound on live fleets per game, from the rules alone.

Facts used (`simulate/orbit_wars/python/env.py`):
  * every fleet carries >= 1 ship, and ships only come from the starting
    planets, comets and production (+production per owned planet per turn);
  * one planet may launch any number of fleets per turn;
  * a 1-ship fleet moves 1 unit per turn and dies only on a planet, the sun
    (radius 10) or the board edge (100 x 100).

So, per scenario,
  total bound  live fleets <= every ship that can ever exist
               = starting ships + comet ships + production of every planet
                 (and comet) on every turn;
  flow bound   with ships launched as soon as they are produced, live fleets
               <= production per turn x the longest life of a 1-ship fleet
               (the longest straight path from a planet that avoids the sun).

    uv run python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_02_jax_ship_maximum_size.bound
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from simulate.orbit_wars.bench_policy import load_pool
from simulate.orbit_wars.python.env import (
    BOARD_SIZE,
    CENTER,
    COMET_PRODUCTION,
    SUN_RADIUS,
    Config,
    Scenario,
)

logger = logging.getLogger(__name__)

STEP = "step_02_jax_ship_maximum_size"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT: Path = CASE_DIR / "output" / STEP / "bound.json"
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)
TURNS = Config().episode_steps - 1
FloatArray = npt.NDArray[np.float64]


def ray_to_circle(
    sx: FloatArray,
    sy: FloatArray,
    ux: FloatArray,
    uy: FloatArray,
    cx: FloatArray | float,
    cy: FloatArray | float,
    r: FloatArray | float,
) -> FloatArray:
    """Distance along unit rays (s, u) to a circle (inf if missed, 0 if inside)."""
    dx, dy = sx - cx, sy - cy
    b = ux * dx + uy * dy
    c = dx * dx + dy * dy - np.asarray(r) ** 2
    disc = b * b - c
    root = np.sqrt(np.maximum(disc, 0.0))
    t = -b - root
    hit = (disc >= 0) & (t >= 0)
    out = np.where(hit, t, np.inf)
    return np.where(c <= 0, 0.0, out)


def ray_to_edge(
    sx: FloatArray, sy: FloatArray, ux: FloatArray, uy: FloatArray
) -> FloatArray:
    """Distance along unit rays to the board edge."""
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(
            ux > 0, (BOARD_SIZE - sx) / ux, np.where(ux < 0, -sx / ux, np.inf)
        )
        ty = np.where(
            uy > 0, (BOARD_SIZE - sy) / uy, np.where(uy < 0, -sy / uy, np.inf)
        )
    return np.maximum(np.minimum(tx, ty), 0.0)


def longest_path(x: float, y: float, r: float, angles: int = 720) -> float:
    """Longest straight path of a fleet launched from a planet at (x, y), radius r,
    before the edge or the sun (other planets ignored: an upper bound)."""
    a = np.linspace(0, 2 * np.pi, angles, endpoint=False)
    ux, uy = np.cos(a), np.sin(a)
    sx, sy = x + ux * (r + 0.1), y + uy * (r + 0.1)
    t = np.minimum(
        ray_to_edge(sx, sy, ux, uy),
        ray_to_circle(sx, sy, ux, uy, CENTER, CENTER, SUN_RADIUS),
    )
    return float(t.max())


def scenario_bounds(sc: Scenario) -> dict[str, float]:
    ships0 = sum(p[5] for p in sc.planets)
    prod = sum(p[6] for p in sc.planets)
    comet_ships = sum(s.ships * len(s.planet_ids) for s in sc.comet_spawns)
    comet_prod = sum(
        COMET_PRODUCTION * len(s.planet_ids) * (TURNS - s.spawn_step)
        for s in sc.comet_spawns
    )
    life = max(longest_path(p[2], p[3], p[4]) for p in sc.planets)
    return {
        "start_ships": ships0,
        "production": prod,
        "longest_life": life,
        "total_bound": ships0 + comet_ships + TURNS * prod + comet_prod,
        "flow_bound": prod * life,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    rows = [scenario_bounds(sc) for sc in load_pool(args.pool)]
    summary: dict[str, Any] = {}
    for k in rows[0]:
        v = np.asarray([r[k] for r in rows])
        summary[k] = {
            "min": float(v.min()),
            "median": float(np.median(v)),
            "max": float(v.max()),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"scenarios": len(rows), "summary": summary}, indent=1)
    )
    for k, s in summary.items():
        logger.info(
            "%s: min %.0f, median %.0f, max %.0f", k, s["min"], s["median"], s["max"]
        )


if __name__ == "__main__":
    main()
