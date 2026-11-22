"""Experiment 2-4: a hand-written agent that maximizes live fleets.

Two phases:
  1. before `switch`, grow production: every own planet with >= 40 ships sends
     half to the nearest neutral planet (starter-like expansion that never
     attacks, so the opponent is not eliminated and the game lasts 499 turns);
  2. from `switch` on, every own planet keeps `reserve` ships and launches the
     rest (at most `cap` per planet per turn) as 1-ship fleets along the
     direction with the longest clear path (avoiding the sun and the planets'
     current positions), so each fleet lives as long as possible.

The parameters are searched on the Rust batch (bit-identical to the official
engine) against three opponents: `passive` (no moves), `starter` (the official
starter's rule, from observations) and `self` (both players maximize). The
objective is the per-game peak of live fleets (both players' fleets, counted
after every turn); the peak number of launch orders one player sends in one
turn is recorded too (the JAX port's limit is M_MAX = 64).

    uv sync --group orbit-wars-rust
    uv run python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_02_jax_ship_maximum_size.adversary
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from pipeline.orbit_wars.simulator.case1.script.step_02_jax_ship_maximum_size.bound import (  # noqa: E501
    ray_to_circle,
    ray_to_edge,
)
from simulate.orbit_wars.bench_policy import load_pool
from simulate.orbit_wars.python.env import (
    CENTER,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
    Config,
    Scenario,
)

logger = logging.getLogger(__name__)

STEP = "step_02_jax_ship_maximum_size"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT: Path = CASE_DIR / "output" / STEP / "adversary.json"
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)
TURNS = Config().episode_steps - 1
N_ANGLES = 32
MARGIN = 0.5  # clearance kept from the sun and planets when choosing a direction
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Params:
    switch: int  # first turn of phase 2
    reserve: int  # ships each planet keeps in phase 2
    cap: int  # 1-ship launches per planet per turn in phase 2 (0 = no cap)


def _view(planets: npt.NDArray[np.float32]) -> dict[str, Any]:
    """(B, 2, P, F) observations -> named arrays (positions in board units)."""
    return {
        "exists": planets[..., 0] > 0.5,
        "mine": planets[..., 1] > 0.5,
        "neutral": planets[..., 3] > 0.5,
        "x": planets[..., 4].astype(np.float64) * 100.0,
        "y": planets[..., 5].astype(np.float64) * 100.0,
        "r": planets[..., 6].astype(np.float64) * 10.0,
        "ships": np.rint(planets[..., 7].astype(np.float64) * 100.0).astype(np.int64),
    }


def best_angles(v: dict[str, Any]) -> tuple[FloatArray, FloatArray]:
    """Per planet (B, 2, P): the launch angle with the longest clear path, and it."""
    a = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)
    ux, uy = np.cos(a), np.sin(a)  # (K,)
    x, y, r = (v[k][..., None] for k in ("x", "y", "r"))  # (B, 2, P, 1)
    sx, sy = x + ux * (r + 0.1), y + uy * (r + 0.1)  # (B, 2, P, K)
    t = np.minimum(
        ray_to_edge(sx, sy, ux, uy),
        ray_to_circle(sx, sy, ux, uy, CENTER, CENTER, SUN_RADIUS + MARGIN),
    )
    # other planets (current positions): (B, 2, P, K, Q)
    ox, oy, orad = (v[k][:, :, None, None, :] for k in ("x", "y", "r"))
    hit = ray_to_circle(
        sx[..., None], sy[..., None], ux[:, None], uy[:, None], ox, oy, orad + MARGIN
    )
    q = np.arange(v["x"].shape[-1])
    other = v["exists"][:, :, None, None, :] & (q[None, :] != q[:, None])[:, None, :]
    t = np.minimum(t, np.where(other, hit, np.inf).min(-1))
    k = t.argmax(-1)
    return a[k], np.take_along_axis(t, k[..., None], -1)[..., 0]


def expand_moves(
    v: dict[str, Any], static_only: bool, neutral_only: bool = False
) -> list[list[list[float]]]:
    """Starter's rule per (game, player), flattened B*2: every own planet with
    >= 40 ships sends half to the nearest planet it does not own (`static_only`:
    only non-rotating targets, as the official starter; `neutral_only`: never
    attack the opponent, so the game is not ended early by elimination)."""
    b, n, p = v["x"].shape
    orbital = np.hypot(v["x"] - CENTER, v["y"] - CENTER)
    target_ok = v["exists"][..., None, :] & ~v["mine"][..., None, :]
    if static_only:
        target_ok &= ((orbital + v["r"]) >= ROTATION_RADIUS_LIMIT)[..., None, :]
    if neutral_only:
        target_ok &= v["neutral"][..., None, :]
    d = np.hypot(
        v["x"][..., :, None] - v["x"][..., None, :],
        v["y"][..., :, None] - v["y"][..., None, :],
    )
    d = np.where(target_ok, d, np.inf)
    t = d.argmin(-1)
    has = np.isfinite(d.min(-1))
    send = v["ships"] // 2
    go = v["mine"] & has & (send >= 20)
    tx = np.take_along_axis(v["x"], t, -1)
    ty = np.take_along_axis(v["y"], t, -1)
    angle = np.arctan2(ty - v["y"], tx - v["x"])
    out: list[list[list[float]]] = []
    for g in range(b):
        for pl in range(n):
            idx = np.flatnonzero(go[g, pl])
            out.append(
                [[float(i), float(angle[g, pl, i]), float(send[g, pl, i])] for i in idx]
            )
    return out


def flood_moves(v: dict[str, Any], prm: Params) -> list[list[list[float]]]:
    """Phase 2 per (game, player): many 1-ship fleets along each planet's best path."""
    b, n, _ = v["x"].shape
    angle, _ = best_angles(v)
    count = np.where(v["mine"], np.maximum(v["ships"] - prm.reserve, 0), 0)
    if prm.cap:
        count = np.minimum(count, prm.cap)
    out: list[list[list[float]]] = []
    for g in range(b):
        for pl in range(n):
            idx = np.flatnonzero(count[g, pl])
            rows = np.repeat(idx, count[g, pl, idx])
            out.append([[float(i), float(angle[g, pl, i]), 1.0] for i in rows])
    return out


def to_array(moves: list[list[list[float]]], b: int) -> npt.NDArray[np.float64]:
    m = max(1, max(len(x) for x in moves))
    arr = np.zeros((b * 2, m, 3))
    for i, rows in enumerate(moves):
        if rows:
            arr[i, : len(rows)] = rows
    return arr.reshape(b, 2, m, 3)


def play(
    pool: list[Scenario], games: int, prm: Params, opponent: str, threads: int = 0
) -> dict[str, Any]:
    """`games` full episodes, player 0 = the maximizer -> peak fleets and orders."""
    from simulate.orbit_wars.rust.env import make_batch

    env = make_batch(pool, games, seed=0, threads=threads)
    peak_orders = np.zeros(2, np.int64)
    for turn in range(TURNS):
        planets, _ = env.observe()
        v = _view(planets)
        mover = (
            flood_moves(v, prm)
            if turn >= prm.switch
            else expand_moves(v, static_only=False, neutral_only=True)
        )
        if opponent == "self":
            moves = mover
        else:
            other = (
                expand_moves(v, True)
                if opponent == "starter"
                else [[] for _ in range(games * 2)]
            )
            moves = [mover[i] if i % 2 == 0 else other[i] for i in range(games * 2)]
        counts = np.asarray([len(x) for x in moves]).reshape(games, 2)
        peak_orders = np.maximum(peak_orders, counts.max(0))
        env.step(to_array(moves, games))
    peaks = env.take_episode_fleet_max().astype(np.int64)
    return {
        "params": asdict(prm),
        "opponent": opponent,
        "games": games,
        "peak_mean": float(peaks.mean()),
        "peak_max": int(peaks.max()),
        "peak_quantiles": {
            str(q): float(np.quantile(peaks, q)) for q in (0.5, 0.9, 0.99, 1.0)
        },
        "orders_peak_per_player": peak_orders.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-games", type=int, default=32)
    parser.add_argument("--eval-games", type=int, default=256)
    parser.add_argument("--switch", default="0,100,200,300,350,400,450")
    parser.add_argument("--reserve", default="0,10")
    parser.add_argument("--cap", default="0,20")
    parser.add_argument("--opponents", default="passive,starter,self")
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    pool = load_pool(args.pool)
    grid = [
        Params(int(s), int(r), int(c))
        for s, r, c in itertools.product(
            args.switch.split(","), args.reserve.split(","), args.cap.split(",")
        )
    ]
    record: dict[str, Any] = {"search": [], "best": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for opp in args.opponents.split(","):
        best: dict[str, Any] | None = None
        for prm in grid:
            t0 = time.perf_counter()
            res = play(pool, args.search_games, prm, opp)
            res["wall_s"] = time.perf_counter() - t0
            record["search"].append(res)
            args.out.write_text(json.dumps(record, indent=1))
            logger.info(
                "search %s %s: peak mean %.0f max %d, orders %s (%.0fs)",
                opp,
                prm,
                res["peak_mean"],
                res["peak_max"],
                res["orders_peak_per_player"],
                res["wall_s"],
            )
            if best is None or res["peak_mean"] > best["peak_mean"]:
                best = res
        assert best is not None
        prm = Params(**best["params"])
        t0 = time.perf_counter()
        res = play(pool, args.eval_games, prm, opp)
        res["wall_s"] = time.perf_counter() - t0
        record["best"].append(res)
        args.out.write_text(json.dumps(record, indent=1))
        logger.info(
            "best %s %s on %d games: peak mean %.0f p99 %.0f max %d, orders %s",
            opp,
            prm,
            args.eval_games,
            res["peak_mean"],
            res["peak_quantiles"]["0.99"],
            res["peak_max"],
            res["orders_peak_per_player"],
        )


if __name__ == "__main__":
    main()
