"""Fleet-maximizing adversary (experiment 2-4), on Rust batch observations.

Copied from `script/step_02_jax_ship_maximum_size/adversary.py` (`_view`,
`best_angles`, `expand_moves`, `flood_moves`, `to_array`) and `bound.py`
(`ray_to_circle`, `ray_to_edge`) unchanged; study-case steps share no code.
`maximizer_moves` is the per-turn move choice of `adversary.play`.

Phase 1 (turn < switch): every own planet with >= 40 ships sends half to the
nearest neutral planet. Phase 2: every own planet keeps `reserve` ships and
launches the rest (at most `cap` per planet, 0 = no cap) as 1-ship fleets along
its longest clear path. Best parameters (output/step_02.../adversary.json):
vs passive switch=450, vs starter switch=300, vs self switch=450; reserve=0,
cap=0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from simulate.orbit_wars.python.env import (
    BOARD_SIZE,
    CENTER,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
)

N_ANGLES = 32
MARGIN = 0.5  # clearance kept from the sun and planets when choosing a direction
FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Params:
    switch: int  # first turn of phase 2
    reserve: int  # ships each planet keeps in phase 2
    cap: int  # 1-ship launches per planet per turn in phase 2 (0 = no cap)


BEST: dict[str, Params] = {
    "passive": Params(450, 0, 0),
    "starter": Params(300, 0, 0),
    "self": Params(450, 0, 0),
}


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


def maximizer_moves(
    v: dict[str, Any], turn: int, prm: Params, opponent: str
) -> list[list[list[float]]]:
    """Both players' moves (flattened B*2) for one turn, player 0 = maximizer."""
    b = v["x"].shape[0]
    mover = (
        flood_moves(v, prm)
        if turn >= prm.switch
        else expand_moves(v, static_only=False, neutral_only=True)
    )
    if opponent == "self":
        return mover
    other = (
        expand_moves(v, True) if opponent == "starter" else [[] for _ in range(b * 2)]
    )
    return [mover[i] if i % 2 == 0 else other[i] for i in range(b * 2)]
