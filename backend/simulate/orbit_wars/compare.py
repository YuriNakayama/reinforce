"""Compare two reference `State`s: exact on discrete fields, error on floats.

Discrete: ids, owners, ship counts, production, which fleets / comets exist,
comet path indices, step, done, rewards. Floats: positions, radii, angles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from simulate.orbit_wars.python.env import State

# Indices of float entries in planet / fleet rows.
PLANET_FLOATS: tuple[int, ...] = (2, 3, 4)  # x, y, radius
FLEET_FLOATS: tuple[int, ...] = (2, 3, 4)  # x, y, angle


@dataclass
class Comparison:
    discrete_diffs: list[str] = field(default_factory=list)
    max_float_err: float = 0.0

    @property
    def discrete_equal(self) -> bool:
        return not self.discrete_diffs


def _rows(
    name: str,
    a: list[list[Any]],
    b: list[list[Any]],
    floats: tuple[int, ...],
    out: Comparison,
) -> None:
    if [r[0] for r in a] != [r[0] for r in b]:
        out.discrete_diffs.append(f"{name}.ids")
        return
    for ra, rb in zip(a, b, strict=True):
        for k, (va, vb) in enumerate(zip(ra, rb, strict=True)):
            if k in floats:
                err = abs(float(va) - float(vb))
                if math.isnan(err):  # NaN on either side: max() would drop it
                    err = math.inf
                out.max_float_err = max(out.max_float_err, err)
            elif va != vb:
                out.discrete_diffs.append(f"{name}[{ra[0]}][{k}]")


def compare_states(a: State, b: State) -> Comparison:
    out = Comparison()
    _rows("planets", a.planets, b.planets, PLANET_FLOATS, out)
    _rows("initial_planets", a.initial_planets, b.initial_planets, PLANET_FLOATS, out)
    _rows("fleets", a.fleets, b.fleets, FLEET_FLOATS, out)
    ca = [(g["planet_ids"], g["path_index"]) for g in a.comets]
    cb = [(g["planet_ids"], g["path_index"]) for g in b.comets]
    for name, va, vb in (
        ("comets", ca, cb),
        ("comet_planet_ids", a.comet_planet_ids, b.comet_planet_ids),
        ("next_fleet_id", a.next_fleet_id, b.next_fleet_id),
        ("step", a.step, b.step),
        ("done", a.done, b.done),
        ("rewards", a.rewards, b.rewards),
    ):
        if va != vb:
            out.discrete_diffs.append(name)
    return out
