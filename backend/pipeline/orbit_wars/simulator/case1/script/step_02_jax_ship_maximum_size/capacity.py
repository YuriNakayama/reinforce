"""Experiment 2-2: what a larger JAX fleet capacity costs on the GPU.

For each capacity (`--f-max`), JAX float64 plays the benchmark load policy at a
doubling number of games until the device runs out of memory, recording
steps/s, the device's peak memory and overflow turns (same protocol as
`simulate.orbit_wars.bench`, each condition in a fresh process).

    uv run python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_02_jax_ship_maximum_size.capacity
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from simulate.orbit_wars.bench import EPISODE_TURNS, Spec, machine_info, run_condition

logger = logging.getLogger(__name__)

STEP = "step_02_jax_ship_maximum_size"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT: Path = CASE_DIR / "output" / STEP / "capacity.json"
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)


def games_ladder(start: int, stop: int) -> list[int]:
    out, g = [], start
    while g <= stop:
        out.append(g)
        g *= 2
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f-max", default="256,512,1024")
    parser.add_argument("--games-from", type=int, default=1024)
    parser.add_argument("--games-to", type=int, default=1 << 20)
    parser.add_argument("--load", default="standard")
    parser.add_argument("--steps", type=int, default=EPISODE_TURNS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    record: dict[str, Any] = {"machine": machine_info(), "results": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for f_max in (int(x) for x in args.f_max.split(",")):
        for games in games_ladder(args.games_from, args.games_to):
            spec = Spec(
                impl="jax",
                dtype="f64",
                games=games,
                threads=0,
                load=args.load,
                steps=args.steps,
                warmup=args.steps,
                repeats=args.repeats,
                pool_path=str(args.pool),
                f_max=f_max,
            )
            try:
                row: dict[str, Any] = asdict(run_condition(spec))
            except Exception as e:  # out of device memory ends this capacity
                logger.warning("f_max=%d games=%d failed: %r", f_max, games, e)
                record["results"].append({**asdict(spec), "error": repr(e)[:2000]})
                args.out.write_text(json.dumps(record, indent=1))
                break
            record["results"].append(row)
            args.out.write_text(json.dumps(record, indent=1))
            logger.info(
                "f_max=%d games=%d: %.0f steps/s, device peak %s MB, overflow %d",
                f_max,
                games,
                row["steps_per_s"],
                row["device_peak_mb"],
                row["overflow_turns"],
            )


if __name__ == "__main__":
    main()
