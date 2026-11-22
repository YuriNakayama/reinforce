"""Verification 3: where does throughput stop growing with parallelism?

  rust  experiment 3-1: Rust on the pod CPU, threads x games (benchmark load
        policy, standard load); also records the CPU's physical core count.
  jax   experiment 3-2: JAX float64 on the GPU with the fleet capacity chosen in
        verification 2, at a doubling number of games until out of memory.

Same protocol as `simulate.orbit_wars.bench` (warm-up, 5 timed full-episode runs,
median; each condition in a fresh process).

    uv sync --group orbit-wars-rust
    M=pipeline.orbit_wars.simulator.case1.script.step_03_parallel_setting.run
    uv run python -m $M rust
    uv run python -m $M jax --f-max <verification 2>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from simulate.orbit_wars.bench import EPISODE_TURNS, Spec, machine_info, run_condition

logger = logging.getLogger(__name__)

STEP = "step_03_parallel_setting"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT_DIR: Path = CASE_DIR / "output" / STEP
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)


def physical_cores() -> int | None:
    """Physical cores from `lscpu` (Linux pods); None when unavailable."""
    try:
        out = subprocess.run(
            ["lscpu", "--parse=CORE,SOCKET"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    cores = {ln for ln in out.splitlines() if ln and not ln.startswith("#")}
    return len(cores) or None


def thread_ladder(n_cpu: int) -> list[int]:
    """1, 2, 4, ... below the logical CPU count, then the count itself."""
    out, t = [], 1
    while t < n_cpu:
        out.append(t)
        t *= 2
    return [*out, n_cpu]


def _spec(args: argparse.Namespace, impl: str, games: int, threads: int) -> Spec:
    return Spec(
        impl=impl,
        dtype="f64",
        games=games,
        threads=threads,
        load=args.load,
        steps=args.steps,
        warmup=args.steps,
        repeats=args.repeats,
        pool_path=str(args.pool),
        f_max=args.f_max,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("impl", choices=("rust", "jax"))
    parser.add_argument("--games", default="1024,8192,32768", help="rust only")
    parser.add_argument("--threads", default="", help="rust; default 1,2,4..all")
    parser.add_argument("--games-from", type=int, default=1024, help="jax only")
    parser.add_argument("--games-to", type=int, default=1 << 20, help="jax only")
    parser.add_argument("--f-max", type=int, default=256, help="jax fleet capacity")
    parser.add_argument("--load", default="standard")
    parser.add_argument("--steps", type=int, default=EPISODE_TURNS)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    out: Path = args.out or OUT_DIR / f"{args.impl}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    n_cpu = os.cpu_count() or 1
    record: dict[str, Any] = {
        "machine": {**machine_info(), "physical_cores": physical_cores()},
        "results": [],
    }
    if args.impl == "rust":
        threads = (
            [int(t) for t in args.threads.split(",")]
            if args.threads
            else thread_ladder(n_cpu)
        )
        specs = [
            _spec(args, "rust", int(g), t)
            for g in args.games.split(",")
            for t in threads
        ]
    else:
        specs, g = [], args.games_from
        while g <= args.games_to:
            specs.append(_spec(args, "jax", g, 0))
            g *= 2
    for spec in specs:
        try:
            row: dict[str, Any] = asdict(run_condition(spec))
        except Exception as e:  # jax: out of device memory ends the ladder
            logger.warning("games=%d failed: %r", spec.games, e)
            record["results"].append({**asdict(spec), "error": repr(e)[:2000]})
            out.write_text(json.dumps(record, indent=1))
            if spec.impl == "jax":
                break
            continue
        record["results"].append(row)
        out.write_text(json.dumps(record, indent=1))
        logger.info(
            "%s games=%d threads=%d: %.0f steps/s (rss %.0f MB, device %s MB)",
            spec.impl,
            spec.games,
            row["threads"],
            row["steps_per_s"],
            row["peak_rss_mb"],
            row["device_peak_mb"],
        )


if __name__ == "__main__":
    main()
