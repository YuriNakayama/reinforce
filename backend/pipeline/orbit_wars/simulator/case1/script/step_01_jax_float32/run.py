"""Verification 1: does JAX in float32 keep outcomes and game progress identical
to the official engine?

Runs the three parity comparisons (transition / replay / outcome) of
`simulate.orbit_wars.parity` on seeds 0-99 x 3 agent pairs for JAX f64, JAX f32
and Rust f64 (the f64 runs separate precision effects from bugs), and writes
one JSON per condition to `output/step_01_jax_float32/`.

    uv sync --group orbit-wars-rust   # Rust extension (needs cargo on PATH)
    uv run --with kaggle-environments==1.33.0 \
        python -m pipeline.orbit_wars.simulator.case1.script.step_01_jax_float32.run
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

STEP = "step_01_jax_float32"
OUT_DIR: Path = Path(__file__).resolve().parents[2] / "output" / STEP
SEEDS = "0:100"
CONDITIONS: tuple[tuple[str, str], ...] = (
    ("jax", "f64"),
    ("jax", "f32"),
    ("rust", "f64"),
)


def commands(out_dir: Path = OUT_DIR, seeds: str = SEEDS) -> list[list[str]]:
    """One parity CLI invocation per condition, as argument lists."""
    lo, _, hi = seeds.partition(":")
    tag = f"seeds{lo}-{int(hi) - 1}" if hi else f"seed{lo}"
    return [
        [
            sys.executable,
            "-m",
            "simulate.orbit_wars.parity",
            "--impl",
            impl,
            "--dtype",
            dtype,
            "--seeds",
            seeds,
            "--out",
            str(out_dir / f"{impl}_{dtype}_{tag}.json"),
        ]
        for impl, dtype in CONDITIONS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=SEEDS, help="a:b (half-open)")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dry-run", action="store_true", help="only print commands")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for cmd in commands(args.out_dir, args.seeds):
        logger.info(" ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
