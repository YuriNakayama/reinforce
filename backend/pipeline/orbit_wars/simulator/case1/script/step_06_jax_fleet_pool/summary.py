"""Experiment 6-3 summary: one row per configuration from the `ppo_*.json` files.

    uv run python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_06_jax_fleet_pool.summary
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STEP = "step_06_jax_fleet_pool"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT_DIR: Path = CASE_DIR / "output" / STEP
TURNS_PER_GAME = 498  # mean episode length of the speed study (step 03 / 04)


def row(d: dict[str, Any], name: str) -> dict[str, Any]:
    m = d["median"]
    it = d["iteration_s"]
    out: dict[str, Any] = {
        "name": name,
        "impl": d["impl"],
        "games": d["games"],
        "chunk": d.get("chunk"),
        "pool_frac": d.get("pool_frac"),
        "host_rollout": d.get("host_rollout"),
        "iteration_s": it,
        "env_s": m.get("env_s", 0.0),
        "rerun_s": m.get("rerun_s", 0.0),
        "policy_s": m.get("policy_s", 0.0),
        "xfer_s": m.get("xfer_s", 0.0),
        "update_s": m.get("update_s", 0.0),
        "rollout_s": m.get("rollout_s", 0.0),
        "games_per_hour": d["games"] * d["rollout"] * 3600 / it / TURNS_PER_GAME,
        "peak_memory_mb": d.get("peak_memory_mb"),
        "rollout_peak_memory_mb": d.get("rollout_peak_memory_mb"),
        "compile_s": d.get("compile_s"),
        "base_capacity": d.get("base_capacity"),
        "max_capacity": d.get("max_capacity"),
        "chunks": d.get("chunks"),
        "overflowed_chunks": d.get("overflowed_chunks"),
        "fleets_max": max(d.get("fleets_per_turn") or [0]),
        "fleets_min": min(d.get("fleets_per_turn") or [0]),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = []
    for f in sorted(args.dir.glob("ppo_*.json")):
        rows.append(row(json.loads(f.read_text()), f.stem.removeprefix("ppo_")))
    rows.sort(
        key=lambda r: (r["games"], r["impl"], r["chunk"] or 0, -(r["pool_frac"] or 0))
    )
    (args.dir / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        logger.info(
            "%-26s %6.2f s  env %.2f rerun %.2f pol %.2f xfer %.2f upd %.2f  "
            "mem %s / rollout %s MB  ovf %s/%s",
            r["name"],
            r["iteration_s"],
            r["env_s"],
            r["rerun_s"],
            r["policy_s"],
            r["xfer_s"],
            r["update_s"],
            round(r["peak_memory_mb"] or 0),
            round(r["rollout_peak_memory_mb"] or 0),
            r["overflowed_chunks"],
            r["chunks"],
        )


if __name__ == "__main__":
    main()
