"""Experiment 5-1 check: time the official replay of one 21,327-fleet game.

Step 2's maximizer vs passive evaluation (pool seeds 0-255) peaked at 21,327
live fleets. This replays those 256 games on the Rust batch, takes the game
with the most launch orders (seed 67: the 21,327-fleet game) and compares it
with the official engine in this process alone (one core), recording the
official replay time. The game's moves are saved to
`games/max_passive_peak.jsonl` (verification 6 replays it on the JAX pool).

    uv run --group orbit-wars-rust --with kaggle-environments==1.33.0 python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.time_one
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.compare import (  # noqa: E501
    compare_game,
)
from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.generate import (  # noqa: E501
    _orders_max,
    maximizer_decide,
    play_batch,
)
from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.record import (  # noqa: E501
    OUT_DIR,
    POOL,
    GameRecord,
    write_games,
)
from simulate.orbit_wars.bench_policy import load_pool

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "time_one.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    pool = load_pool(POOL)
    games = play_batch(pool[: args.games], maximizer_decide("passive"), args.threads)
    seed, (actions, steps, rewards) = max(
        enumerate(games), key=lambda x: sum(len(m) for t in x[1][0] for m in t)
    )
    g = GameRecord("max_passive", seed, seed, actions, steps, rewards, 0.0)
    g.orders_max = _orders_max(actions)
    write_games(OUT_DIR / "games" / "max_passive_peak.jsonl", [g])  # for step 06
    os.environ["RAYON_NUM_THREADS"] = "1"
    r = compare_game(g)
    from simulate.orbit_wars.bench import machine_info

    keep = {k: v for k, v in r.items() if k not in ("t_mismatches",)}
    keep["t_mismatch_count"] = len(r["t_mismatches"])
    keep["launch_orders_total"] = sum(len(m) for t in actions for m in t)
    keep["machine"] = machine_info()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(keep, indent=1))
    logger.info(
        "seed %d: fleets max %d, orders/turn max %s, official replay %.1f s, "
        "rust %.1f s, transition mismatches %d, replay divergence %s -> %s",
        seed,
        r["max_fleets"],
        g.orders_max,
        r["official_replay_s"],
        r["rust_transition_s"] + r["rust_replay_s"],
        len(r["t_mismatches"]),
        r["replay_first_divergence"],
        args.out,
    )


if __name__ == "__main__":
    main()
