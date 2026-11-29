"""Experiment 5-2 (part 2): replay every recorded game in the official engine
and compare Rust with it. Official (kaggle-environments 1.33.0) is the only
ground truth; the Python reference only localizes a divergence.

Per game:
  0. official    `replay_official(seed, actions)` -> states (timed)
  1. transition  Rust `step_many` from every official state with the same
                 actions vs the next official state (discrete fields exact,
                 float error recorded); for a mismatch the Python reference
                 steps the same transition too (does it match official?)
  2. replay      Rust from reset with the same actions; first divergent turn
  3. outcome     final rewards: official vs Rust replay vs Rust generation

Results are appended per game to `compare/<agent>.jsonl` (games already there
are skipped, so an interrupted run resumes) and `summary.json` is rewritten
after every game.

    uv run --group orbit-wars-rust --with kaggle-environments==1.33.0 python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.compare \\
        --workers 6
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.record import (  # noqa: E501
    AGENTS,
    OUT_DIR,
    GameRecord,
    append_jsonl,
    read_games,
    read_jsonl,
)
from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.summary import (  # noqa: E501
    bin_counts,
    transition_fleets,
    write_summary,
)
from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.python.env import Move, Scenario, State, make_scenario

logger = logging.getLogger(__name__)

CHUNK_FLEETS = 200_000  # fleets per Rust step_many call (bounds the JSON size)
MAX_DIFFS = 8  # field names kept per mismatching transition


def _kinds(diffs: list[str]) -> list[str]:
    return sorted({d.split("[")[0] for d in diffs})


def _chunks(states: list[State]) -> list[tuple[int, int]]:
    out, lo, load = [], 0, 0
    for i, s in enumerate(states):
        load += len(s.fleets) + 1
        if load >= CHUNK_FLEETS:
            out.append((lo, i + 1))
            lo, load = i + 1, 0
    if lo < len(states):
        out.append((lo, len(states)))
    return out


def transition_check(
    scenario: Scenario, states: list[State], actions: list[list[list[Move]]]
) -> tuple[list[dict[str, Any]], float, float]:
    """Rust vs official on every transition -> (mismatches, max float err, s)."""
    from simulate.orbit_wars.python import env as ref
    from simulate.orbit_wars.rust import env as rust

    mismatches: list[dict[str, Any]] = []
    max_err = 0.0
    rust_s = 0.0
    loads = transition_fleets([len(s.fleets) for s in states])
    for lo, hi in _chunks(states[:-1]):
        t0 = time.perf_counter()
        outs = rust.step_many(scenario, states[lo:hi], actions[lo:hi])
        rust_s += time.perf_counter() - t0
        for k, out in enumerate(outs):
            t = lo + k
            c = compare_states(out, states[t + 1])
            max_err = max(max_err, c.max_float_err)
            if c.discrete_equal:
                continue
            r = compare_states(ref.step(scenario, states[t], actions[t]), states[t + 1])
            mismatches.append(
                {
                    "t": t,
                    "turn": t + 1,
                    "fleets": loads[t],
                    "kinds": _kinds(c.discrete_diffs),
                    "diffs": c.discrete_diffs[:MAX_DIFFS],
                    "n_diffs": len(c.discrete_diffs),
                    "float_err": c.max_float_err,
                    "ref_match": r.discrete_equal and r.max_float_err == 0.0,
                    "ref_discrete_match": r.discrete_equal,
                }
            )
    return mismatches, max_err, rust_s


def replay_check(
    scenario: Scenario, states: list[State], actions: list[list[list[Move]]]
) -> tuple[bool, int | None, list[str], float, list[int], float]:
    """Rust from reset with the recorded actions -> (initial equal, first
    divergent turn, its kinds, max float err before it, final rewards, s)."""
    from simulate.orbit_wars.rust import env as rust

    t0 = time.perf_counter()
    state = rust.reset(scenario)
    init = compare_states(state, states[0])
    first: int | None = None if init.discrete_equal else 0
    kinds = _kinds(init.discrete_diffs)
    max_err = init.max_float_err
    for t, moves in enumerate(actions):
        state = rust.step(scenario, state, moves)
        if first is not None:
            continue
        c = compare_states(state, states[t + 1])
        if not c.discrete_equal:
            first, kinds = t + 1, _kinds(c.discrete_diffs)
        else:
            max_err = max(max_err, c.max_float_err)
    return (
        init.discrete_equal,
        first,
        kinds,
        max_err,
        list(state.rewards),
        time.perf_counter() - t0,
    )


def compare_game(g: GameRecord) -> dict[str, Any]:
    from simulate.orbit_wars.kaggle.official import replay_official

    scenario = make_scenario(g.seed)
    t0 = time.perf_counter()
    ep = replay_official(g.seed, g.actions)
    official_s = time.perf_counter() - t0
    states, actions = ep.states, ep.actions
    fleets = [len(s.fleets) for s in states]
    loads = transition_fleets(fleets)

    mism, t_err, t_rust_s = transition_check(scenario, states, actions)
    total, bad = bin_counts(loads, [m["t"] for m in mism])
    init_ok, first, r_kinds, r_err, r_rewards, r_rust_s = replay_check(
        scenario, states, actions
    )
    official_rewards = list(states[-1].rewards)
    return {
        "agent": g.agent,
        "seed": g.seed,
        "slot": g.slot,
        "turns": len(g.actions),
        "official_turns": len(actions),
        "official_done": states[-1].done,
        "length_match": len(actions) == len(g.actions) and states[-1].done,
        "initial_match": init_ok,
        "max_fleets": max(fleets),
        "orders_max": max(g.orders_max, default=0),
        "official_replay_s": official_s,
        "rust_transition_s": t_rust_s,
        "rust_replay_s": r_rust_s,
        "rust_generation_s": g.rust_wall_s,
        "transitions": len(actions),
        "t_mismatches": mism,
        "t_max_float_err": t_err,
        "bin_transitions": total,
        "bin_mismatches": bad,
        "replay_first_divergence": first,
        "replay_kinds": r_kinds,
        "replay_max_float_err": r_err,
        "official_rewards": official_rewards,
        "rust_replay_rewards": r_rewards,
        "rust_generation_rewards": g.rust_rewards,
        "outcome_match": official_rewards == r_rewards == g.rust_rewards,
    }


def _worker_init() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", default=",".join(AGENTS))
    parser.add_argument("--seeds", default="", help="comma list: only these games")
    parser.add_argument("--limit", type=int, default=0, help="games per agent (0=all)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # One Rust thread per worker process: the workers are the parallelism.
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    from simulate.orbit_wars.bench import machine_info

    machine = {"machine": machine_info(), "workers": args.workers}
    only = {int(s) for s in args.seeds.split(",") if s}
    todo: list[GameRecord] = []
    for name in args.agents.split(","):
        done = {r["seed"] for r in read_jsonl(args.out / "compare" / f"{name}.jsonl")}
        games = read_games(args.out / "games" / f"{name}.jsonl")
        if args.limit:
            games = games[: args.limit]
        todo += [
            g for g in games if g.seed not in done and (not only or g.seed in only)
        ]
    # Longest games (most moves) first, so the pool does not end on one straggler.
    todo.sort(key=lambda g: -sum(len(m) for t in g.actions for m in t))
    logger.info("%d games to compare with %d workers", len(todo), args.workers)
    t_start = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as ex:
        pending: dict[Future[dict[str, Any]], GameRecord] = {}
        queue = list(todo)
        while queue or pending:
            while queue and len(pending) < args.workers:
                g = queue.pop(0)
                pending[ex.submit(compare_game, g)] = g
                del g
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in finished:
                g = pending.pop(f)
                try:
                    r = f.result()
                except Exception:
                    logger.exception("%s seed %d failed", g.agent, g.seed)
                    append_jsonl(
                        args.out / "failed.jsonl", {"agent": g.agent, "seed": g.seed}
                    )
                    continue
                append_jsonl(args.out / "compare" / f"{g.agent}.jsonl", r)
                write_summary(args.out, machine)
                logger.info(
                    "%s seed %d: fleets max %d, t-mismatch %d/%d, replay div %s, "
                    "outcome %s, official %.1f s (%d left, %.0f s elapsed)",
                    g.agent,
                    g.seed,
                    r["max_fleets"],
                    len(r["t_mismatches"]),
                    r["transitions"],
                    r["replay_first_divergence"],
                    r["outcome_match"],
                    r["official_replay_s"],
                    len(queue) + len(pending),
                    time.perf_counter() - t_start,
                )
    write_summary(args.out, machine)


if __name__ == "__main__":
    main()
