"""Experiment 5-3: aggregate the per-game comparisons by agent and by fleet count.

A transition is binned by its official fleet count: the larger of the live
fleets before and after it (the load the transition had to resolve).

    uv run python -m \\
        pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.summary
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official.record import (  # noqa: E501
    AGENTS,
    OUT_DIR,
    read_jsonl,
)

logger = logging.getLogger(__name__)

# (lowest fleet count, label); a bin runs up to the next bin's lowest - 1.
BINS: tuple[tuple[int, str], ...] = (
    (0, "0-255"),
    (256, "256-1023"),
    (1024, "1024-4095"),
    (4096, "4096-8191"),
    (8192, ">=8192"),
)


def fleet_bin(n: int) -> str:
    if n < 0:
        raise ValueError(f"negative fleet count {n}")
    label = BINS[0][1]
    for lo, name in BINS:
        if n >= lo:
            label = name
    return label


def transition_fleets(fleets_per_state: list[int]) -> list[int]:
    """Fleet counts of states 0..T -> the load of transitions 0..T-1."""
    return [
        max(a, b)
        for a, b in zip(fleets_per_state[:-1], fleets_per_state[1:], strict=True)
    ]


def bin_counts(
    loads: list[int], mismatched: Iterable[int]
) -> tuple[dict[str, int], dict[str, int]]:
    """Per bin: transitions compared and transitions that mismatched (by index)."""
    total = dict.fromkeys((b[1] for b in BINS), 0)
    bad = dict.fromkeys((b[1] for b in BINS), 0)
    for n in loads:
        total[fleet_bin(n)] += 1
    for t in mismatched:
        bad[fleet_bin(loads[t])] += 1
    return total, bad


def summarize_agent(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {"games": 0}
    transitions = sum(r["transitions"] for r in results)
    t_bad = sum(len(r["t_mismatches"]) for r in results)
    firsts = [
        r["replay_first_divergence"]
        for r in results
        if r["replay_first_divergence"] is not None
    ]
    kinds: Counter[str] = Counter()
    ref: Counter[str] = Counter()
    for r in results:
        for m in r["t_mismatches"]:
            kinds.update(m["kinds"])
            ref[
                "reference_matches_official" if m["ref_match"] else "reference_differs"
            ] += 1
    fleets = [r["max_fleets"] for r in results]
    return {
        "games": len(results),
        "max_fleets": max(fleets),
        "max_fleets_mean": statistics.fmean(fleets),
        "diverged_games": len(firsts),
        "transitions": transitions,
        "diverged_transitions": t_bad,
        "diverged_transition_rate": t_bad / max(transitions, 1),
        "outcome_mismatches": sum(not r["outcome_match"] for r in results),
        "length_mismatches": sum(not r["length_match"] for r in results),
        "initial_mismatches": sum(not r["initial_match"] for r in results),
        "first_divergence_median": statistics.median(firsts) if firsts else None,
        "first_divergence_turns": sorted(firsts),
        "mismatch_kinds": dict(kinds),
        "reference_localization": dict(ref),
        "transition_max_float_err": max(r["t_max_float_err"] for r in results),
        "official_replay_s_mean": statistics.fmean(
            r["official_replay_s"] for r in results
        ),
        "official_replay_s_max": max(r["official_replay_s"] for r in results),
        "rust_s_mean": statistics.fmean(
            r["rust_transition_s"] + r["rust_replay_s"] for r in results
        ),
        "orders_max": max(r.get("orders_max", 0) for r in results),
    }


def summarize_bins(results: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    total = dict.fromkeys((b[1] for b in BINS), 0)
    bad = dict.fromkeys((b[1] for b in BINS), 0)
    for r in results:
        for k in total:
            total[k] += r["bin_transitions"].get(k, 0)
            bad[k] += r["bin_mismatches"].get(k, 0)
    return {
        k: {
            "transitions": total[k],
            "diverged": bad[k],
            "rate": bad[k] / total[k] if total[k] else None,
        }
        for k in total
    }


def build_summary(
    by_agent: dict[str, list[dict[str, Any]]], extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    every = [r for rs in by_agent.values() for r in rs]
    return {
        **(extra or {}),
        "agents": {
            name: {"label": AGENTS[name].label, **summarize_agent(rs)}
            for name, rs in by_agent.items()
        },
        "bins": summarize_bins(every),
        "total": summarize_agent(every),
    }


def load_results(out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    by_agent = {}
    for name in AGENTS:
        rows = read_jsonl(out_dir / "compare" / f"{name}.jsonl")
        if rows:
            by_agent[name] = sorted(rows, key=lambda r: r["seed"])
    return by_agent


def write_summary(out_dir: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    summary = build_summary(load_results(out_dir), extra)
    path = out_dir / "summary.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=1))
    tmp.replace(path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from simulate.orbit_wars.bench import machine_info

    s = write_summary(args.out, {"machine": machine_info()})
    for name, a in s["agents"].items():
        logger.info("%s: %s", name, {k: v for k, v in a.items() if k != "label"})
    logger.info("bins: %s", s["bins"])


if __name__ == "__main__":
    main()
