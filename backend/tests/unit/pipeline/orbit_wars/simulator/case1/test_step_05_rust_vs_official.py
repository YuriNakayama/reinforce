"""Recording, binning and summary helpers of verification 5 (no official engine)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pipeline.orbit_wars.simulator.case1.script.step_05_rust_vs_official import (
    compare,
    record,
    summary,
)
from simulate.orbit_wars.python.env import State


def _result(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "seed": 0,
        "transitions": 10,
        "t_mismatches": [],
        "replay_first_divergence": None,
        "max_fleets": 5,
        "outcome_match": True,
        "length_match": True,
        "initial_match": True,
        "t_max_float_err": 0.0,
        "official_replay_s": 1.0,
        "rust_transition_s": 0.1,
        "rust_replay_s": 0.2,
        "bin_transitions": {"0-255": 10},
        "bin_mismatches": {"0-255": 0},
        "orders_max": 3,
    }
    base.update(kw)
    return base


# --- record ---------------------------------------------------------------------


def test_moves_from_rows_keeps_what_rust_applies() -> None:
    # Arrange: padding (0), fractional (< 1), NaN and two real rows.
    rows = np.array(
        [
            [3.0, 0.5, 2.9],
            [4.0, 1.25, 0.0],
            [5.0, 1.0, 0.99],
            [6.0, 2.0, np.nan],
            [7.0, -0.1, 1.0],
        ]
    )

    # Act
    moves = record.moves_from_rows(rows)

    # Assert: ships truncated as Rust does, ids and ships are ints.
    assert moves == [[3, 0.5, 2], [7, -0.1, 1]]
    assert all(isinstance(m[0], int) and isinstance(m[2], int) for m in moves)


def test_moves_from_rows_keeps_float64_angle_bits() -> None:
    angle = math.atan2(0.3, -0.7)
    moves = record.moves_from_rows(np.array([[1.0, angle, 5.0]]))
    assert moves[0][1] == angle


def test_moves_from_rows_rejects_fractional_planet_id() -> None:
    with pytest.raises(ValueError, match="from_id"):
        record.moves_from_rows(np.array([[1.5, 0.0, 3.0]]))


def test_clean_moves_drops_empty_launches() -> None:
    assert record.clean_moves([[1, 0.25, 0], [2, 0.5, 7], [3, 1.0, -2]]) == [
        [2, 0.5, 7]
    ]


def test_agent_seed_blocks_are_disjoint() -> None:
    seen: set[int] = set()
    for spec in record.AGENTS.values():
        assert len(spec.seeds) == spec.games
        assert not seen & set(spec.seeds)
        seen |= set(spec.seeds)
    assert max(seen) < 1024


def test_agent_spec_override_and_bounds() -> None:
    assert record.agent_spec("max_self", 8).seeds == [8 * 64 + i for i in range(8)]
    with pytest.raises(ValueError):
        record.agent_spec("starter", 65)


def test_games_jsonl_round_trip_and_truncated_line(tmp_path: Path) -> None:
    # Arrange
    g = record.GameRecord("starter", 3, 0, [[[[1, 0.5, 2]], []]], 1, [1, -1], 0.1)
    path = tmp_path / "games" / "starter.jsonl"

    # Act
    record.write_games(path, [g])
    with path.open("a") as f:
        f.write('{"agent": "starter", "se')  # interrupted append
    back = record.read_games(path)

    # Assert
    assert back == [g]


# --- summary ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "label"),
    [
        (0, "0-255"),
        (255, "0-255"),
        (256, "256-1023"),
        (1023, "256-1023"),
        (1024, "1024-4095"),
        (4095, "1024-4095"),
        (4096, "4096-8191"),
        (8191, "4096-8191"),
        (8192, ">=8192"),
        (21327, ">=8192"),
    ],
)
def test_fleet_bin_edges(n: int, label: str) -> None:
    assert summary.fleet_bin(n) == label


def test_fleet_bin_rejects_negative() -> None:
    with pytest.raises(ValueError):
        summary.fleet_bin(-1)


def test_transition_fleets_takes_the_larger_side() -> None:
    assert summary.transition_fleets([0, 3, 1, 300]) == [3, 3, 300]


def test_bin_counts() -> None:
    total, bad = summary.bin_counts([3, 300, 9000, 9001], [1, 3])
    assert total == {
        "0-255": 1,
        "256-1023": 1,
        "1024-4095": 0,
        "4096-8191": 0,
        ">=8192": 2,
    }
    assert bad["256-1023"] == 1
    assert bad[">=8192"] == 1
    assert sum(bad.values()) == 2


def test_summarize_agent_counts_divergences() -> None:
    # Arrange
    mism = {"t": 4, "kinds": ["fleets"], "ref_match": True}
    results = [
        _result(seed=0),
        _result(
            seed=1,
            max_fleets=40,
            t_mismatches=[mism, {**mism, "kinds": ["planets"], "ref_match": False}],
            replay_first_divergence=5,
            outcome_match=False,
            official_replay_s=3.0,
        ),
        _result(seed=2, replay_first_divergence=9),
    ]

    # Act
    s = summary.summarize_agent(results)

    # Assert
    assert s["games"] == 3
    assert s["max_fleets"] == 40
    assert s["diverged_games"] == 2
    assert s["diverged_transitions"] == 2
    assert s["diverged_transition_rate"] == pytest.approx(2 / 30)
    assert s["outcome_mismatches"] == 1
    assert s["first_divergence_median"] == 7
    assert s["mismatch_kinds"] == {"fleets": 1, "planets": 1}
    assert s["reference_localization"] == {
        "reference_matches_official": 1,
        "reference_differs": 1,
    }
    assert s["official_replay_s_mean"] == pytest.approx(5 / 3)


def test_summarize_agent_without_divergence_has_no_median() -> None:
    s = summary.summarize_agent([_result()])
    assert s["first_divergence_median"] is None
    assert summary.summarize_agent([]) == {"games": 0}


def test_summarize_bins_and_build_summary() -> None:
    # Arrange
    a = _result(bin_transitions={"0-255": 8, ">=8192": 2}, bin_mismatches={">=8192": 1})
    b = _result(bin_transitions={"0-255": 10}, bin_mismatches={})

    # Act
    s = summary.build_summary({"starter": [a], "max_self": [b]}, {"x": 1})

    # Assert
    assert s["x"] == 1
    assert s["bins"]["0-255"] == {"transitions": 18, "diverged": 0, "rate": 0.0}
    assert s["bins"][">=8192"] == {"transitions": 2, "diverged": 1, "rate": 0.5}
    assert s["bins"]["1024-4095"]["rate"] is None
    assert s["agents"]["starter"]["label"] == "starter vs starter"
    assert s["total"]["games"] == 2


def test_write_summary_reads_compare_files(tmp_path: Path) -> None:
    record.append_jsonl(tmp_path / "compare" / "load_low.jsonl", _result(seed=70))
    s = summary.write_summary(tmp_path)
    assert (tmp_path / "summary.json").exists()
    assert s["agents"]["load_low"]["games"] == 1


# --- compare helpers ------------------------------------------------------------------


def _state(fleets: int) -> State:
    return State(
        planets=[],
        initial_planets=[],
        fleets=[[i, 0, 1.0, 1.0, 0.0, 0, 1] for i in range(fleets)],
        next_fleet_id=fleets,
        comets=[],
        comet_planet_ids=[],
        angular_velocity=0.03,
        step=0,
        done=False,
        rewards=[0, 0],
    )


def test_chunks_cover_every_state_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compare, "CHUNK_FLEETS", 10)
    states = [_state(n) for n in (0, 4, 12, 0, 0, 3, 7)]
    chunks = compare._chunks(states)
    flat = [i for lo, hi in chunks for i in range(lo, hi)]
    assert flat == list(range(len(states)))
    assert all(hi > lo for lo, hi in chunks)
