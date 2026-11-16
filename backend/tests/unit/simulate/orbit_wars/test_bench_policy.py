"""Benchmark load policy and the reference batch (reset order, determinism)."""

from __future__ import annotations

from pathlib import Path

import pytest

from simulate.orbit_wars.bench_policy import (
    LOAD_LEVELS,
    ReferenceBatch,
    build_pool,
    load_moves,
    load_pool,
    mix32,
    save_pool,
)
from simulate.orbit_wars.python.env import Config, make_scenario, reset

SHORT = Config(episode_steps=30)


def test_mix32_matches_the_rust_test_vector() -> None:
    assert mix32(0) == 0
    assert mix32(1) == 0x688990C0
    assert mix32(2**32 + 1) == mix32(1)  # inputs wrap mod 2**32


def test_load_moves_launch_half_from_own_planets_only() -> None:
    state = reset(make_scenario(0))
    owners = {p[0]: (p[1], p[5]) for p in state.planets}
    moves = load_moves(state, key=1, threshold=65536)  # always launch
    assert moves[0] and moves[1]
    for player, ms in enumerate(moves):
        ids = [m[0] for m in ms]
        assert ids == sorted(ids)
        for pid, _, ships in ms:
            owner, garrison = owners[pid]
            assert owner == player
            assert ships == garrison // 2
    assert load_moves(state, key=1, threshold=0) == [[], []]


def test_load_moves_is_deterministic_in_the_key() -> None:
    state = reset(make_scenario(1))
    thr = LOAD_LEVELS["high"]
    assert load_moves(state, 5, thr) == load_moves(state, 5, thr)


def test_reference_batch_resets_finished_slots_in_slot_order() -> None:
    pool = build_pool(range(3))
    b = ReferenceBatch(pool, num_games=4, seed=0, config=SHORT)
    assert b.scenario_index == [0, 1, 2, 0]
    for _ in range(SHORT.episode_steps - 2):
        done, rewards = b.step_load(LOAD_LEVELS["standard"])
        assert not any(done)
    done, rewards = b.step_load(LOAD_LEVELS["standard"])
    assert all(done)  # same length episodes end together
    assert all(sum(abs(r) for r in rw) == 2 for rw in rewards)
    # cursor starts at 4: slots 0..3 take scenarios 4 % 3, 5 % 3, 6 % 3, 7 % 3
    assert b.scenario_index == [1, 2, 0, 1]
    assert b.episode == [1, 1, 1, 1]
    assert all(s.step == 0 for s in b.states)


def test_reference_batch_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="scenario"):
        ReferenceBatch([], 1, 0)
    pool = [make_scenario(0)]
    for seed in (-1, 2**32):
        with pytest.raises(ValueError, match="seed"):
            ReferenceBatch(pool, 1, seed)
    with pytest.raises(ValueError, match="num_agents"):
        ReferenceBatch([make_scenario(0), make_scenario(1, num_agents=4)], 1, 0)


def test_slot_offset_plays_the_same_games_as_those_global_slots() -> None:
    pool = build_pool(range(3))
    whole = ReferenceBatch(pool, 5, seed=3, config=SHORT)
    part = ReferenceBatch(pool, 2, seed=3, config=SHORT, slot_offset=2)
    for _ in range(SHORT.episode_steps - 2):  # first episode only
        whole.step_load(LOAD_LEVELS["high"])
        part.step_load(LOAD_LEVELS["high"])
    assert part.states == whole.states[2:4]


def test_totals_count_before_reset() -> None:
    pool = build_pool(range(2))
    b = ReferenceBatch(pool, 2, seed=0, config=SHORT)
    for _ in range(SHORT.episode_steps - 1):
        b.step_load(LOAD_LEVELS["high"])
    t = b.totals
    assert t.turns == 2 * (SHORT.episode_steps - 1)
    assert t.episodes == 2
    assert t.fleet_max >= 1
    assert 0 < t.fleet_sum <= t.turns * t.fleet_max


def test_pool_round_trips_through_json(tmp_path: Path) -> None:
    pool = build_pool([0, 1])
    path = tmp_path / "pool.json"
    save_pool(path, pool)
    assert load_pool(path) == pool
