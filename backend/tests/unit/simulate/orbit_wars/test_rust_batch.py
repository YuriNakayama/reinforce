"""Rust `BatchEnv` vs the reference batch: bit-identical, including auto-reset.

Needs the extension: `uv sync --group orbit-wars-rust` (skipped otherwise).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("orbit_wars_rs")

from simulate.orbit_wars.bench_policy import (  # noqa: E402
    LOAD_LEVELS,
    ReferenceBatch,
    build_pool,
    game_key,
    load_moves,
)
from simulate.orbit_wars.python.env import (  # noqa: E402
    Config,
    Scenario,
    make_scenario,
)
from simulate.orbit_wars.python.env import reset as py_reset  # noqa: E402
from simulate.orbit_wars.python.env import step as py_step  # noqa: E402
from simulate.orbit_wars.rust.env import batch_state, make_batch  # noqa: E402

SHORT = Config(episode_steps=40)
GAMES = 5


@pytest.fixture(scope="module")
def pool() -> list[Scenario]:
    return build_pool(range(3))


@pytest.mark.parametrize("load", sorted(LOAD_LEVELS))
@pytest.mark.parametrize("threads", [1, 3])
def test_step_load_matches_reference_batch(
    pool: list[Scenario], load: str, threads: int
) -> None:
    thr = LOAD_LEVELS[load]
    ref = ReferenceBatch(pool, GAMES, seed=7, config=SHORT)
    rs = make_batch(pool, GAMES, 7, threads=threads, config=SHORT)
    assert rs.num_threads == threads
    for _ in range(3 * SHORT.episode_steps + 5):  # crosses several resets
        d_ref, r_ref = ref.step_load(thr)
        d_rs, r_rs = rs.step_load(thr)
        assert d_rs.tolist() == d_ref
        assert r_rs.tolist() == r_ref
        for i in range(GAMES):
            assert batch_state(rs, i) == ref.states[i]
    assert rs.scenario_index == ref.scenario_index
    assert rs.episode == ref.episode


def test_step_with_actions_matches_reference_step(pool: list[Scenario]) -> None:
    rs = make_batch(pool, 3, 0, threads=2)
    max_moves = 48
    for t in range(60):
        states = [batch_state(rs, i) for i in range(3)]
        scen = [pool[k] for k in rs.scenario_index]
        moves = [
            load_moves(s, 1000 + i + t, LOAD_LEVELS["high"])
            for i, s in enumerate(states)
        ]
        arr = np.zeros((3, 2, max_moves, 3))
        for i, per_player in enumerate(moves):
            for p, ms in enumerate(per_player):
                if ms:
                    arr[i, p, : len(ms)] = ms
        rs.step(arr)
        for i in range(3):
            assert batch_state(rs, i) == py_step(scen[i], states[i], moves[i])


@pytest.mark.parametrize("threads", [1, 0])
def test_full_length_episodes_match_reference(
    pool: list[Scenario], threads: int
) -> None:
    """Default 500-step games: comets, early ends, resets out of step; seed wraps."""
    seed = 2**32 - 2  # seed + slot overflows u32
    games, thr = 4, LOAD_LEVELS["high"]
    ref = ReferenceBatch(pool, games, seed=seed)
    rs = make_batch(pool, games, seed, threads=threads)
    saw_comet = False
    for _ in range(1100):
        d_ref, r_ref = ref.step_load(thr)
        d_rs, r_rs = rs.step_load(thr)
        assert d_rs.tolist() == d_ref
        assert r_rs.tolist() == r_ref
        for i in range(games):
            assert batch_state(rs, i) == ref.states[i]
        saw_comet |= any(s.comets for s in ref.states)
    assert saw_comet
    assert min(ref.episode) >= 2
    t = ref.totals
    assert rs.stats() == (t.turns, t.episodes, t.fleet_sum, t.fleet_max)
    rs.reset_stats()
    assert rs.stats() == (0, 0, 0, 0)


def test_step_rejects_bad_arrays(pool: list[Scenario]) -> None:
    rs = make_batch(pool, 2, 0)
    with pytest.raises(ValueError, match="actions must be"):
        rs.step(np.zeros((3, 2, 4, 3)))
    with pytest.raises(ValueError, match="C-contiguous"):
        rs.step(np.asfortranarray(np.zeros((2, 2, 4, 3))))
    with pytest.raises(ValueError, match="C-contiguous"):
        rs.step(np.zeros((2, 2, 8, 3))[:, :, ::2])
    with pytest.raises(TypeError):
        rs.step(np.zeros((2, 2, 4, 3), np.float32))


def test_rejects_bad_pools(pool: list[Scenario]) -> None:
    with pytest.raises(ValueError, match="empty"):
        make_batch([], 1, 0)
    with pytest.raises(ValueError, match="game"):
        make_batch(pool, 0, 0)
    with pytest.raises(ValueError, match="num_agents"):
        make_batch([pool[0], make_scenario(1, num_agents=4)], 1, 0)
    with pytest.raises(OverflowError):
        make_batch(pool, 1, 2**32)


@pytest.mark.parametrize("threshold", [0, 65536])
def test_threshold_extremes_match_reference(
    pool: list[Scenario], threshold: int
) -> None:
    ref = ReferenceBatch(pool, 2, seed=1, config=SHORT)
    rs = make_batch(pool, 2, 1, config=SHORT)
    for _ in range(50):
        ref.step_load(threshold)
        rs.step_load(threshold)
        assert [batch_state(rs, i) for i in range(2)] == ref.states
    assert (ref.totals.fleet_sum == 0) == (threshold == 0)


def test_episode_fleet_max_matches_reference(pool: list[Scenario]) -> None:
    """Per-episode peak fleets (after each turn, before the reset), one entry per
    finished episode in end order, equal a reference loop with the same resets."""
    thr = LOAD_LEVELS["high"]
    rs = make_batch(pool, GAMES, 5, config=SHORT)
    idx = [i % len(pool) for i in range(GAMES)]
    states = [py_reset(pool[k]) for k in idx]
    episode, cursor, peak = [0] * GAMES, GAMES, [0] * GAMES
    expected: list[int] = []
    for _ in range(3 * SHORT.episode_steps + 5):
        rs.step_load(thr)
        states = [
            py_step(
                pool[idx[i]], s, load_moves(s, game_key(5, i, episode[i]), thr), SHORT
            )
            for i, s in enumerate(states)
        ]
        for i, s in enumerate(states):
            peak[i] = max(peak[i], len(s.fleets))
            if s.done:
                expected.append(peak[i])
                peak[i] = 0
                idx[i], cursor = cursor % len(pool), cursor + 1
                states[i] = py_reset(pool[idx[i]])
                episode[i] += 1
    assert len(expected) > GAMES
    assert rs.take_episode_fleet_max().tolist() == expected
    assert rs.take_episode_fleet_max().tolist() == []
