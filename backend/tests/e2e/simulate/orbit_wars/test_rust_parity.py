"""Rust (float64) vs the official engine: comparisons 1-3 must agree bit for bit.

    uv sync --group orbit-wars-rust
    uv run --directory backend --with kaggle-environments==1.33.0 \
        pytest tests/e2e/simulate/orbit_wars -q
"""

from __future__ import annotations

import pytest

pytest.importorskip("kaggle_environments")
pytest.importorskip("orbit_wars_rs")

from simulate.orbit_wars.parity import Env, check_episode, load_env  # noqa: E402

CASES = [(s, p) for s in range(3) for p in ("starter,starter", "random,starter")]


@pytest.fixture(scope="module")
def candidate() -> Env:
    return load_env("rust")


@pytest.mark.parametrize(("seed", "agents"), CASES)
def test_rust_agrees_with_official_bit_for_bit(
    candidate: Env, seed: int, agents: str
) -> None:
    rep = check_episode(candidate, seed, agents.split(","))

    assert rep.t_mismatch_steps == []
    assert rep.t_max_float_err == 0.0
    assert rep.r_first_divergence is None
    assert rep.r_max_float_err == 0.0
    assert rep.o_cand_rewards == rep.o_ref_rewards
