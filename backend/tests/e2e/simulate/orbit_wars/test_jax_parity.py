"""JAX (float64, CPU) vs the official engine: comparisons 1-3 must all agree.

    uv run --directory backend --with kaggle-environments==1.33.0 \
        pytest tests/e2e/simulate/orbit_wars -q
"""

from __future__ import annotations

import pytest

pytest.importorskip("kaggle_environments")

from simulate.orbit_wars.parity import JaxCandidate, check_episode  # noqa: E402

CASES = [(s, p) for s in range(3) for p in ("starter,starter", "random,starter")]


@pytest.fixture(scope="module")
def candidate() -> JaxCandidate:
    return JaxCandidate("f64")


@pytest.mark.parametrize(("seed", "agents"), CASES)
def test_jax_float64_agrees_with_official(
    candidate: JaxCandidate, seed: int, agents: str
) -> None:
    rep = check_episode(candidate, seed, agents.split(","))

    assert rep.t_mismatch_steps == []
    assert rep.r_first_divergence is None
    assert rep.o_cand_rewards == rep.o_ref_rewards
    assert rep.t_max_float_err < 1e-9
