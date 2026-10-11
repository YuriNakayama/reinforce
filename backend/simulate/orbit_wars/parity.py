"""Behaviour comparison of a candidate simulator against the official engine.

Golden data: official episodes (the Python reference is bit-identical to them,
see tests/e2e/simulate/orbit_wars/test_reference_parity.py).

  1. transition  every recorded state_t + actions_t -> compare state_{t+1}
  2. replay      start from the scenario, feed the recorded actions, compare
                 every turn; report the first discrete divergence
  3. outcome     the same deterministic policies play on the reference and on
                 the candidate independently; compare winners and scores

Usage (needs the official engine for golden data):
    uv run --directory backend --with kaggle-environments==1.33.0 \
        python -m simulate.orbit_wars.parity --impl jax --dtype f64 --seeds 0:100
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from simulate.orbit_wars.compare import compare_states
from simulate.orbit_wars.kaggle.official import run_official
from simulate.orbit_wars.python.reference import (
    CENTER,
    ROTATION_RADIUS_LIMIT,
    Move,
    Scenario,
    State,
    make_scenario,
    reset,
)
from simulate.orbit_wars.python.reference import step as ref_step

logger = logging.getLogger(__name__)

Policy = Callable[[State, int], list[Move]]


class Candidate(Protocol):
    """A simulator under test. States are converted to/from the reference form."""

    def transitions(
        self, scenario: Scenario, states: list[State], actions: list[list[list[Move]]]
    ) -> list[State]: ...

    def step(
        self, scenario: Scenario, state: State, actions: list[list[Move]]
    ) -> State: ...


class JaxCandidate:
    def __init__(self, dtype: str) -> None:
        import jax

        if dtype == "f64":
            jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
        import jax.numpy as jnp

        from simulate.orbit_wars.jax import env as jax_env

        self.J = jax_env
        self.jax = jax
        self.dtype = jnp.float64 if dtype == "f64" else jnp.float32
        self._one = jax_env.make_step(dtype=self.dtype)
        self._many = jax.jit(
            jax.vmap(
                lambda sc, st, ac: jax_env.step(sc, st, ac, dtype=self.dtype),
                in_axes=(None, 0, 0),
            )
        )

    def transitions(
        self, scenario: Scenario, states: list[State], actions: list[list[list[Move]]]
    ) -> list[State]:
        J, jax = self.J, self.jax
        sc = J.scenario_to_jax(scenario, self.dtype)
        st = [J.state_to_jax(scenario, s, self.dtype) for s in states]
        ac = [J.actions_to_jax(a, self.dtype) for a in actions]
        stack = jax.tree.map(lambda *xs: jax.numpy.stack(xs), *st)
        acts = jax.tree.map(lambda *xs: jax.numpy.stack(xs), *ac)
        out = self._many(sc, stack, acts)
        return [
            J.state_from_jax(scenario, jax.tree.map(lambda x, i=i: x[i], out))
            for i in range(len(states))
        ]

    def step(
        self, scenario: Scenario, state: State, actions: list[list[Move]]
    ) -> State:
        J = self.J
        out = self._one(
            J.scenario_to_jax(scenario, self.dtype),
            J.state_to_jax(scenario, state, self.dtype),
            J.actions_to_jax(actions, self.dtype),
        )
        result: State = J.state_from_jax(scenario, out)
        return result


# --- deterministic policies for the outcome check (official agent logic) -----


def starter_policy(state: State, player: int) -> list[Move]:
    """The official `starter` agent on a reference State."""
    moves: list[Move] = []
    static_targets = []
    for p in state.planets:
        orbital_r = math.sqrt((p[2] - CENTER) ** 2 + (p[3] - CENTER) ** 2)
        if orbital_r + p[4] >= ROTATION_RADIUS_LIMIT and p[1] != player:
            static_targets.append(p)
    for mp in (p for p in state.planets if p[1] == player):
        if mp[5] <= 0:
            continue
        closest = min(
            static_targets,
            key=lambda t: math.sqrt((mp[2] - t[2]) ** 2 + (mp[3] - t[3]) ** 2),
            default=None,
        )
        if closest is not None:
            angle = math.atan2(closest[3] - mp[3], closest[2] - mp[2])
            ships = mp[5] // 2
            if ships >= 20:
                moves.append([mp[0], angle, ships])
    return moves


def seeded_random_policy(seed: int) -> Policy:
    """The official `random` agent with its own RNG (reproducible)."""
    rng = random.Random(seed)

    def policy(state: State, player: int) -> list[Move]:
        moves: list[Move] = []
        for p in state.planets:
            if p[1] == player and p[5] > 0:
                angle = rng.uniform(0, 2 * math.pi)
                ships = p[5] // 2
                if ships >= 20:
                    moves.append([p[0], angle, ships])
        return moves

    return policy


# --- checks --------------------------------------------------------------------


@dataclass
class EpisodeReport:
    seed: int
    agents: list[str]
    transitions: int
    t_mismatch_steps: list[int] = field(default_factory=list)
    t_mismatch_kinds: dict[str, int] = field(default_factory=dict)
    t_max_float_err: float = 0.0
    r_first_divergence: int | None = None
    r_max_float_err: float = 0.0
    o_ref_rewards: list[int] = field(default_factory=list)
    o_cand_rewards: list[int] = field(default_factory=list)
    o_ref_steps: int = 0
    o_cand_steps: int = 0


def _scores(state: State) -> list[int]:
    out = [0] * len(state.rewards)
    for p in state.planets:
        if p[1] >= 0:
            out[p[1]] += p[5]
    for f in state.fleets:
        out[f[1]] += f[6]
    return out


def check_episode(cand: Candidate, seed: int, agents: list[str]) -> EpisodeReport:
    ep = run_official(seed, agents)
    scenario = make_scenario(seed)
    rep = EpisodeReport(seed=seed, agents=agents, transitions=len(ep.actions))

    # 1. transition
    kinds: Counter[str] = Counter()
    outs = cand.transitions(scenario, ep.states[:-1], ep.actions)
    for t, out in enumerate(outs):
        c = compare_states(out, ep.states[t + 1])
        rep.t_max_float_err = max(rep.t_max_float_err, c.max_float_err)
        if not c.discrete_equal:
            rep.t_mismatch_steps.append(t + 1)
            kinds.update({d.split("[")[0] for d in c.discrete_diffs})
    rep.t_mismatch_kinds = dict(kinds)

    # 2. replay
    state = reset(scenario)
    for t, moves in enumerate(ep.actions):
        state = cand.step(scenario, state, moves)
        c = compare_states(state, ep.states[t + 1])
        if not c.discrete_equal:
            rep.r_first_divergence = t + 1
            break
        rep.r_max_float_err = max(rep.r_max_float_err, c.max_float_err)

    # 3. outcome: same policies on reference and candidate, independently
    def policies() -> list[Policy]:
        return [
            starter_policy if a == "starter" else seeded_random_policy(seed * 10 + i)
            for i, a in enumerate(agents)
        ]

    for which, stepper in (("ref", None), ("cand", cand)):
        pols = policies()
        state = reset(scenario)
        while not state.done:
            moves = [pol(state, i) for i, pol in enumerate(pols)]
            state = (
                ref_step(scenario, state, moves)
                if stepper is None
                else stepper.step(scenario, state, moves)
            )
        if which == "ref":
            rep.o_ref_rewards, rep.o_ref_steps = state.rewards, state.step
        else:
            rep.o_cand_rewards, rep.o_cand_steps = state.rewards, state.step
    return rep


def summarize(reports: list[EpisodeReport]) -> dict[str, Any]:
    transitions = sum(r.transitions for r in reports)
    t_bad = sum(len(r.t_mismatch_steps) for r in reports)
    kinds: Counter[str] = Counter()
    for r in reports:
        kinds.update(r.t_mismatch_kinds)
    diverged = [r.r_first_divergence for r in reports if r.r_first_divergence]
    same_winner = sum(r.o_ref_rewards == r.o_cand_rewards for r in reports)
    return {
        "episodes": len(reports),
        "transitions": transitions,
        "transition_mismatches": t_bad,
        "transition_mismatch_rate": t_bad / max(transitions, 1),
        "transition_mismatch_kinds": dict(kinds),
        "transition_max_float_err": max(
            (r.t_max_float_err for r in reports), default=0
        ),
        "replay_diverged_episodes": len(diverged),
        "replay_first_divergence_steps": sorted(diverged),
        "replay_max_float_err_before_divergence": max(
            (r.r_max_float_err for r in reports), default=0
        ),
        "outcome_same_rewards": same_winner,
        "outcome_same_rewards_rate": same_winner / max(len(reports), 1),
    }


def _seeds(spec: str) -> list[int]:
    lo, _, hi = spec.partition(":")
    return list(range(int(lo), int(hi))) if hi else [int(lo)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=["jax"], default="jax")
    parser.add_argument("--dtype", choices=["f64", "f32"], default="f64")
    parser.add_argument("--seeds", default="0:10", help="a:b (half-open) or one seed")
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["starter,starter", "random,random", "random,starter"],
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cand = JaxCandidate(args.dtype)
    reports = []
    start = time.perf_counter()
    for seed in _seeds(args.seeds):
        for pair in args.agents:
            rep = check_episode(cand, seed, pair.split(","))
            reports.append(rep)
            logger.info(
                "seed=%d %s transition_mismatch=%d replay_div=%s outcome_same=%s",
                seed,
                pair,
                len(rep.t_mismatch_steps),
                rep.r_first_divergence,
                rep.o_ref_rewards == rep.o_cand_rewards,
            )
    summary = {
        "impl": args.impl,
        "dtype": args.dtype,
        "seeds": args.seeds,
        "wall_s": time.perf_counter() - start,
        **summarize(reports),
    }
    logger.info(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"summary": summary, "episodes": [asdict(r) for r in reports]})
        )


if __name__ == "__main__":
    main()
