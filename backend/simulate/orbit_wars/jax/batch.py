"""Batched play on the JAX port: the benchmark load policy and automatic reset
from a scenario pool, all inside one `jit` (and `lax.scan` over turns).

Mirrors `simulate.orbit_wars.bench_policy` (policy, keys, reset order) so a
batch here replays `ReferenceBatch` exactly in float64.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from simulate.orbit_wars.jax.env import (
    DTYPES,
    F_MAX,
    M_MAX,
    N_PLAYERS,
    P_MAX,
    JaxActions,
    JaxScenario,
    JaxState,
    array_step,
    scenario_to_jax,
    state_from_jax,
    state_to_jax,
)
from simulate.orbit_wars.python.env import Config, Scenario, State, reset

Array = jax.Array


def _u32(x: int) -> Array:
    return jnp.asarray(x, jnp.uint32)


def mix32(x: Array) -> Array:
    """`bench_policy.mix32` on uint32 arrays (multiplication wraps mod 2**32)."""
    x = x.astype(jnp.uint32)
    x = x ^ (x >> 16)
    x = x * _u32(0x7FEB352D)
    x = x ^ (x >> 15)
    x = x * _u32(0x846CA68B)
    return x ^ (x >> 16)


def game_key(seed: Array, slot: Array, episode: Array) -> Array:
    return mix32(mix32(seed + slot.astype(jnp.uint32)) + episode.astype(jnp.uint32))


def load_actions(s: JaxState, key: Array, threshold: Array, dtype: Any) -> JaxActions:
    """`bench_policy.load_moves` for one game (slot == planet id, so id order)."""
    exists = s.p_exists
    n = exists.sum()
    rank = jnp.cumsum(exists) - 1
    slot = jnp.arange(P_MAX)
    owner = jnp.maximum(s.p_owner, 0).astype(jnp.uint32)
    inner = mix32(slot.astype(jnp.uint32) * _u32(2) + owner)
    h = mix32(key + mix32(s.step.astype(jnp.uint32) + inner))
    half = s.p_ships // 2
    launch = (
        exists
        & (s.p_owner >= 0)
        & (half > 0)
        & (n >= 2)
        & ((h & _u32(0xFFFF)) < threshold.astype(jnp.uint32))
    )
    k = ((h >> 16) % jnp.maximum(n - 1, 1).astype(jnp.uint32)).astype(jnp.int32)
    target_rank = jnp.where(k < rank, k, k + 1)
    # (P, P): slot j is the target of slot i
    is_target = exists[None, :] & (rank[None, :] == target_rank[:, None])
    t = jnp.argmax(is_target, axis=1)
    angle = jnp.arctan2(s.p_y[t] - s.p_y, s.p_x[t] - s.p_x)
    pad = M_MAX - P_MAX
    players = jnp.arange(N_PLAYERS)[:, None]
    valid = launch[None, :] & (s.p_owner[None, :] == players)
    return JaxActions(
        valid=jnp.pad(valid, ((0, 0), (0, pad))),
        from_id=jnp.pad(
            jnp.broadcast_to(slot, (N_PLAYERS, P_MAX)), ((0, 0), (0, pad))
        ).astype(jnp.int32),
        angle=jnp.pad(
            jnp.broadcast_to(angle, (N_PLAYERS, P_MAX)), ((0, 0), (0, pad))
        ).astype(dtype),
        ships=jnp.pad(
            jnp.broadcast_to(half, (N_PLAYERS, P_MAX)), ((0, 0), (0, pad))
        ).astype(jnp.int32),
    )


class Pool(NamedTuple):
    scenarios: JaxScenario  # stacked (K, ...)
    initial: JaxState  # reset state of each scenario, stacked (K, ...)


class Carry(NamedTuple):
    states: JaxState  # (B, ...)
    scenario_index: Array  # (B,) int32
    episode: Array  # (B,) uint32
    cursor: Array  # () int32, kept mod pool size
    seed: Array  # () uint32


class Stats(NamedTuple):
    done: Array  # (B,) bool, episode ended this turn
    rewards: Array  # (B, players), zero where not done
    fleets: Array  # (B,) live fleets after the turn (before reset)
    overflow: Array  # (B,) bool, a launch found no free fleet slot


def _stack(xs: Sequence[Any]) -> Any:
    return jax.tree.map(lambda *a: jnp.stack(a), *xs)


def enable(dtype: str) -> Any:
    if dtype == "f64":
        jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    return DTYPES[dtype]


def make_pool(
    scenarios: Sequence[Scenario], dtype: str = "f64", *, f_max: int = F_MAX
) -> Pool:
    """Stacked scenarios and reset states; `f_max` sets the fleet capacity."""
    jd = enable(dtype)
    return Pool(
        scenarios=_stack([scenario_to_jax(sc, jd) for sc in scenarios]),
        initial=_stack(
            [state_to_jax(sc, reset(sc), jd, f_max=f_max) for sc in scenarios]
        ),
    )


def init_carry(pool: Pool, num_games: int, seed: int) -> Carry:
    k = pool.initial.step.shape[0]
    idx = jnp.arange(num_games, dtype=jnp.int32) % k
    return Carry(
        states=jax.tree.map(lambda x: x[idx], pool.initial),
        scenario_index=idx,
        episode=jnp.zeros(num_games, jnp.uint32),
        cursor=jnp.asarray(num_games % k, jnp.int32),
        seed=_u32(seed),
    )


def batch_step(
    pool: Pool, c: Carry, threshold: Array, config: Config, dtype: Any
) -> tuple[Carry, Stats]:
    """One turn of every game, then reset the finished ones (ascending slot order)."""
    b = c.scenario_index.shape[0]
    k = pool.initial.step.shape[0]
    sc = jax.tree.map(lambda x: x[c.scenario_index], pool.scenarios)
    keys = game_key(c.seed, jnp.arange(b), c.episode)
    acts = jax.vmap(lambda s, key: load_actions(s, key, threshold, dtype))(
        c.states, keys
    )
    nxt = jax.vmap(lambda a, s, x: array_step(a, s, x, config, dtype))(
        sc, c.states, acts
    )
    done = nxt.done
    order = jnp.cumsum(done.astype(jnp.int32)) - 1
    new_idx = (c.cursor + order) % k
    init = jax.tree.map(lambda x: x[new_idx], pool.initial)

    def pick(a: Array, b_: Array) -> Array:
        return jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b_)

    stats = Stats(
        done=done,
        rewards=jnp.where(done[:, None], nxt.rewards, 0),
        fleets=nxt.f_exists.sum(axis=1),
        overflow=nxt.overflow,
    )
    carry = Carry(
        states=jax.tree.map(pick, init, nxt),
        scenario_index=jnp.where(done, new_idx, c.scenario_index),
        episode=c.episode + done.astype(jnp.uint32),
        cursor=(c.cursor + done.sum().astype(jnp.int32)) % k,
        seed=c.seed,
    )
    return carry, stats


@functools.cache
def compiled_step(config: Config, dtype: str) -> Any:
    """jit(pool, carry, threshold) -> (carry, Stats): one turn."""
    jd = enable(dtype)
    return jax.jit(lambda p, c, t: batch_step(p, c, t, config, jd))


@functools.cache
def compiled_run(config: Config, dtype: str, num_steps: int) -> Any:
    """jit(pool, carry, threshold) -> (carry, totals): `num_steps` turns in a lax.scan.

    totals: episodes ended, sum and max of live fleets per game, overflow turns.
    """
    jd = enable(dtype)

    def run(p: Pool, c: Carry, t: Array) -> tuple[Carry, dict[str, Array]]:
        def body(cc: Carry, _: None) -> tuple[Carry, tuple[Array, ...]]:
            cc, st = batch_step(p, cc, t, config, jd)
            return cc, (
                st.done.sum(),
                st.fleets.sum(),
                st.fleets.max(),
                st.overflow.sum(),
            )

        c, (d, fs, fm, ov) = jax.lax.scan(body, c, None, length=num_steps)
        return c, {
            "episodes": d.sum(),
            "fleet_sum": fs.astype(jnp.float32).sum(),
            "fleet_max": fm.max(),
            "overflow": ov.sum(),
        }

    return jax.jit(run)


def batch_state(scenarios: Sequence[Scenario], c: Carry, slot: int) -> State:
    """One slot's state as a reference State."""
    k = int(np.asarray(c.scenario_index[slot]))
    return state_from_jax(scenarios[k], jax.tree.map(lambda x: x[slot], c.states))
