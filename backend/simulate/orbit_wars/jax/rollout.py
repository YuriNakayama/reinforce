"""Training-time driver for the shared fleet pool: auto-reset games, played in
chunks of turns, with a chunk that overflowed rerun on a larger pool.

This is the configuration verification 6 of `pipeline/orbit_wars/simulator/
case1` adopted (exact against the official engine, fastest of the compared
JAX layouts, ~1.2x the Rust batch + JAX policy in a PPO iteration):

- every game keeps its planets, the fleets of all games share one pool
  (`pool.py`) of `base_capacity(games)` slots: the mean peak fleets of a PPO
  game x games x 1.3 (smaller pools were not faster: reruns ate the savings);
- the rollout runs in chunks of K turns (K = 32 in the study). After a chunk,
  if any launch found no free slot, the chunk is rerun from its start with the
  same PRNG key and twice the slots, until it fits, so the result equals an
  unbounded pool;
- the next chunk starts again from the base size, or from the smallest
  base x 2^k that holds the live fleets.

The policy is the caller's: `policy(env, key) -> (orders, out)` turns the
pooled state into flat launch orders (`pool.PoolOrders`) plus any pytree to
record per turn (observations, log-probs, ...). Finished games are reset from
the scenario table in slot order, as `simulate.orbit_wars.bench_policy`.

    tables = make_tables(scenarios)
    carry = init_carry(tables, games, base_capacity(games))
    runner = ChunkRunner(make_chunk(policy, tables, length=32), base_capacity(games))
    carry, rec, key, stats = runner.run(carry, key, params)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from simulate.orbit_wars.jax import pool as jp
from simulate.orbit_wars.jax.env import JaxScenario, scenario_to_jax
from simulate.orbit_wars.python.env import Config, Scenario, reset

Array = jax.Array

MEAN_PEAK_FLEETS: int = 761  # mean per-game peak fleets of a PPO rollout (step 04)
MARGIN: float = 1.3


class Tables(NamedTuple):
    scenarios: JaxScenario  # (K, ...) every scenario a slot can be reset to
    initial: jp.Games  # (K, ...) their reset states


class Carry(NamedTuple):
    env: jp.PoolState
    scenario_index: Array  # (B,) int32, scenario of each slot
    cursor: Array  # () int32, next scenario to reset to


class Turn(NamedTuple):
    """What the environment returns each turn, next to the policy's `out`."""

    done: Array  # (B,) bool
    rewards: Array  # (B, 2) int32, nonzero only on the turn a game ends
    live_fleets: Array  # () int32, pool occupancy before finished games reset


class ChunkStats(NamedTuple):
    attempts: int  # 1 + reruns
    capacity: int  # pool size the chunk was accepted with


def base_capacity(
    num_games: int, mean_peak: float = MEAN_PEAK_FLEETS, margin: float = MARGIN
) -> int:
    """Pool slots for `num_games` games (verification 6's S)."""
    return max(64, round(mean_peak * num_games * margin))


def tier(base: int, need: int) -> int:
    """Smallest base x 2^k that holds `need` fleets."""
    cap = base
    while cap < need:
        cap *= 2
    return cap


def make_tables(scenarios: Sequence[Scenario], dtype: Any = jnp.float64) -> Tables:
    sc = jax.tree.map(
        lambda *xs: jnp.stack(xs), *[scenario_to_jax(s, dtype) for s in scenarios]
    )
    _, ps = jp.to_pool(list(scenarios), [reset(s) for s in scenarios], 1, dtype)
    return Tables(scenarios=sc, initial=ps.games)


def init_carry(
    tables: Tables, num_games: int, capacity: int, dtype: Any = jnp.float64
) -> Carry:
    """Slot i starts on scenario i mod K; resets continue from there."""
    k = tables.initial.step.shape[0]
    idx = jnp.arange(num_games, dtype=jnp.int32) % k
    games = jax.tree.map(lambda x: x[idx], tables.initial)
    env = jp.PoolState(
        games=games,
        fleets=jp.empty_fleets(capacity, dtype),
        overflow=jnp.asarray(False),
    )
    return Carry(env, idx, jnp.asarray(num_games % k, jnp.int32))


def capacity_of(carry: Carry) -> int:
    return int(carry.env.fleets.exists.shape[0])


def auto_reset_step(
    tables: Tables,
    carry: Carry,
    orders: jp.PoolOrders,
    config: Config = Config(),  # noqa: B008
    dtype: Any = jnp.float64,
) -> tuple[Carry, Turn]:
    """One turn of every game; games that finish are reset in slot order."""
    k = tables.initial.step.shape[0]
    sc = jax.tree.map(lambda x: x[carry.scenario_index], tables.scenarios)
    nxt = jp.pool_step(sc, carry.env, orders, config, dtype)
    done = nxt.games.done
    order = jnp.cumsum(done.astype(jnp.int32)) - 1
    new_idx = (carry.cursor + order) % k
    cursor = (carry.cursor + done.sum().astype(jnp.int32)) % k
    init = jax.tree.map(lambda x: x[new_idx], tables.initial)

    def pick(a: Array, b: Array) -> Array:
        return jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)

    games = jax.tree.map(pick, init, nxt.games)
    f = nxt.fleets
    b = done.shape[0]
    live = f.exists.sum()
    f = f._replace(exists=f.exists & ~done[jnp.clip(f.game, 0, b - 1)])
    rewards = jnp.where(done[:, None], nxt.games.rewards, 0)
    env = jp.PoolState(games=games, fleets=f, overflow=nxt.overflow)
    carry = Carry(env, jnp.where(done, new_idx, carry.scenario_index), cursor)
    return carry, Turn(done, rewards, live)


Policy = Callable[..., tuple[jp.PoolOrders, Any]]


def make_chunk(
    policy: Policy,
    tables: Tables,
    length: int,
    config: Config = Config(),  # noqa: B008
    dtype: Any = jnp.float64,
) -> Callable[..., tuple[Carry, tuple[Any, Turn], Array]]:
    """`chunk(carry, key, *args) -> (carry, (out, turn) stacked over turns, key)`;
    `policy(env, key, *args)` is called once per turn with a fresh subkey."""

    def chunk(carry: Carry, key: Array, *args: Any) -> Any:
        def body(c: tuple[Carry, Array], _: None) -> tuple[Any, Any]:
            cc, kk = c
            kk, sub = jax.random.split(kk)
            orders, out = policy(cc.env, sub, *args)
            cc, turn = auto_reset_step(tables, cc, orders, config, dtype)
            return (cc, kk), (out, turn)

        (carry, key), rec = jax.lax.scan(body, (carry, key), None, length=length)
        return carry, rec, key

    return chunk


def _clear(env: jp.PoolState) -> jp.PoolState:
    return env._replace(overflow=jnp.zeros_like(env.overflow))


class ChunkRunner:
    """Runs a chunk function exactly: overflow -> rerun on 2x slots; afterwards
    shrink back to `tier(base, live fleets)`. Each pool size compiles once."""

    def __init__(self, chunk: Callable[..., Any], base: int) -> None:
        self.base = base
        self._chunk = jax.jit(chunk)
        self._grow = jax.jit(jp.grow, static_argnums=1)
        self._compact = jax.jit(jp.compact, static_argnums=1)
        self._clear = jax.jit(_clear)
        self._live = jax.jit(jp.live_fleets)

    def run(
        self, carry: Carry, key: Array, *args: Any
    ) -> tuple[Carry, Any, Array, ChunkStats]:
        start = carry._replace(env=self._clear(carry.env))
        cap = capacity_of(start)
        attempts = 0
        while True:
            out_carry, rec, out_key = self._chunk(start, key, *args)
            attempts += 1
            if not bool(out_carry.env.overflow):
                break
            cap *= 2
            start = start._replace(env=self._grow(start.env, cap))
        target = tier(self.base, int(self._live(out_carry.env)))
        if target < capacity_of(out_carry):
            out_carry = out_carry._replace(env=self._compact(out_carry.env, target))
        return out_carry, rec, out_key, ChunkStats(attempts, cap)
