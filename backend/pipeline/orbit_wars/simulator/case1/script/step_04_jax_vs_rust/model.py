"""Observation, action decoding and policy network for the speed study's PPO.

The minimum needed to time a realistic training loop; strength is not a goal.

Observation (per player's point of view), the same layout as the Rust batch's
`observe()` (`simulate/orbit_wars/rust/src/obs.rs`):
  planets (P_OBS, PLANET_FEATURES), slot = planet id: exists, mine, opponent's,
    neutral, x/100, y/100, radius/10, ships/100, production/5, is_comet
  globals (GLOBAL_FEATURES,): step/500, my / opponent fleet ships / 1000,
    my / opponent fleets / 100
Action: for each own planet, a target planet (or `NOOP`) and the fraction of
its ships to send (`FRACTIONS`); turned into (from_id, angle, ships) moves.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from simulate.orbit_wars.jax.env import M_MAX, N_PLAYERS, P_MAX, JaxActions, JaxState

Array = jax.Array

P_OBS = 48
PLANET_FEATURES = 10
GLOBAL_FEATURES = 5
NOOP = P_OBS  # target index meaning "do not launch"
N_TARGETS = P_OBS + 1
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
F32 = jnp.float32
assert P_MAX == P_OBS  # planet slot == planet id on both sides


# --- observation ---------------------------------------------------------------


def observe_one(s: JaxState, player: int) -> tuple[Array, Array]:
    """One game, one player's view -> (planets (P, F), globals (G,)) float32."""
    e = s.p_exists
    own = s.p_owner
    planets = jnp.stack(
        [
            e,
            e & (own == player),
            e & (own >= 0) & (own != player),
            e & (own < 0),
            s.p_x / 100.0,
            s.p_y / 100.0,
            s.p_radius / 10.0,
            s.p_ships.astype(s.p_x.dtype) / 100.0,
            s.p_prod.astype(s.p_x.dtype) / 5.0,
            e & (s.p_comet_spawn >= 0),
        ],
        axis=-1,
    ).astype(s.p_x.dtype)
    planets = jnp.where(e[:, None], planets, 0).astype(F32)
    mine = s.f_exists & (s.f_owner == player)
    theirs = s.f_exists & (s.f_owner != player)
    ships = s.f_ships.astype(s.p_x.dtype)
    globals_ = jnp.stack(
        [
            s.step.astype(s.p_x.dtype) / 500.0,
            jnp.where(mine, ships, 0).sum() / 1000.0,
            jnp.where(theirs, ships, 0).sum() / 1000.0,
            mine.sum().astype(s.p_x.dtype) / 100.0,
            theirs.sum().astype(s.p_x.dtype) / 100.0,
        ]
    ).astype(F32)
    return planets, globals_


def observe(states: JaxState) -> tuple[Array, Array]:
    """Batched states (B, ...) -> (B, 2, P, F), (B, 2, G)."""

    def both(s: JaxState) -> tuple[Array, Array]:
        views = [observe_one(s, p) for p in range(N_PLAYERS)]
        return jnp.stack([v[0] for v in views]), jnp.stack([v[1] for v in views])

    out: tuple[Array, Array] = jax.vmap(both)(states)
    return out


# --- action decoding -------------------------------------------------------------


def _moves(
    planets: Array, x: Array, y: Array, ships: Array, target: Array, frac: Array
) -> tuple[Array, Array, Array]:
    """One player of one game -> (valid (P,), angle (P,), ships (P,) int32)."""
    exists = planets[:, 0] > 0.5
    mine = planets[:, 1] > 0.5
    t = jnp.clip(target, 0, P_OBS - 1)
    send = jnp.floor(ships.astype(F32) * jnp.asarray(FRACTIONS, F32)[frac]).astype(
        jnp.int32
    )
    valid = mine & (target != NOOP) & (t != jnp.arange(P_OBS)) & exists[t] & (send >= 1)
    angle = jnp.arctan2(y[t] - y, x[t] - x)
    return valid, angle, send


def decode_state(s: JaxState, target: Array, frac: Array, dtype: Any) -> JaxActions:
    """One game, both players' choices (2, P) -> JaxActions from exact positions."""
    planets, _ = jax.vmap(lambda p: observe_one(s, p))(jnp.arange(N_PLAYERS))
    valid, angle, send = jax.vmap(
        lambda pl, tg, fr: _moves(pl, s.p_x, s.p_y, s.p_ships, tg, fr)
    )(planets, target, frac)
    pad = ((0, 0), (0, M_MAX - P_OBS))
    slots = jnp.broadcast_to(jnp.arange(P_OBS, dtype=jnp.int32), (N_PLAYERS, P_OBS))
    return JaxActions(
        valid=jnp.pad(valid, pad),
        from_id=jnp.pad(slots, pad),
        angle=jnp.pad(angle.astype(dtype), pad),
        ships=jnp.pad(jnp.where(valid, send, 0), pad),
    )


def decode_obs(planets: Array, target: Array, frac: Array) -> Array:
    """Batched observations (B, 2, P, F) and choices (B, 2, P) -> Rust batch actions
    (B, 2, P, 3) float32 rows (from_id, angle, ships); ships 0 = no move."""

    def one(pl: Array, tg: Array, fr: Array) -> Array:
        x, y = pl[:, 4] * 100.0, pl[:, 5] * 100.0
        ships = jnp.round(pl[:, 7] * 100.0).astype(jnp.int32)
        valid, angle, send = _moves(pl, x, y, ships, tg, fr)
        ids = jnp.arange(P_OBS, dtype=F32)
        return jnp.stack(
            [ids, angle.astype(F32), jnp.where(valid, send, 0).astype(F32)], axis=-1
        )

    out: Array = jax.vmap(jax.vmap(one))(planets, target, frac)
    return out


# --- policy network ---------------------------------------------------------------


class Policy(eqx.Module):
    """Per-planet encoder + one self-attention block; ~0.9M parameters.

    (planets (P, F), globals (G,)) -> target logits (P, N_TARGETS), fraction
    logits (P, len(FRACTIONS)), value ().
    """

    enc1: eqx.nn.Linear
    enc2: eqx.nn.Linear
    attn: eqx.nn.MultiheadAttention
    norm1: eqx.nn.LayerNorm
    ff1: eqx.nn.Linear
    ff2: eqx.nn.Linear
    norm2: eqx.nn.LayerNorm
    query: eqx.nn.Linear
    key_: eqx.nn.Linear
    noop: eqx.nn.Linear
    frac: eqx.nn.Linear
    value: eqx.nn.Linear

    def __init__(self, key: Array, width: int = 256, heads: int = 4) -> None:
        k = jax.random.split(key, 10)
        d_in = PLANET_FEATURES + GLOBAL_FEATURES
        self.enc1 = eqx.nn.Linear(d_in, width, dtype=F32, key=k[0])
        self.enc2 = eqx.nn.Linear(width, width, dtype=F32, key=k[1])
        self.attn = eqx.nn.MultiheadAttention(heads, width, dtype=F32, key=k[2])
        self.norm1 = eqx.nn.LayerNorm(width, dtype=F32)
        self.ff1 = eqx.nn.Linear(width, 4 * width, dtype=F32, key=k[3])
        self.ff2 = eqx.nn.Linear(4 * width, width, dtype=F32, key=k[4])
        self.norm2 = eqx.nn.LayerNorm(width, dtype=F32)
        self.query = eqx.nn.Linear(width, 64, dtype=F32, key=k[5])
        self.key_ = eqx.nn.Linear(width, 64, dtype=F32, key=k[6])
        self.noop = eqx.nn.Linear(width, 1, dtype=F32, key=k[7])
        self.frac = eqx.nn.Linear(width, len(FRACTIONS), dtype=F32, key=k[8])
        self.value = eqx.nn.Linear(width, 1, dtype=F32, key=k[9])

    def __call__(self, planets: Array, globals_: Array) -> tuple[Array, Array, Array]:
        exists = planets[:, 0] > 0.5
        x = jnp.concatenate(
            [planets, jnp.broadcast_to(globals_, (P_OBS, GLOBAL_FEATURES))], axis=-1
        )
        h = jax.vmap(lambda v: self.enc2(jax.nn.relu(self.enc1(v))))(x)
        keys = exists | ~exists.any()  # an empty board attends to every slot
        mask = jnp.broadcast_to(keys[None, :], (P_OBS, P_OBS))
        h = jax.vmap(self.norm1)(h + self.attn(h, h, h, mask=mask))
        ff = jax.vmap(lambda v: self.ff2(jax.nn.relu(self.ff1(v))))(h)
        h = jax.vmap(self.norm2)(h + ff)
        q = jax.vmap(self.query)(h)
        kk = jax.vmap(self.key_)(h)
        to_planet = (q @ kk.T) / 8.0
        to_planet = jnp.where(
            exists[None, :] & ~jnp.eye(P_OBS, dtype=bool), to_planet, -1e9
        )
        target = jnp.concatenate([to_planet, jax.vmap(self.noop)(h)], axis=-1)
        frac = jax.vmap(self.frac)(h)
        pooled = jnp.where(exists[:, None], h, 0).sum(0) / jnp.maximum(exists.sum(), 1)
        return target, frac, self.value(pooled)[0]


def num_params(model: eqx.Module) -> int:
    leaves = jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))
    return int(sum(x.size for x in leaves))
