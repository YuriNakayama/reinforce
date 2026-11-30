"""PPO policy, Rust-batch action decoding and PPO update for verification 5.

Copied unchanged from `script/step_04_jax_vs_rust/model.py` (`Policy`,
`_moves`, `decode_obs`, constants) and `ppo.py` (`Rollout`, `Hyper`, `_dist`,
`_logp`, `act`, `last_value`, `gae`, `make_update`); only the parts the Rust
path uses, so nothing here imports the JAX simulator. Study-case steps share
no code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

Array = jax.Array

P_OBS = 48
PLANET_FEATURES = 10
GLOBAL_FEATURES = 5
NOOP = P_OBS  # target index meaning "do not launch"
N_TARGETS = P_OBS + 1
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
F32 = jnp.float32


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


class Rollout(NamedTuple):
    planets: Array  # (T, B, 2, P, F)
    globals_: Array  # (T, B, 2, G)
    target: Array  # (T, B, 2, P) int32
    frac: Array  # (T, B, 2, P) int32
    logp: Array  # (T, B, 2)
    value: Array  # (T, B, 2)
    reward: Array  # (T, B, 2)
    done: Array  # (T, B)


@dataclass(frozen=True)
class Hyper:
    epochs: int = 2
    minibatch: int = 16384
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf: float = 0.5
    ent: float = 0.01


def _dist(net: Policy, planets: Array, globals_: Array) -> tuple[Array, Array, Array]:
    """Batched (..., P, F) -> log-probs of targets, fractions and the value."""
    lead = planets.shape[:-2]
    pl = planets.reshape((-1, *planets.shape[-2:]))
    gl = globals_.reshape((-1, globals_.shape[-1]))
    t, f, v = jax.vmap(net)(pl, gl)
    t = jax.nn.log_softmax(t, axis=-1).reshape((*lead, *t.shape[1:]))
    f = jax.nn.log_softmax(f, axis=-1).reshape((*lead, *f.shape[1:]))
    return t, f, v.reshape(lead)


def _logp(lt: Array, lf: Array, planets: Array, target: Array, frac: Array) -> Array:
    """Joint log-prob over the player's own planets."""
    mine = planets[..., 1] > 0.5
    a = jnp.take_along_axis(lt, target[..., None], -1)[..., 0]
    b = jnp.take_along_axis(lf, frac[..., None], -1)[..., 0]
    return jnp.where(mine, a + b, 0.0).sum(-1)


def act(
    net: Policy, key: Array, planets: Array, globals_: Array
) -> tuple[Array, Array, Array, Array]:
    """(B, 2, P, F) observations -> sampled target, fraction, log-prob, value."""
    lt, lf, v = _dist(net, planets, globals_)
    k1, k2 = jax.random.split(key)
    target = jax.random.categorical(k1, lt).astype(jnp.int32)
    frac = jax.random.categorical(k2, lf).astype(jnp.int32)
    return target, frac, _logp(lt, lf, planets, target, frac), v


def last_value(net: Policy, planets: Array, globals_: Array) -> Array:
    return _dist(net, planets, globals_)[2]


def gae(r: Rollout, v_last: Array, h: Hyper) -> tuple[Array, Array]:
    """Advantages and returns (T, B, 2); a finished game does not bootstrap."""

    def back(nxt: tuple[Array, Array], x: tuple[Array, ...]) -> tuple[Any, Array]:
        adv_n, v_n = nxt
        rew, val, done = x
        keep = 1.0 - done.astype(F32)[:, None]
        delta = rew + h.gamma * v_n * keep - val
        adv = delta + h.gamma * h.lam * keep * adv_n
        return (adv, val), adv

    _, adv = jax.lax.scan(
        back,
        (jnp.zeros_like(v_last), v_last),
        (r.reward, r.value, r.done),
        reverse=True,
    )
    return adv, adv + r.value


def make_update(h: Hyper, opt: optax.GradientTransformation) -> Callable[..., Any]:
    def loss_fn(net: Policy, mb: tuple[Array, ...]) -> Array:
        planets, globals_, target, frac, logp_old, adv, ret = mb
        lt, lf, v = _dist(net, planets, globals_)
        logp = _logp(lt, lf, planets, target, frac)
        ratio = jnp.exp(logp - logp_old)
        a = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - h.clip, 1 + h.clip) * a)
        mine = planets[..., 1] > 0.5
        ent = -(jnp.exp(lt) * lt).sum(-1)
        ent = jnp.where(mine, ent, 0).sum(-1)
        return pg.mean() + h.vf * ((v - ret) ** 2).mean() - h.ent * ent.mean()

    @eqx.filter_jit
    def update(
        net: Policy, opt_state: Any, r: Rollout, v_last: Array, key: Array
    ) -> tuple[Policy, Any, Array]:
        adv, ret = gae(r, v_last, h)

        def flat(x: Array, keep: int) -> Array:
            return x.reshape((-1, *x.shape[keep:]))

        data = (
            flat(r.planets, 3),
            flat(r.globals_, 3),
            flat(r.target, 3),
            flat(r.frac, 3),
            flat(r.logp, 3),
            flat(adv, 3),
            flat(ret, 3),
        )
        n = data[0].shape[0]
        mb = min(h.minibatch, n)
        n_mb = n // mb

        params, static = eqx.partition(net, eqx.is_array)

        def epoch(carry: tuple[Any, Any], k: Array) -> tuple[Any, Array]:
            perm = jax.random.permutation(k, n)[: n_mb * mb].reshape(n_mb, mb)

            def step(carry: tuple[Any, Any], idx: Array) -> tuple[Any, Array]:
                p, st = carry
                batch = tuple(x[idx] for x in data)
                loss, grads = eqx.filter_value_and_grad(loss_fn)(
                    eqx.combine(p, static), batch
                )
                updates, st = opt.update(grads, st, p)
                return (eqx.apply_updates(p, updates), st), loss

            carry, losses = jax.lax.scan(step, carry, perm)
            return carry, losses.mean()

        (params, opt_state), losses = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(key, h.epochs)
        )
        return eqx.combine(params, static), opt_state, losses.mean()

    return update
