"""Experiment 6-3: PPO iteration time and GPU memory of three implementations.

  --impl rust      environment on the CPU (Rust batch), policy and update on the
                   GPU, observations / actions cross every turn (as step 04)
  --impl jax_game  JAX, every game has its own fleet slots (`--cap`, 2,048)
  --impl jax_pool  JAX, the fleets of all games share one pool of
                   `--pool-frac` x S slots, S = `--mean-peak` x games x 1.3

The JAX rollout runs in chunks of `--chunk` (K) turns. After each chunk the
overflow flag is checked; if a launch found no free slot, the chunk is rerun
from its start with the same PRNG key and a pool twice as large (repeated until
it fits), so the result equals a run with an unbounded pool. The next chunk
goes back to the base size (`compact`); if the live fleets do not fit the base
size, the smallest power-of-two multiple that fits is kept for that chunk.

One iteration = a rollout of `--rollout` turns of `--games` games (both players
use the same policy) + PPO `--epochs` epochs over minibatches of `--minibatch`.
The first iteration is not timed; the median of `--iters` timed iterations is
reported with its breakdown:
  env_s     accepted chunks minus the policy's share
  rerun_s   discarded overflowed attempts + growing / compacting the pool
  policy_s  the policy re-run alone on the accepted rollout (as step 04)
  update_s  PPO update
  compile_s compilations of new shapes (not part of the iteration time)
GPU memory: the device allocator's peak bytes in use, over the whole run and
after the first rollout (before any update), so the environment's share is
visible apart from the update's workspace.

The policy, PPO, seeds (scenario i in slot i, PRNGKey(0) for sampling,
PRNGKey(1) for the weights) are the same in every implementation, so the two
JAX implementations play identical games (`fleets_per_turn` is recorded to
check it); Rust decides from float32 observations, as in step 04.

    M=pipeline.orbit_wars.simulator.case1.script.step_06_jax_fleet_pool.ppo
    uv run python -m $M --impl jax_pool --games 1024 --chunk 32 --pool-frac 0.5
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from pipeline.orbit_wars.simulator.case1.script.step_06_jax_fleet_pool.model import (
    F32,
    Policy,
    decode_obs,
    decode_pool,
    decode_state,
    num_params,
    observe,
    observe_pool,
)
from simulate.orbit_wars.bench import machine_info
from simulate.orbit_wars.bench_policy import load_pool
from simulate.orbit_wars.jax import pool as jp
from simulate.orbit_wars.jax.env import (
    JaxScenario,
    JaxState,
    array_step,
    scenario_to_jax,
    state_to_jax,
)
from simulate.orbit_wars.python.env import Config, Scenario, reset

logger = logging.getLogger(__name__)

Array = jax.Array
STEP = "step_06_jax_fleet_pool"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT_DIR: Path = CASE_DIR / "output" / STEP
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)
CONFIG = Config()
F64 = jnp.float64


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


# --- policy and PPO (copied from step 04) ---------------------------------------------


def _dist(net: Policy, planets: Array, globals_: Array) -> tuple[Array, Array, Array]:
    lead = planets.shape[:-2]
    pl = planets.reshape((-1, *planets.shape[-2:]))
    gl = globals_.reshape((-1, globals_.shape[-1]))
    t, f, v = jax.vmap(net)(pl, gl)
    t = jax.nn.log_softmax(t, axis=-1).reshape((*lead, *t.shape[1:]))
    f = jax.nn.log_softmax(f, axis=-1).reshape((*lead, *f.shape[1:]))
    return t, f, v.reshape(lead)


def _logp(lt: Array, lf: Array, planets: Array, target: Array, frac: Array) -> Array:
    mine = planets[..., 1] > 0.5
    a = jnp.take_along_axis(lt, target[..., None], -1)[..., 0]
    b = jnp.take_along_axis(lf, frac[..., None], -1)[..., 0]
    return jnp.where(mine, a + b, 0.0).sum(-1)


def act(
    net: Policy, key: Array, planets: Array, globals_: Array
) -> tuple[Array, Array, Array, Array]:
    lt, lf, v = _dist(net, planets, globals_)
    k1, k2 = jax.random.split(key)
    target = jax.random.categorical(k1, lt).astype(jnp.int32)
    frac = jax.random.categorical(k2, lf).astype(jnp.int32)
    return target, frac, _logp(lt, lf, planets, target, frac), v


def last_value(net: Policy, planets: Array, globals_: Array) -> Array:
    return _dist(net, planets, globals_)[2]


def gae(r: Rollout, v_last: Array, h: Hyper) -> tuple[Array, Array]:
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


class GpuSampler:
    """Polls `nvidia-smi` utilization every `period` s while active (if present)."""

    def __init__(self, period: float = 0.5) -> None:
        self.period = period
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, check=True)
                self.samples.append(float(out.stdout.split()[0]))
            except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
                return
            self._stop.wait(self.period)

    def __enter__(self) -> GpuSampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def mean(self) -> float | None:
        return statistics.fmean(self.samples) if self.samples else None


def _sync(x: Any) -> Any:
    return jax.block_until_ready(x)  # type: ignore[no-untyped-call]


def peak_memory_mb() -> float | None:
    stats = jax.devices()[0].memory_stats()
    if not stats or "peak_bytes_in_use" not in stats:
        return None
    return float(stats["peak_bytes_in_use"]) / 2**20


# --- JAX environments: one turn with the policy's choices + auto-reset ----------------


class Tables(NamedTuple):
    scenarios: JaxScenario  # (K, ...)
    initial: Any  # reset state of each scenario (K, ...): JaxState or jp.Games


class Carry(NamedTuple):
    env: Any  # JaxState (B, F) or jp.PoolState
    scenario_index: Array  # (B,) int32
    cursor: Array  # () int32


def _reset_order(done: Array, c: Carry, k: int) -> tuple[Array, Array, Array]:
    order = jnp.cumsum(done.astype(jnp.int32)) - 1
    new_idx = (c.cursor + order) % k
    cursor = (c.cursor + done.sum().astype(jnp.int32)) % k
    return new_idx, jnp.where(done, new_idx, c.scenario_index), cursor


def _pick(done: Array) -> Callable[[Array, Array], Array]:
    def pick(a: Array, b: Array) -> Array:
        return jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)

    return pick


def game_step(
    t: Tables, c: Carry, target: Array, frac: Array
) -> tuple[Carry, Array, Array, Array]:
    """Per-game slots: -> (carry, done (B,), rewards (B, 2), live fleets ())."""
    k = t.initial.step.shape[0]
    sc = jax.tree.map(lambda x: x[c.scenario_index], t.scenarios)
    acts = jax.vmap(lambda s, a, b: decode_state(s, a, b, F64))(c.env, target, frac)
    nxt = jax.vmap(lambda a, s, x: array_step(a, s, x, CONFIG, F64))(sc, c.env, acts)
    done = nxt.done
    new_idx, idx, cursor = _reset_order(done, c, k)
    init = game_grow(
        jax.tree.map(lambda x: x[new_idx], t.initial), nxt.f_exists.shape[1]
    )
    env = jax.tree.map(_pick(done), init, nxt)
    env = env._replace(overflow=nxt.overflow)  # keep the flag of finished games
    rewards = jnp.where(done[:, None], nxt.rewards, 0).astype(F32)
    live = nxt.f_exists.sum()
    return Carry(env, idx, cursor), done, rewards, live


def pool_step(
    t: Tables, c: Carry, target: Array, frac: Array
) -> tuple[Carry, Array, Array, Array]:
    """Shared pool: -> (carry, done (B,), rewards (B, 2), live fleets ())."""
    k = t.initial.step.shape[0]
    sc = jax.tree.map(lambda x: x[c.scenario_index], t.scenarios)
    orders = decode_pool(c.env.games, target, frac, F64)
    nxt = jp.pool_step(sc, c.env, orders, CONFIG, F64)
    done = nxt.games.done
    new_idx, idx, cursor = _reset_order(done, c, k)
    init = jax.tree.map(lambda x: x[new_idx], t.initial)
    games = jax.tree.map(_pick(done), init, nxt.games)
    f = nxt.fleets
    b = done.shape[0]
    live_before_reset = f.exists.sum()
    f = f._replace(exists=f.exists & ~done[jnp.clip(f.game, 0, b - 1)])
    rewards = jnp.where(done[:, None], nxt.games.rewards, 0).astype(F32)
    env = jp.PoolState(games=games, fleets=f, overflow=nxt.overflow)
    return Carry(env, idx, cursor), done, rewards, live_before_reset


def make_chunk(step_fn: Callable[..., Any], obs_fn: Callable[[Any], Any]) -> Any:
    """jit(params, static, tables, carry, key, length) -> carry, rollout, key, live."""

    def chunk(
        params: Any, static: Any, t: Tables, c: Carry, key: Array, length: int
    ) -> tuple[Carry, Rollout, Array, Array]:
        net = eqx.combine(params, static)

        def body(carry: tuple[Carry, Array], _: None) -> tuple[Any, Any]:
            cc, kk = carry
            kk, sub = jax.random.split(kk)
            planets, globals_ = obs_fn(cc.env)
            target, frac, logp, value = act(net, sub, planets, globals_)
            cc, done, reward, live = step_fn(t, cc, target, frac)
            return (cc, kk), (
                (planets, globals_, target, frac, logp, value, reward, done),
                live,
            )

        (c, key), (out, live) = jax.lax.scan(body, (c, key), None, length=length)
        return c, Rollout(*out), key, live

    return chunk


# --- capacity handling ----------------------------------------------------------------


def _overflowed(env: Any) -> Array:
    out: Array = env.overflow.any()
    return out


def _clear(env: Any) -> Any:
    return env._replace(overflow=jnp.zeros_like(env.overflow))


def game_grow(env: JaxState, cap: int) -> JaxState:
    pad = cap - env.f_exists.shape[1]
    fields = {
        k: jnp.pad(getattr(env, k), ((0, 0), (0, pad)))
        for k in env._fields
        if k.startswith("f_")
    }
    return env._replace(**fields)


def game_compact(env: JaxState, cap: int) -> JaxState:
    order = jnp.argsort(~env.f_exists, axis=1, stable=True)[:, :cap]
    fields = {
        k: jnp.take_along_axis(getattr(env, k), order, axis=1)
        for k in env._fields
        if k.startswith("f_")
    }
    return env._replace(**fields)


def game_need(env: JaxState) -> Array:
    return env.f_exists.sum(axis=1).max()


def pool_need(env: jp.PoolState) -> Array:
    return jp.live_fleets(env)


def _tier(base: int, need: int) -> int:
    cap = base
    while cap < need:
        cap *= 2
    return cap


@dataclass
class JaxImpl:
    step_fn: Callable[..., Any]
    obs_fn: Callable[[Any], Any]
    grow: Callable[[Any, int], Any]
    compact: Callable[[Any, int], Any]
    need: Callable[[Any], Array]
    capacity: Callable[[Any], int]


GAME = JaxImpl(
    game_step,
    lambda env: observe(env),
    game_grow,
    game_compact,
    game_need,
    lambda env: int(env.f_exists.shape[1]),
)
POOL_IMPL = JaxImpl(
    pool_step,
    observe_pool,
    jp.grow,
    jp.compact,
    pool_need,
    lambda env: int(env.fleets.exists.shape[0]),
)


class Compiled:
    """AOT-compiled executables per shape, with the compile time recorded."""

    def __init__(self) -> None:
        self.cache: dict[Any, Any] = {}
        self.seconds = 0.0

    def get(self, key: Any, fn: Any, *args: Any) -> Any:
        """`fn.lower(*args).compile()` once per `key` (static args included)."""
        if key not in self.cache:
            t0 = time.perf_counter()
            self.cache[key] = fn.lower(*args).compile()
            self.seconds += time.perf_counter() - t0
            logger.info("compiled %s in %.1f s", key, time.perf_counter() - t0)
        return self.cache[key]


def run_jax(
    args: argparse.Namespace, h: Hyper, impl: JaxImpl, base: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    scenarios = load_pool(args.pool)
    k = len(scenarios)
    t = make_tables(scenarios, impl)
    idx = jnp.arange(args.games, dtype=jnp.int32) % k
    init_env = init_env_for(t, idx, impl, base)
    carry = Carry(init_env, idx, jnp.asarray(args.games % k, jnp.int32))
    key = jax.random.PRNGKey(0)
    net = Policy(jax.random.PRNGKey(1))
    params, static = eqx.partition(net, eqx.is_array)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(h.lr))
    opt_state = opt.init(params)
    update = make_update(h, opt)
    chunk_fn = jax.jit(make_chunk(impl.step_fn, impl.obs_fn), static_argnums=(1, 5))
    grow_fn = jax.jit(impl.grow, static_argnums=1)
    compact_fn = jax.jit(impl.compact, static_argnums=1)
    need_fn = jax.jit(impl.need)
    clear_fn = jax.jit(_clear)
    policy_only = eqx.filter_jit(
        lambda n, r, kk: jax.lax.map(
            lambda x: act(n, kk, x[0], x[1])[3], (r.planets, r.globals_)
        )
    )
    v_last_fn = eqx.filter_jit(last_value)
    comp = Compiled()
    # One rollout buffer for the whole run, allocated before anything else
    # grows, and written chunk by chunk in place: concatenating fresh chunk
    # outputs fragments the GPU arena so badly that the PPO update's ~15 GiB
    # workspace finds no contiguous block at 4,096 games.
    shapes = jax.eval_shape(
        lambda p_, t_, c_, k_: make_chunk(impl.step_fn, impl.obs_fn)(
            p_, static, t_, c_, k_, args.rollout
        )[1],
        params,
        t,
        carry,
        key,
    )
    buf = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)
    write_fn = jax.jit(
        lambda b, ch, off: jax.tree.map(
            lambda x, y: jax.lax.dynamic_update_slice_in_dim(x, y, off, axis=0),
            b,
            ch,
        ),
        donate_argnums=0,
    )

    def cap_of(env: Any) -> int:
        return impl.capacity(env)

    def aot(name: str, fn: Callable[..., Any], env: Any, *static: int) -> Any:
        return comp.get((name, cap_of(env), *static), fn, env, *static)

    n_chunks = args.rollout // args.chunk
    rows: list[dict[str, Any]] = []
    fleets_trace: list[int] = []
    fleets_trace_first: list[int] = []
    rollout_peak: float | None = None
    totals = {"chunks": 0, "overflowed_chunks": 0, "attempts": 0, "max_capacity": base}
    for it in range(args.iters + 1):
        net = eqx.combine(params, static)
        acc_s = rerun_s = 0.0
        ovf_chunks = attempts = 0
        live_iter: list[int] = []
        comp_before = comp.seconds
        t0 = time.perf_counter()
        for ci in range(n_chunks):
            clear = aot("clear", clear_fn, carry.env)
            start = carry._replace(env=clear(carry.env))
            cap = cap_of(start.env)
            while True:
                exe = comp.get(
                    ("chunk", cap), chunk_fn, params, static, t, start, key, args.chunk
                )
                a = time.perf_counter()
                c2, r, k2, live = exe(params, t, start, key)
                ovf = bool(_overflowed(c2.env))
                attempts += 1
                if not ovf:
                    acc_s += time.perf_counter() - a
                    break
                rerun_s += time.perf_counter() - a
                cap *= 2
                grow = aot("grow", grow_fn, start.env, cap)
                b_ = time.perf_counter()
                start = start._replace(env=grow(start.env))
                _sync(start)
                rerun_s += time.perf_counter() - b_
            if cap > cap_of(carry.env):
                ovf_chunks += 1
            carry, key = c2, k2
            write = comp.get(("write",), write_fn, buf, r, jnp.int32(0))
            b_ = time.perf_counter()
            buf = write(buf, r, jnp.int32(ci * args.chunk))
            del r, c2
            acc_s += time.perf_counter() - b_
            live_iter.extend(np.asarray(live).tolist())
            # back to the base size (or the smallest tier that holds the live fleets)
            need_exe = aot("need", need_fn, carry.env)
            b_ = time.perf_counter()
            need = int(need_exe(carry.env))
            rerun_s += time.perf_counter() - b_
            target_cap = _tier(base, need)
            if target_cap < cap_of(carry.env):
                compact = aot("compact", compact_fn, carry.env, target_cap)
                b_ = time.perf_counter()
                carry = carry._replace(env=compact(carry.env))
                _sync(carry)
                rerun_s += time.perf_counter() - b_
            totals["max_capacity"] = max(totals["max_capacity"], cap)
        roll = buf
        _sync(roll)
        t1 = time.perf_counter()
        if it == 0:
            rollout_peak = peak_memory_mb()
        compile_in_iter = comp.seconds - comp_before
        v_last = v_last_fn(net, *impl.obs_fn(carry.env))
        key, sub = jax.random.split(key)
        net, opt_state, loss = update(net, opt_state, roll, v_last, sub)
        _sync((net, loss))
        params, static = eqx.partition(net, eqx.is_array)
        t2 = time.perf_counter()
        _sync(policy_only(net, roll, sub))
        t3 = time.perf_counter()
        policy_s = t3 - t2
        rollout_s = (t1 - t0) - compile_in_iter
        row = {
            "rollout_s": rollout_s,
            "update_s": t2 - t1,
            "policy_s": policy_s,
            "env_s": acc_s - policy_s,
            "rerun_s": rerun_s,
            "other_s": rollout_s - acc_s - rerun_s,
            "compile_s": compile_in_iter,
            "overflowed_chunks": ovf_chunks,
            "attempts": attempts,
            "loss": float(loss),
        }
        if it:
            rows.append(row)
            fleets_trace.extend(live_iter)
            totals["chunks"] += n_chunks
            totals["overflowed_chunks"] += ovf_chunks
            totals["attempts"] += attempts
        else:
            fleets_trace_first = live_iter
        logger.info(
            "%s iter %d: %s",
            args.impl,
            it,
            {k_: round(v, 3) if isinstance(v, float) else v for k_, v in row.items()},
        )
    extra = {
        "rollout_peak_memory_mb": rollout_peak,
        "compile_s": comp.seconds,
        "base_capacity": base,
        **totals,
        "fleets_per_turn_first_iter": fleets_trace_first,
        "fleets_per_turn": fleets_trace,
    }
    return rows, extra


def make_tables(scenarios: list[Scenario], impl: JaxImpl) -> Tables:
    sc = jax.tree.map(
        lambda *xs: jnp.stack(xs), *[scenario_to_jax(s, F64) for s in scenarios]
    )
    if impl is GAME:
        initial = jax.tree.map(
            lambda *xs: jnp.stack(xs),
            *[state_to_jax(s, reset(s), F64, f_max=1) for s in scenarios],
        )
    else:
        _, ps = jp.to_pool(scenarios, [reset(s) for s in scenarios], 1, F64)
        initial = ps.games
    return Tables(scenarios=sc, initial=initial)


def init_env_for(t: Tables, idx: Array, impl: JaxImpl, base: int) -> Any:
    init = jax.tree.map(lambda x: x[idx], t.initial)
    if impl is GAME:
        return game_grow(init, base)
    fleets = jp.empty_fleets(base, F64)
    return jp.PoolState(games=init, fleets=fleets, overflow=jnp.asarray(False))


# --- Rust + JAX (copied from step 04, sequential variant) --------------------------


def run_rust(
    args: argparse.Namespace, h: Hyper
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from simulate.orbit_wars.rust.env import make_batch

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    env = make_batch(load_pool(args.pool), args.games, seed=0, threads=args.threads)
    key = jax.random.PRNGKey(0)
    net = Policy(jax.random.PRNGKey(1))
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(h.lr))
    opt_state = opt.init(eqx.filter(net, eqx.is_array))
    update = make_update(h, opt)

    @eqx.filter_jit
    def decide(n: Policy, k: Array, pl: Array, gl: Array) -> tuple[Array, ...]:
        target, frac, logp, value = act(n, k, pl, gl)
        return target, frac, logp, value, decode_obs(pl, target, frac)

    v_last_fn = eqx.filter_jit(last_value)
    rows: list[dict[str, Any]] = []
    fleets_trace: list[int] = []
    rollout_peak: float | None = None
    obs = env.observe()
    for it in range(args.iters + 1):
        tm = dict.fromkeys(("env_s", "h2d_s", "policy_s", "d2h_s"), 0.0)
        steps: list[tuple[Any, ...]] = []
        live_iter: list[int] = []
        t0 = time.perf_counter()
        for _ in range(args.rollout):
            a = time.perf_counter()
            obs_np = obs
            pl, gl = _sync(jax.device_put(obs))
            b = time.perf_counter()
            key, sub = jax.random.split(key)
            out = _sync(decide(net, sub, pl, gl))
            c = time.perf_counter()
            actions = np.asarray(out[4], dtype=np.float64)
            d = time.perf_counter()
            done, rew = env.step(actions)
            obs = env.observe()
            f = time.perf_counter()
            tm["h2d_s"] += b - a
            tm["policy_s"] += c - b
            tm["d2h_s"] += d - c
            tm["env_s"] += f - d
            if args.host_rollout:  # keep the observations on the host (NumPy)
                steps.append((obs_np[0], obs_np[1], *out[:4], rew, done))
            else:
                steps.append((pl, gl, *out[:4], rew, done))
            live_iter.append(int(env.fleet_counts().sum()))
        cols = list(zip(*steps, strict=True))
        steps.clear()
        if args.host_rollout:
            a = time.perf_counter()
            planets_d, globals_d = _sync(
                jax.device_put((np.stack(cols[0]), np.stack(cols[1])))
            )
            tm["h2d_s"] += time.perf_counter() - a
        else:
            planets_d, globals_d = jnp.stack(cols[0]), jnp.stack(cols[1])
        r = Rollout(
            planets=planets_d,
            globals_=globals_d,
            target=jnp.stack(cols[2]),
            frac=jnp.stack(cols[3]),
            logp=jnp.stack(cols[4]),
            value=jnp.stack(cols[5]),
            reward=jnp.asarray(np.stack(cols[6]), F32),
            done=jnp.asarray(np.stack(cols[7])),
        )
        del cols
        v_last = v_last_fn(net, *jax.device_put(obs))
        _sync((r, v_last))
        t1 = time.perf_counter()
        if it == 0:
            rollout_peak = peak_memory_mb()
        key, sub = jax.random.split(key)
        net, opt_state, loss = update(net, opt_state, r, v_last, sub)
        _sync((net, loss))
        t2 = time.perf_counter()
        row = {
            "rollout_s": t1 - t0,
            "update_s": t2 - t1,
            **tm,
            "xfer_s": tm["h2d_s"] + tm["d2h_s"],
            "loss": float(loss),
        }
        if it:
            rows.append(row)
            fleets_trace.extend(live_iter)
        logger.info("rust iter %d: %s", it, {k_: round(v, 3) for k_, v in row.items()})
    return rows, {
        "rollout_peak_memory_mb": rollout_peak,
        "fleets_per_turn": fleets_trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--impl", choices=("rust", "jax_game", "jax_pool"), required=True
    )
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--chunk", type=int, default=32, help="K turns per chunk")
    parser.add_argument("--cap", type=int, default=2048, help="jax_game: base slots")
    parser.add_argument("--pool-frac", type=float, default=1.0, help="jax_pool: x S")
    parser.add_argument("--mean-peak", type=float, default=761.0)
    parser.add_argument("--margin", type=float, default=1.3)
    parser.add_argument("--threads", type=int, default=16, help="rust threads")
    parser.add_argument(
        "--host-rollout",
        action="store_true",
        help="rust: keep per-turn observations on the host and send the rollout "
        "once (avoids GPU memory fragmentation at 4,096 games)",
    )
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=Hyper.epochs)
    parser.add_argument("--minibatch", type=int, default=Hyper.minibatch)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.rollout % args.chunk:
        raise ValueError("--rollout must be a multiple of --chunk")

    h = Hyper(epochs=args.epochs, minibatch=args.minibatch)
    s_full = round(args.mean_peak * args.games * args.margin)
    if args.impl == "rust":
        name = f"rust_g{args.games}"
        base = 0
    elif args.impl == "jax_game":
        name = f"jax_game_g{args.games}_k{args.chunk}"
        base = args.cap
    else:
        base = max(64, round(s_full * args.pool_frac))
        name = f"jax_pool{args.pool_frac:g}_g{args.games}_k{args.chunk}"
    out: Path = args.out or OUT_DIR / f"ppo_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    with GpuSampler() as gpu:
        if args.impl == "rust":
            rows, extra = run_rust(args, h)
        else:
            impl = GAME if args.impl == "jax_game" else POOL_IMPL
            rows, extra = run_jax(args, h, impl, base)
    total = [r["rollout_s"] + r["update_s"] for r in rows]
    med = statistics.median(total)
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    summary: dict[str, Any] = {
        "impl": args.impl,
        "games": args.games,
        "chunk": args.chunk if args.impl != "rust" else None,
        "pool_frac": args.pool_frac if args.impl == "jax_pool" else None,
        "pool_full": s_full,
        "threads": args.threads if args.impl == "rust" else None,
        "host_rollout": args.host_rollout if args.impl == "rust" else None,
        "rollout": args.rollout,
        "hyper": h.__dict__,
        "params": num_params(Policy(jax.random.PRNGKey(1))),
        "iteration_s": med,
        "steps_per_s": args.games * args.rollout / med,
        "median": {k: statistics.median(r[k] for r in rows) for k in keys},
        "peak_memory_mb": peak_memory_mb(),
        "gpu_util_mean": gpu.mean(),
        "wall_s": time.perf_counter() - t_start,
        **extra,
        "iters": rows,
        "machine": machine_info(),
    }
    out.write_text(json.dumps(summary, indent=1))
    logger.info(
        "%s: median iteration %.2f s, peak memory %s MB -> %s",
        name,
        med,
        summary["peak_memory_mb"],
        out,
    )


if __name__ == "__main__":
    main()
