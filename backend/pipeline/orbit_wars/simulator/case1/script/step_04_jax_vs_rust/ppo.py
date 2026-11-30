"""Experiments 4-3 / 4-4: throughput of a whole PPO self-play loop.

  --impl jax   environment (JAX float64, vmap) and policy in one jit on the GPU
  --impl rust  environment on the CPU (Rust batch, rayon), policy on the GPU;
               observations go to the GPU and actions come back every step.
               `--overlap` splits the games in two halves so the CPU steps one
               half while the GPU decides for the other.

One iteration = a rollout of `--rollout` turns of `--games` games (both players
act with the same policy) + `--epochs` PPO epochs over minibatches of
`--minibatch` samples. The first iteration compiles and is not timed; the
median of `--iters` timed iterations is reported with its breakdown.

    uv sync --group orbit-wars-rust   # (and --group cuda on the pod)
    M=pipeline.orbit_wars.simulator.case1.script.step_04_jax_vs_rust.ppo
    uv run python -m $M --impl jax --games 4096 --f-max 512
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

from pipeline.orbit_wars.simulator.case1.script.step_04_jax_vs_rust.model import (
    F32,
    FRACTIONS,
    N_TARGETS,
    Policy,
    decode_obs,
    decode_state,
    num_params,
    observe,
)
from simulate.orbit_wars.bench import machine_info
from simulate.orbit_wars.bench_policy import load_pool
from simulate.orbit_wars.jax import batch as jb
from simulate.orbit_wars.jax.env import array_step
from simulate.orbit_wars.python.env import Config

logger = logging.getLogger(__name__)

Array = jax.Array
STEP = "step_04_jax_vs_rust"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT_DIR: Path = CASE_DIR / "output" / STEP
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)
CONFIG = Config()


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


# --- policy evaluation ------------------------------------------------------------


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


# --- JAX environment with given actions (auto-reset as in jax/batch.py) -----------


def env_step(
    pool: jb.Pool, c: jb.Carry, target: Array, frac: Array
) -> tuple[jb.Carry, Array, Array]:
    """One turn with the policy's choices -> (carry, done (B,), rewards (B, 2))."""
    k = pool.initial.step.shape[0]
    sc = jax.tree.map(lambda x: x[c.scenario_index], pool.scenarios)
    acts = jax.vmap(lambda s, t, f: decode_state(s, t, f, jnp.float64))(
        c.states, target, frac
    )
    nxt = jax.vmap(lambda a, s, x: array_step(a, s, x, CONFIG, jnp.float64))(
        sc, c.states, acts
    )
    done = nxt.done
    order = jnp.cumsum(done.astype(jnp.int32)) - 1
    new_idx = (c.cursor + order) % k
    init = jax.tree.map(lambda x: x[new_idx], pool.initial)

    def pick(a: Array, b: Array) -> Array:
        return jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)

    carry = jb.Carry(
        states=jax.tree.map(pick, init, nxt),
        scenario_index=jnp.where(done, new_idx, c.scenario_index),
        episode=c.episode + done.astype(jnp.uint32),
        cursor=(c.cursor + done.sum().astype(jnp.int32)) % k,
        seed=c.seed,
    )
    rewards = jnp.where(done[:, None], nxt.rewards, 0).astype(F32)
    return carry, done, rewards


def jax_rollout(
    net: Policy, pool: jb.Pool, c: jb.Carry, key: Array, length: int
) -> tuple[jb.Carry, Rollout, Array]:
    def body(carry: tuple[jb.Carry, Array], _: None) -> tuple[Any, Any]:
        cc, kk = carry
        kk, sub = jax.random.split(kk)
        planets, globals_ = observe(cc.states)
        target, frac, logp, value = act(net, sub, planets, globals_)
        cc, done, reward = env_step(pool, cc, target, frac)
        return (cc, kk), (planets, globals_, target, frac, logp, value, reward, done)

    (c, key), out = jax.lax.scan(body, (c, key), None, length=length)
    return c, Rollout(*out), key


# --- PPO update ---------------------------------------------------------------------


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


# --- GPU utilization sampler ----------------------------------------------------------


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


# --- the two loops ------------------------------------------------------------------


def _sync(x: Any) -> Any:
    return jax.block_until_ready(x)  # type: ignore[no-untyped-call]


def run_jax(args: argparse.Namespace, h: Hyper) -> list[dict[str, float]]:
    jb.enable("f64")
    pool = jb.make_pool(load_pool(args.pool), "f64", f_max=args.f_max)
    carry = jb.init_carry(pool, args.games, seed=0)
    key = jax.random.PRNGKey(0)
    net = Policy(jax.random.PRNGKey(1))
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(h.lr))
    opt_state = opt.init(eqx.filter(net, eqx.is_array))
    update = make_update(h, opt)
    rollout = eqx.filter_jit(jax_rollout, donate="none")
    policy_only = eqx.filter_jit(
        lambda n, r, k: jax.lax.map(
            lambda x: act(n, k, x[0], x[1])[3], (r.planets, r.globals_)
        )
    )
    v_last_fn = eqx.filter_jit(last_value)
    rows = []
    for it in range(args.iters + 1):
        t0 = time.perf_counter()
        carry, r, key = rollout(net, pool, carry, key, args.rollout)
        _sync((carry, r))
        t1 = time.perf_counter()
        v_last = v_last_fn(net, *observe(carry.states))
        key, sub = jax.random.split(key)
        net, opt_state, loss = update(net, opt_state, r, v_last, sub)
        _sync((net, loss))
        t2 = time.perf_counter()
        _sync(policy_only(net, r, sub))  # the policy's share of the rollout
        t3 = time.perf_counter()
        row = {
            "rollout_s": t1 - t0,
            "update_s": t2 - t1,
            "policy_s": t3 - t2,
            "env_s": (t1 - t0) - (t3 - t2),
            "loss": float(loss),
        }
        if it:  # the first iteration compiles
            rows.append(row)
        logger.info("jax iter %d: %s", it, {k: round(v, 3) for k, v in row.items()})
    return rows


def run_rust(args: argparse.Namespace, h: Hyper) -> list[dict[str, float]]:
    from simulate.orbit_wars.rust.env import make_batch

    pool = load_pool(args.pool)
    halves = 2 if args.overlap else 1
    if args.games % halves:
        raise ValueError("--overlap needs an even --games")
    envs = [
        make_batch(pool, args.games // halves, seed=i, threads=args.threads)
        for i in range(halves)
    ]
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
    rows = []
    obs = [e.observe() for e in envs]
    for it in range(args.iters + 1):
        t: dict[str, float] = dict.fromkeys(
            ("env_s", "h2d_s", "policy_s", "d2h_s"), 0.0
        )
        steps: list[list[tuple[Any, ...]]] = [[] for _ in envs]
        t0 = time.perf_counter()
        for _ in range(args.rollout):
            if args.overlap:  # dispatch both halves, then step each on the CPU
                pending = []
                for i in range(halves):
                    key, sub = jax.random.split(key)
                    pl, gl = jax.device_put(obs[i])
                    pending.append((pl, gl, decide(net, sub, pl, gl)))
                for i, e in enumerate(envs):
                    pl, gl, out = pending[i]
                    actions = np.asarray(out[4], dtype=np.float64)
                    done, rew = e.step(actions)
                    steps[i].append((pl, gl, *out[:4], rew, done))
                    obs[i] = e.observe()
                continue
            e = envs[0]
            a = time.perf_counter()
            pl, gl = _sync(jax.device_put(obs[0]))
            b = time.perf_counter()
            key, sub = jax.random.split(key)
            out = _sync(decide(net, sub, pl, gl))
            c = time.perf_counter()
            actions = np.asarray(out[4], dtype=np.float64)
            d = time.perf_counter()
            done, rew = e.step(actions)
            obs[0] = e.observe()
            f = time.perf_counter()
            t["h2d_s"] += b - a
            t["policy_s"] += c - b
            t["d2h_s"] += d - c
            t["env_s"] += f - d
            steps[0].append((pl, gl, *out[:4], rew, done))
        rollouts = []
        r = None  # drop the previous iteration's rollout before building this one
        for i, seq in enumerate(steps):
            cols = list(zip(*seq, strict=True))
            seq.clear()  # the per-step device arrays are freed once stacked
            r = Rollout(
                planets=jnp.stack(cols[0]),
                globals_=jnp.stack(cols[1]),
                target=jnp.stack(cols[2]),
                frac=jnp.stack(cols[3]),
                logp=jnp.stack(cols[4]),
                value=jnp.stack(cols[5]),
                reward=jnp.asarray(np.stack(cols[6]), F32),
                done=jnp.asarray(np.stack(cols[7])),
            )
            del cols
            rollouts.append((r, v_last_fn(net, *jax.device_put(obs[i]))))
        if len(rollouts) == 1:
            r, v_last = rollouts[0]
        else:
            r = jax.tree.map(
                lambda *x: jnp.concatenate(x, axis=1), *[x[0] for x in rollouts]
            )
            v_last = jnp.concatenate([x[1] for x in rollouts])
        rollouts.clear()
        _sync((r, v_last))
        t1 = time.perf_counter()
        key, sub = jax.random.split(key)
        net, opt_state, loss = update(net, opt_state, r, v_last, sub)
        _sync((net, loss))
        t2 = time.perf_counter()
        row = {"rollout_s": t1 - t0, "update_s": t2 - t1, **t, "loss": float(loss)}
        if args.overlap:
            for k_ in ("env_s", "h2d_s", "policy_s", "d2h_s"):
                row.pop(k_)
        if it:
            rows.append(row)
        logger.info("rust iter %d: %s", it, {k: round(v, 3) for k, v in row.items()})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("jax", "rust"), required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--threads", type=int, default=0, help="rust; 0 = all")
    parser.add_argument("--f-max", type=int, default=256, help="jax fleet capacity")
    parser.add_argument("--overlap", action="store_true", help="rust: two halves")
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=Hyper.epochs)
    parser.add_argument("--minibatch", type=int, default=Hyper.minibatch)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

    h = Hyper(epochs=args.epochs, minibatch=args.minibatch)
    name = f"ppo_{args.impl}{'_overlap' if args.overlap else ''}_g{args.games}"
    out: Path = args.out or OUT_DIR / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with GpuSampler() as gpu:
        rows = (run_jax if args.impl == "jax" else run_rust)(args, h)
    total = [r["rollout_s"] + r["update_s"] for r in rows]
    med = statistics.median(total)
    env_steps = args.games * args.rollout
    summary: dict[str, Any] = {
        "impl": args.impl,
        "overlap": args.overlap,
        "games": args.games,
        "threads": args.threads,
        "f_max": args.f_max,
        "rollout": args.rollout,
        "hyper": h.__dict__,
        "params": num_params(Policy(jax.random.PRNGKey(1))),
        "fractions": FRACTIONS,
        "n_targets": N_TARGETS,
        "env_steps_per_iter": env_steps,
        "steps_per_s": env_steps / med,
        "median": {k: statistics.median(r[k] for r in rows) for k in rows[0]},
        "gpu_util_mean": gpu.mean(),
        "iters": rows,
        "machine": machine_info(),
    }
    out.write_text(json.dumps(summary, indent=1))
    logger.info(
        "%s games=%d: %.0f env steps/s (median iteration %.2f s) -> %s",
        name,
        args.games,
        summary["steps_per_s"],
        med,
        out,
    )


if __name__ == "__main__":
    main()
