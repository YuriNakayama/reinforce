"""Environment-throughput benchmark (stage A of the speed study).

    # scenario pool (generation is timed and logged)
    python -m simulate.orbit_wars.bench pool --seeds 0:1024 --workers 8 \
        --out ../data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json

    # steps/s per implementation, batch size, threads and fleet load
    python -m simulate.orbit_wars.bench run --impl rust --games 1,64,1024 \
        --threads 1,4,0 --pool <pool.json> \
        --out pipeline/orbit_wars/simulator/case1/output/<step>/rust.json
    python -m simulate.orbit_wars.bench run --impl jax --dtype f32 --threads 1,0 ...
    python -m simulate.orbit_wars.bench run --impl python --threads 1,8 ...

A step is one turn of one game; B games advanced one turn count as B. Every
implementation plays the benchmark load policy (`bench_policy`) inside itself,
so no policy network is timed.

Protocol, identical for every implementation: `--warmup` untimed turns (JAX
compiles first, timed separately as `compile_s`), then `--repeats` timed runs
of `--steps` turns that continue from the warm-up state; the median run is
reported. Fleet / episode statistics are counted inside each implementation
(after each turn, before finished games reset) over the timed runs only.
Throughput depends on the episode phase (early turns have few fleets), so keep
`--steps` at least one episode (499 turns).

Each rust / jax condition runs in a fresh process, so `peak_rss_mb` is that
condition's peak and JAX's CPU threads can be set (`--threads 1`: one XLA
thread, `0`: XLA default). For python, `--threads` is the number of worker
processes, each owning a slice of the games for the whole condition, and
`peak_rss_mb` sums the workers' peaks. Results are rewritten to `--out` after
every condition.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

from simulate.orbit_wars.bench_policy import (
    LOAD_LEVELS,
    ReferenceBatch,
    build_pool,
    load_pool,
    save_pool,
)
from simulate.orbit_wars.python.env import Config

log = logging.getLogger(__name__)

EPISODE_TURNS = Config().episode_steps - 1  # turns in a full-length episode
JAX_SINGLE_THREAD_FLAGS = (
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)


@dataclass
class Spec:
    impl: str
    dtype: str
    games: int
    threads: int
    load: str
    steps: int  # turns per timed run
    warmup: int  # untimed turns before the first timed run
    repeats: int
    pool_path: str
    seed: int = 0
    f_max: int = 256  # JAX fleet capacity


@dataclass
class Result:
    impl: str
    dtype: str
    games: int
    threads: int  # rust: threads used; python: processes; jax: 1 or 0 (XLA default)
    load: str
    steps: int
    warmup: int
    repeats: list[float]  # steps/s of each timed run
    steps_per_s: float  # median
    compile_s: float | None = None
    fleets_mean: float = 0.0
    fleets_max: int = 0
    episodes: int = 0
    overflow_turns: int = 0
    peak_rss_mb: float = 0.0
    device_peak_mb: float | None = None
    f_max: int | None = None  # JAX fleet capacity
    extra: dict[str, Any] = field(default_factory=dict)


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def _result(spec: Spec, times: list[float], **kw: Any) -> Result:
    n = spec.games * spec.steps
    return Result(
        impl=spec.impl,
        dtype=spec.dtype,
        games=spec.games,
        threads=kw.pop("threads", spec.threads),
        load=spec.load,
        steps=spec.steps,
        warmup=spec.warmup,
        repeats=[n / t for t in times],
        steps_per_s=n / statistics.median(times),
        **kw,
    )


# --- rust / jax: one fresh process per condition ----------------------------------


def _bench_rust(spec: Spec) -> Result:
    from simulate.orbit_wars.rust.env import make_batch

    thr = LOAD_LEVELS[spec.load]
    b = make_batch(
        load_pool(Path(spec.pool_path)), spec.games, spec.seed, threads=spec.threads
    )
    for _ in range(spec.warmup):
        b.step_load(thr)
    b.reset_stats()
    times = []
    for _ in range(spec.repeats):
        t0 = time.perf_counter()
        for _ in range(spec.steps):
            b.step_load(thr)
        times.append(time.perf_counter() - t0)
    turns, episodes, fleet_sum, fleet_max = b.stats()
    return _result(
        spec,
        times,
        threads=b.num_threads,
        fleets_mean=fleet_sum / turns,
        fleets_max=fleet_max,
        episodes=episodes,
        peak_rss_mb=_peak_rss_mb(),
    )


def _bench_jax(spec: Spec) -> Result:
    import jax
    import jax.numpy as jnp

    from simulate.orbit_wars.jax import batch as jb

    jp = jb.make_pool(load_pool(Path(spec.pool_path)), spec.dtype, f_max=spec.f_max)
    carry = jb.init_carry(jp, spec.games, spec.seed)
    thr = jnp.uint32(LOAD_LEVELS[spec.load])
    t0 = time.perf_counter()
    run = (
        jb.compiled_run(Config(), spec.dtype, spec.steps)
        .lower(jp, carry, thr)
        .compile()
    )
    compile_s = time.perf_counter() - t0
    if spec.warmup:  # exactly `warmup` turns, like the other implementations
        warm = jb.compiled_run(Config(), spec.dtype, spec.warmup)
        carry, _ = warm(jp, carry, thr)
        jax.block_until_ready(carry)  # type: ignore[no-untyped-call]
    agg: dict[str, Any] = {
        "episodes": 0,
        "fleet_sum": 0.0,
        "fleet_max": 0,
        "overflow": 0,
    }
    times = []
    for _ in range(spec.repeats):
        t0 = time.perf_counter()
        carry, totals = run(jp, carry, thr)
        jax.block_until_ready((carry, totals))  # type: ignore[no-untyped-call]
        times.append(time.perf_counter() - t0)
        agg["episodes"] += int(totals["episodes"])
        agg["fleet_sum"] += float(totals["fleet_sum"])
        agg["fleet_max"] = max(agg["fleet_max"], int(totals["fleet_max"]))
        agg["overflow"] += int(totals["overflow"])
    if agg["overflow"]:
        log.warning("jax: %d game-turns hit f_max (parity lost there)", agg["overflow"])
    dev = jax.devices()[0]
    stats = dev.memory_stats() if hasattr(dev, "memory_stats") else None
    peak = (stats or {}).get("peak_bytes_in_use")
    return _result(
        spec,
        times,
        compile_s=compile_s,
        fleets_mean=agg["fleet_sum"] / (spec.games * spec.steps * spec.repeats),
        fleets_max=agg["fleet_max"],
        episodes=agg["episodes"],
        overflow_turns=agg["overflow"],
        peak_rss_mb=_peak_rss_mb(),
        device_peak_mb=peak / 2**20 if peak else None,
        f_max=spec.f_max,
        extra={
            "device": str(dev),
            "platform": dev.platform,
            "xla_flags": os.environ.get("XLA_FLAGS", ""),
        },
    )


def _set_env(env: dict[str, str]) -> None:
    os.environ.update(env)


def _in_fresh_process(spec: Spec) -> Result:
    env = {}
    if spec.impl == "jax":
        if spec.threads not in (0, 1):
            raise ValueError("jax --threads: 1 (one XLA thread) or 0 (XLA default)")
        if spec.threads == 1:
            env["XLA_FLAGS"] = JAX_SINGLE_THREAD_FLAGS
    fn = _bench_rust if spec.impl == "rust" else _bench_jax
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        1, mp_context=ctx, initializer=_set_env, initargs=(env,)
    ) as ex:
        return ex.submit(fn, spec).result()


# --- python: worker processes own their games for the whole condition -------------


def _python_worker(conn: Connection, spec: Spec, games: int, offset: int) -> None:
    """Serve ("run", turns) -> seconds, ("reset",) and ("stats",) -> (totals, rss)."""
    b = ReferenceBatch(
        load_pool(Path(spec.pool_path)), games, spec.seed, slot_offset=offset
    )
    thr = LOAD_LEVELS[spec.load]
    while True:
        msg = conn.recv()
        try:
            if msg[0] == "run":
                t0 = time.perf_counter()
                for _ in range(msg[1]):
                    b.step_load(thr)
                conn.send(time.perf_counter() - t0)
            elif msg[0] == "reset":
                b.totals = type(b.totals)()
                conn.send(None)
            elif msg[0] == "stats":
                conn.send((asdict(b.totals), _peak_rss_mb()))
            else:  # "stop": no reply
                return
        except Exception as e:  # report instead of leaving the parent waiting
            conn.send(e)
            return


def _bench_python(spec: Spec) -> Result:
    """A run's time is its slowest worker's loop (start-up, pool loading excluded)."""
    workers = max(1, min(spec.threads or (os.cpu_count() or 1), spec.games))
    split = [spec.games // workers + (i < spec.games % workers) for i in range(workers)]
    offsets = [sum(split[:i]) for i in range(workers)]
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for n, off in zip(split, offsets, strict=True):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_python_worker, args=(child, spec, n, off))
        p.start()
        child.close()  # a dead worker then raises EOFError here instead of hanging
        conns.append(parent)
        procs.append(p)

    def ask(msg: tuple[Any, ...]) -> list[Any]:
        for c in conns:
            c.send(msg)
        out = [c.recv() for c in conns]
        for o in out:
            if isinstance(o, Exception):
                raise RuntimeError("python bench worker failed") from o
        return out

    try:
        if spec.warmup:
            ask(("run", spec.warmup))
        ask(("reset",))
        times = [max(ask(("run", spec.steps))) for _ in range(spec.repeats)]
        stats = ask(("stats",))
    finally:
        for c in conns:
            try:
                c.send(("stop",))
            except OSError:  # worker already gone
                pass
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
    totals = [s[0] for s in stats]
    turns = sum(t["turns"] for t in totals)
    return _result(
        spec,
        times,
        threads=workers,
        fleets_mean=sum(t["fleet_sum"] for t in totals) / turns,
        fleets_max=max(t["fleet_max"] for t in totals),
        episodes=sum(t["episodes"] for t in totals),
        peak_rss_mb=sum(s[1] for s in stats),
        extra={"note": "workers > 1: resets draw scenarios per worker (bench_policy)"},
    )


def run_condition(spec: Spec) -> Result:
    if spec.impl == "python":
        return _bench_python(spec)
    return _in_fresh_process(spec)


# --- environment record --------------------------------------------------------


def _cmd(args: Sequence[str]) -> str:
    try:
        out = subprocess.run(list(args), capture_output=True, text=True, check=False)
    except OSError:
        return ""
    return out.stdout.strip()


def machine_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "git_commit": _cmd(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(
            _cmd(["git", "status", "--porcelain", "--untracked-files=no"])
        ),
    }
    if sys.platform == "darwin":
        info["cpu"] = _cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    else:
        cpuinfo = Path("/proc/cpuinfo")
        lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
        names = (
            ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("model name")
        )
        info["cpu"] = next(names, "")
    info["gpu"] = _cmd(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    )
    try:
        import orbit_wars_rs

        info["rust_build"] = orbit_wars_rs.build_profile()
    except ImportError:
        pass
    try:
        import jax

        info["jax"] = jax.__version__
    except ImportError:
        pass
    return info


# --- CLI -------------------------------------------------------------------------


def _ints(spec: str) -> list[int]:
    return [int(x) for x in spec.split(",") if x]


def _seeds(spec: str) -> list[int]:
    a, b = spec.split(":")
    return list(range(int(a), int(b)))


def cmd_pool(ns: argparse.Namespace) -> None:
    seeds = _seeds(ns.seeds)
    t0 = time.perf_counter()
    pool = build_pool(seeds, ns.workers)
    dt = time.perf_counter() - t0
    save_pool(Path(ns.out), pool)
    log.info(
        "%d scenarios in %.1f s with %d workers (%.3f s/scenario/worker) -> %s",
        len(pool),
        dt,
        ns.workers,
        dt * max(ns.workers, 1) / len(pool),
        ns.out,
    )


def cmd_run(ns: argparse.Namespace) -> None:
    if ns.steps < EPISODE_TURNS:
        log.warning(
            "--steps %d < one episode (%d turns): steps/s depends on the phase",
            ns.steps,
            EPISODE_TURNS,
        )
    pool_path = Path(ns.pool)
    pool_size = len(json.loads(pool_path.read_text()))
    out = Path(ns.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "machine": machine_info(),
        "pool": {"path": str(pool_path), "size": pool_size},
        "load_levels": LOAD_LEVELS,
        "results": [],
    }
    conditions = [
        (load, games, threads, f_max)
        for load in ns.load.split(",")
        for games in _ints(ns.games)
        for threads in _ints(ns.threads)
        for f_max in (_ints(ns.f_max) if ns.impl == "jax" else [256])
    ]
    for load, games, threads, f_max in conditions:
        spec = Spec(
            impl=ns.impl,
            dtype=ns.dtype if ns.impl == "jax" else "f64",
            games=games,
            threads=threads,
            load=load,
            steps=ns.steps,
            warmup=ns.steps if ns.warmup is None else ns.warmup,
            repeats=ns.repeats,
            pool_path=str(pool_path),
            f_max=f_max,
        )
        try:
            r = run_condition(spec)
        except Exception as e:  # e.g. device out of memory at a large batch
            if not ns.keep_going:
                raise
            log.warning("failed: %s: %s", spec, e)
            record["results"].append({**asdict(spec), "error": repr(e)[:2000]})
            out.write_text(json.dumps(record, indent=1))
            continue
        record["results"].append(asdict(r))
        out.write_text(json.dumps(record, indent=1))
        log.info(
            "%s/%s load=%s games=%d threads=%d f_max=%s: %.0f steps/s "
            "(fleets %.1f, max %d, overflow %d, rss %.0f MB, device %s MB%s)",
            r.impl,
            r.dtype,
            load,
            games,
            r.threads,
            r.f_max,
            r.steps_per_s,
            r.fleets_mean,
            r.fleets_max,
            r.overflow_turns,
            r.peak_rss_mb,
            f"{r.device_peak_mb:.0f}" if r.device_peak_mb else "-",
            f", compile {r.compile_s:.1f}s" if r.compile_s else "",
        )
    log.info("wrote %s", out)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(prog="python -m simulate.orbit_wars.bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool", help="generate and save a scenario pool")
    p.add_argument("--seeds", default="0:1024", help="a:b, half-open")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run", help="measure steps/s")
    r.add_argument("--impl", choices=("python", "jax", "rust"), required=True)
    r.add_argument("--dtype", choices=("f64", "f32"), default="f64", help="JAX only")
    r.add_argument("--games", default="1,64,1024")
    r.add_argument(
        "--threads",
        default="0",
        help="rust: threads, python: processes (0 = all cores); jax: 1 or 0",
    )
    r.add_argument(
        "--load", default="standard", help=f"comma list of {sorted(LOAD_LEVELS)}"
    )
    r.add_argument(
        "--steps", type=int, default=EPISODE_TURNS, help="turns per timed run"
    )
    r.add_argument(
        "--warmup", type=int, default=None, help="untimed turns (default: --steps)"
    )
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--f-max", default="256", help="JAX fleet capacity, comma list")
    r.add_argument(
        "--keep-going",
        action="store_true",
        help="record a failed condition (e.g. out of memory) and continue",
    )
    r.add_argument("--pool", required=True)
    r.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    {"pool": cmd_pool, "run": cmd_run}[ns.cmd](ns)


if __name__ == "__main__":
    main()
