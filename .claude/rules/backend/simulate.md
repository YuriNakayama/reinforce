---
paths:
  - "backend/simulate/**"
---

# Simulator Rules (`backend/simulate/**`)

`backend/simulate/` holds the simulators, one package per competition. Simulators exist so training can run fast **without drifting from the official rules**: every fast port is validated against a reference that is bit-identical to the official engine.

## Layout

```
backend/simulate/
  <competition>/         Python name of the competition (orbit_wars)
    python/              Reference simulator: the official rules, driven by a Scenario
    kaggle/              Official engine runner: plays episodes, records states + actions
    jax/                 JAX port (jit + vmap): env.py (interface, no fleet cap),
                         pool.py (fleets of all games in one pool), rollout.py
                         (training: chunks of turns, overflowed chunk rerun on 2x pool)
    rust/                Rust port: Cargo crate built with maturin into `orbit_wars_rs`
                         (`uv sync --group orbit-wars-rust`, needs cargo on PATH)
    bench_policy.py      Benchmark load policy + reference batch (auto-reset order)
    bench.py             Throughput CLI (`python -m simulate.orbit_wars.bench`)
```

- `simulate/<competition>/` imports only itself. Nothing here imports another competition, `backend/src/` or `backend/pipeline/`.
- The official engine (`kaggle-environments`, heavy) is a per-competition dependency group, pinned to the version the reference was checked against. Tests that need it use `pytest.importorskip`.

## Contract every implementation follows

| Rule | Why |
|---|---|
| Every implementation's entry point is `env.py` with the same functions on the reference types: `reset(scenario, config=None)`, `step(scenario, state, actions, config=None)`, `step_many(scenario, states, actions_list, config=None)`. Implementation-specific options are keyword-only (e.g. JAX `dtype=`); fast native / array paths are extra functions | Implementations are interchangeable in the parity checks and in training code |
| `step(scenario, state, actions) -> state` is a pure function; the next state depends only on these three | Any recorded turn can be replayed in isolation (transition check) |
| No RNG inside the environment. Everything that does not depend on actions (map, comet schedule, …) comes from a **Scenario** built once from the seed | Ports never have to reproduce Python's RNG |
| `state` holds exactly the official observation's information; anything precomputed is rebuilt from scenario + state inside `step` | Loading a recorded state fully determines the next one |
| Framework duties the official engine hides (step counter, termination) are explicit | They are easy to lose silently when the framework is stripped |
| Fixed-capacity ports (JAX) declare their limits in one place and flag overflow instead of dropping silently; the interface and the training driver rerun with a larger capacity, so no game is ever played under a cap | Overflow is a parity failure, not a rule change |

## Parity requirements

| Implementation | Must match | Checked by |
|---|---|---|
| `python/` (reference) | The official engine **bit for bit** (initial state, scenario, every transition, full replays) | e2e test against `kaggle/` recordings |
| Fast ports (`jax/`, `rust/`) | The official engine on every discrete value (owners, ship counts, which objects exist, step, done, rewards); floats within a recorded error | Parity checks in the competition package: 1) transition from each recorded state, 2) full replay of recorded actions, 3) outcomes of the same deterministic policies |

A discrete mismatch far from any decision boundary is a bug (fail). A mismatch caused by a value within floating-point error of a threshold is a numerical flip; report its rate rather than fail. Rust ports in float64 aim for bit-identical results.

## Tests

- `backend/tests/unit/simulate/<competition>/` — small rule checks, port vs reference without the official engine.
- `backend/tests/e2e/simulate/<competition>/` — parity against the official engine (`uv run --with kaggle-environments==<pin> pytest ...`).
- Parity and speed studies are run from a study case (`backend/pipeline/<competition>/simulator/case<N>/`); their result JSON goes to that case's `output/`, not to `docs/`.
