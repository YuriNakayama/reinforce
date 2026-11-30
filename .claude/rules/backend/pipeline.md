---
paths:
  - "backend/pipeline/**"
---

# Experiment Pipeline Rules (`backend/pipeline/**`)

`backend/pipeline/` holds the **experiments**. A case may import from `backend/simulate/` (simulators) and `backend/src/` (competition-agnostic tooling) freely, but **never from another case** — every case is an independent, reproducible hypothesis test.

## Competition / family / case layout

```
backend/pipeline/
  <competition>/       Kaggle competition (orbit_wars) or gymnasium for non-competition work
    <family>/          method group: reinforce | rulebase | search | imitation | evolution
      case<N>/         one experiment variant
        README.md      what this case tests and what changed vs the previous case
        config.yaml    every hyper-parameter, seed list, env id — nothing hardcoded in .py
        env.py         make_env() -> Gymnasium env or a simulator from backend/simulate/
        policy.py      network definitions
        train.py       python -m pipeline.<competition>.<family>.case<N>.train [--config PATH]
        evaluate.py    fixed-seed evaluation of a checkpoint
```

- **competition** = the environment's origin. Use the competition's Python name (`orbit_wars`, underscores); `docs/` and `data/` use the Kaggle slug (`orbit-wars`).
- **family** = the method group: `reinforce` (reinforcement learning), `rulebase` (hand-written rules), `search` (simulator lookahead), `imitation` (learning from replays), `evolution` (evolutionary parameter search). Add a new family directory when the method group changes (reinforce vs rulebase), not when the algorithm or a hyper-parameter changes. The specific algorithm (PPO, DQN, …) is part of a case and is stated in its README / config; switching algorithms within reinforcement learning is a new case.
- **case** = one concrete, reproducible variant. Cases are append-only: `case1`, `case2`, … A case is the historical record of an experiment, so **do not rewrite an old case in place** once results are recorded in `docs/experiment/` (or in a study case's `report/`) — create the next case instead.
- `case1` of every training `<competition>/<family>` is the **smoke baseline**: smallest env, runs end-to-end on a laptop CPU in under a minute. It exists so that CI and the RunPod onstart have a target that proves the plumbing before any GPU is rented.

Studies that are not a training case (e.g. family `simulator`: simulator parity / speed) use a **study case** layout instead. The case is split into *verifications* (検証: one hypothesis → one action) and their *experiments* (実験):

```
      case<N>/
        script/step_NN_<name>/   minimal scripts that reproduce verification NN
                                 (python -m pipeline.<competition>.<family>.case<N>.script.step_NN_<name>.<module>);
                                 no code shared across steps — duplicate if needed
        report/00_plan.md        the plan: purpose, verifications (action / trade-off / hypothesis / experiments)
        report/99_main_report.md all verification results merged
        report/step_NN_<name>/   reproduction steps and results of verification NN (no run logs)
        output/step_NN_<name>/   result data needed to check verification NN — DVC-managed, git-ignored
```

- A study case's plan and results live in its `report/`, not in `docs/experiment/`.
- Inputs shared by steps (e.g. scenario pools) stay in `data/` under the same competition / family / case path (`data/processed/scenarios/orbit-wars/simulator/case1/`).
- Tests for `script/` go under `backend/tests/` like any other pipeline code.

## Run directory contract

`train.py` reads `REINFORCE_RUN_DIR` (absolute path, injected by the GPU onstart) and falls back to `data/output/models/<competition>/<family>/<case>/runs/<run_id>/` locally. It must write:

| File | When | Purpose |
|---|---|---|
| `config.resolved.yaml` | at start | The exact config used, with defaults filled in |
| `metrics.json` | every update | Append-only list of scalars: step, wall_clock, train_return, eval_return, loss terms |
| `checkpoint_latest.*` | every N updates | Resume point. **Training must resume from it if it exists** |
| `best.*` | when eval improves | Best weights so far; streamed to `REINFORCE_BEST_S3_PREFIX` when set |
| `eval/seed<K>.json` | every eval | Per-seed returns so variance is inspectable |

The onstart scripts and `dev/runpod status` parse `metrics.json`; keep its schema flat.

## Long-running training

Assume the run **can fail or be preempted at any moment**:

- Checkpoint on a wall-clock interval (default 10 min), not only on epoch boundaries.
- Emit a progress marker (`progress.mark(step)`) at least every 5 minutes — the RunPod watcher kills a pod that is silent for 15 minutes.
- Never depend on state that lives only in the container; the run directory is on the persistent volume.

## Evaluation discipline

- Report the **fixed-seed evaluation**, never the training-batch return, as the headline number.
- **≥ 3 seeds** before drawing a conclusion. Record mean and per-seed values.
- Compare against a fixed baseline from the same competition and family (`case1` unless the hypothesis says otherwise) on the same env id and the same evaluation seeds.
- Wall-clock and hardware go in the result file. A 2× sample-efficiency gain that costs 10× compute is a different finding.

## Local verification before renting a GPU

```bash
dev/train --case gymnasium/reinforce/case1 --smoke   # 1 update, CPU, seconds
dev/test tests/unit -x
```

A case is not launchable on a pod until the smoke run completes and writes every file in the run directory contract.
