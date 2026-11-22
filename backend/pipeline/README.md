# pipeline — experiment cases

```
pipeline/<competition>/<family>/case<N>/
  README.md        hypothesis, what changed vs the previous case, result link
  config.yaml      all hyper-parameters, env id, seed list
  env.py           make_env()
  policy.py        networks
  train.py         python -m pipeline.<competition>.<family>.case<N>.train [--config PATH] [--smoke]
  evaluate.py      python -m pipeline.<competition>.<family>.case<N>.evaluate --run <run_id>
```

Competition = a Kaggle competition (`orbit_wars`) or `gymnasium` for experiments
not tied to one. Family = method group (`reinforce`, `rulebase`, `search`, `imitation`, `evolution`); the specific algorithm (PPO, DQN, …) is stated per case. Cases are
append-only. A case may import `simulate` and `src`, never another case. The
run-directory contract every `train.py` must honour is in
`.claude/rules/backend/pipeline.md`.

## Status table

| Competition | Family | Case | Env | Framework | Role / main change |
|---|---|---|---|---|---|
| orbit_wars | simulator | case1 | Orbit Wars (2 players) | Python / JAX / Rust | Study case: fast simulator that matches the official engine (`report/00_plan.md`) |
