"""Write runs/<env>/report.html: how each algorithm's agent behaves vs training
episodes on one environment.

Seeds are pooled per algorithm: at each evaluation point the eval episodes of
every seed are merged, then classified into a stage ("stable" when the success
outcome reaches STABLE_RATE, otherwise the most common failure outcome).
Charts and tables come from report_template.html.
    example/gymnasium/run.sh report            # all envs
    example/gymnasium/run.sh report acrobot
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..envs import ENVS, EnvSpec
from ..lib.common import EVAL_SEED_BASE, RUNS_DIR

TEMPLATE: Path = Path(__file__).parent / "report_template.html"
STABLE_RATE: float = 0.9  # >= 90% of eval episodes end in the success outcome
# Display order (fixed colors): policy-gradient family, then value-based family.
ALGO_ORDER: tuple[str, ...] = ("ppo", "a2c", "trpo", "dqn", "qrdqn")
# Training-side scalars written by sb3_eval (absent keys are simply skipped).
TRAIN_KEYS: tuple[str, ...] = (
    "train_return",
    "loss",
    "value_loss",
    "policy_loss",
    "entropy_loss",
    "epsilon",
    "kl",
)
VALUE_KEYS: tuple[str, ...] = ("v0_pred", "g0", "value_mae")


def load_seed(run_dir: Path, env_dir: Path) -> list[dict[str, Any]]:
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    records = [json.loads(x) for x in lines if x]
    for r in records:
        step = int(r["step"])
        ep_file = run_dir / "eval" / f"step{step}.json"
        r["episodes"] = json.loads(ep_file.read_text()) if ep_file.exists() else []
        video = run_dir / "videos" / f"step{step}-episode-0.mp4"
        r["video"] = str(video.relative_to(env_dir)) if video.exists() else None
    return records


def seed_mean(recs: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in recs if key in r and math.isfinite(r[key])]
    return float(np.mean(vals)) if vals else None


def stage(spec: EnvSpec, p: dict[str, Any]) -> str:
    success = spec.outcomes[0].key
    if p[f"{success}_rate"] >= STABLE_RATE:
        return "stable"
    others = spec.outcomes[1:]
    return max(others, key=lambda o: p[f"{o.key}_rate"]).key


def pool(spec: EnvSpec, recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge one evaluation point across seeds."""
    eps = [e for r in recs for e in r["episodes"]]
    rets = np.array([e["ret"] for e in eps])
    outcomes = Counter(e["outcome"] for e in eps)
    train_eps = [r.get("train_episodes", float("nan")) for r in recs]
    # Video / value trace: the seed whose eval mean is closest to the pooled mean.
    rep = min(recs, key=lambda r: abs(r["eval_mean"] - rets.mean()))
    ep0 = rep["episodes"][0] if rep["episodes"] else {}
    p: dict[str, Any] = {
        "step": int(recs[0]["step"]),
        "train_episodes": float(np.mean(train_eps)),
        "n_eval": len(eps),
        "eval_mean": float(rets.mean()),
        "eval_min": float(rets.min()),
        "eval_max": float(rets.max()),
        "steps_mean": float(np.mean([e["steps"] for e in eps])),
        **{f"{o.key}_rate": outcomes[o.key] / len(eps) for o in spec.outcomes},
        **{
            m.key: float(np.mean([e["behavior"][m.key] for e in eps]))
            for m in spec.metrics
        },
        **{k: seed_mean(recs, k) for k in TRAIN_KEYS + VALUE_KEYS},
        "video": rep["video"],
        "trace": (
            {
                "values": ep0["values"],
                "targets": ep0["targets"],
                "outcome": ep0["outcome"],
            }
            if ep0.get("values")
            else None
        ),
    }
    p["stage"] = stage(spec, p)
    return p


def stage_spans(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse consecutive points with the same stage into spans."""
    spans: list[dict[str, Any]] = []
    for i, p in enumerate(points):
        if spans and spans[-1]["stage"] == p["stage"]:
            spans[-1]["last"] = i
        else:
            spans.append({"stage": p["stage"], "first": i, "last": i})
    return spans


def load_algo(spec: EnvSpec, algo_dir: Path) -> dict[str, Any] | None:
    seed_dirs = [
        d for d in sorted(algo_dir.glob("seed*")) if (d / "metrics.jsonl").exists()
    ]
    seeds = [load_seed(d, algo_dir.parent) for d in seed_dirs]
    seeds = [s for s in seeds if s]
    if not seeds:
        return None
    config = json.loads((seed_dirs[0] / "config.json").read_text())
    n = min(len(s) for s in seeds)  # every seed shares the eval step schedule
    points = [pool(spec, [s[i] for s in seeds]) for i in range(n)]
    return {
        "algo": algo_dir.name,
        "n_seeds": len(seeds),
        "gamma": config.get("gamma", 0.99),
        "total_timesteps": config.get("total_timesteps"),
        "points": points,
        "spans": stage_spans(points),
    }


def env_meta(spec: EnvSpec) -> dict[str, Any]:
    d = dataclasses.asdict(spec)
    for k in ("classify", "behavior", "extras"):
        d.pop(k)
    return d


def write_report(spec: EnvSpec, nav: list[dict[str, str]]) -> Path | None:
    env_dir = RUNS_DIR / spec.key
    algos = []
    for slot, name in enumerate(ALGO_ORDER):
        if (env_dir / name).is_dir() and (a := load_algo(spec, env_dir / name)):
            algos.append({**a, "slot": slot})  # fixed color per algorithm
    if not algos:
        return None
    data = {
        "env": env_meta(spec),
        "nav": nav,
        "eval_seed_base": EVAL_SEED_BASE,
        "stable_rate": STABLE_RATE,
        "generated_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
        "algos": algos,
    }
    # NaN is a valid JS literal; keep "</" inert inside the <script> block.
    payload = json.dumps(data).replace("</", "<\\/")
    out = env_dir / "report.html"
    out.write_text(TEMPLATE.read_text().replace("/*DATA*/", payload))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=sorted(ENVS), default=None)
    args = parser.parse_args()
    present = [s for s in ENVS.values() if (RUNS_DIR / s.key).is_dir()]
    nav = [
        {"key": s.key, "label": s.label, "href": f"../{s.key}/report.html"}
        for s in present
    ]
    for spec in present:
        if args.env and spec.key != args.env:
            continue
        if out := write_report(spec, nav):
            print(f"saved {out}")


if __name__ == "__main__":
    main()
