"""Plot learning curves from runs/<env>/<algo>/seed<k>/metrics.jsonl into
runs/<env>/curves.png (across-seed mean line, ±1 std band per algorithm).

matplotlib is not a project dep; run.sh pulls it in for this run only:
    example/gymnasium/run.sh plot cartpole
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..envs import ENVS
from ..lib.common import RUNS_DIR


def load(path: Path) -> list[dict[str, float]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=sorted(ENVS), default="cartpole")
    args = parser.parse_args()
    spec = ENVS[args.env]
    panels = ("eval_mean", f"{spec.outcomes[0].key}_rate", "train_return")
    env_dir = RUNS_DIR / spec.key
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for algo_dir in sorted(p for p in env_dir.iterdir() if p.is_dir()):
        runs = [load(p) for p in sorted(algo_dir.glob("seed*/metrics.jsonl"))]
        runs = [r for r in runs if r]
        if not runs:
            continue
        n = min(len(r) for r in runs)  # align seeds on the shortest run
        steps = np.array([row["step"] for row in runs[0][:n]])
        for ax, key in zip(axes, panels, strict=True):
            vals = np.array([[row.get(key, np.nan) for row in r[:n]] for r in runs])
            mean, std = vals.mean(axis=0), vals.std(axis=0)
            ax.plot(steps, mean, label=f"{algo_dir.name} (n={len(runs)})")
            ax.fill_between(steps, mean - std, mean + std, alpha=0.2)
    for ax, key in zip(axes, panels, strict=True):
        ax.set_title(key)
        ax.set_xlabel("env steps")
        ax.grid(alpha=0.3)
    axes[0].axhline(spec.solved, color="gray", ls="--", lw=1)
    axes[0].legend()
    fig.suptitle(spec.gym_id)
    fig.tight_layout()
    out = env_dir / "curves.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
