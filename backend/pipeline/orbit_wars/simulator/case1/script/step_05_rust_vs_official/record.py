"""Recorded games of verification 5: which agents, which seeds, the move stream.

A game is recorded while Rust plays it: per turn, the exact moves both players
sent (`[from_id, angle, ships]`, ids and ships as int, the angle as the float64
Rust received). Rows Rust ignores (ships < 1 or NaN) are dropped, so the
stream is what Rust acted on and what the official engine accepts (its action
schema wants integer ids and ships).

Files (`output/step_05_rust_vs_official/`):
  games/<agent>.jsonl     one GameRecord per line
  compare/<agent>.jsonl   one comparison result per line (compare.py)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from simulate.orbit_wars.python.env import Move

STEP = "step_05_rust_vs_official"
CASE_DIR: Path = Path(__file__).resolve().parents[2]
OUT_DIR: Path = CASE_DIR / "output" / STEP
POOL: Path = (
    CASE_DIR.parents[4]
    / "data/processed/scenarios/orbit-wars/simulator/case1/seeds0-1023.json"
)
BLOCK = 64  # scenario seeds per agent: agent k plays seeds k*BLOCK + 0, 1, ...


@dataclass(frozen=True)
class AgentSpec:
    name: str
    label: str  # "player 0 vs player 1"
    index: int  # position in AGENTS -> seed block
    games: int

    @property
    def seeds(self) -> list[int]:
        return [self.index * BLOCK + i for i in range(self.games)]


_AGENTS: list[tuple[str, str, int]] = [
    ("starter", "starter vs starter", 64),
    ("load_low", "bench load low (self-play)", 64),
    ("load_standard", "bench load standard (self-play)", 64),
    ("load_high", "bench load high (self-play)", 64),
    ("ppo_init", "PPO initial weights (self-play)", 64),
    ("ppo_mid", "PPO mid-training (self-play)", 64),
    ("max_passive", "fleet maximizer vs passive", 32),
    ("max_starter", "fleet maximizer vs starter", 32),
    ("max_self", "fleet maximizer vs itself", 32),
]
AGENTS: dict[str, AgentSpec] = {
    n: AgentSpec(n, label, i, g) for i, (n, label, g) in enumerate(_AGENTS)
}


def agent_spec(name: str, games: int | None = None) -> AgentSpec:
    """The agent's spec, optionally with a different game count (<= BLOCK)."""
    spec = AGENTS[name]
    if games is None:
        return spec
    if not 0 < games <= BLOCK:
        raise ValueError(f"games must be in 1..{BLOCK}, got {games}")
    return AgentSpec(spec.name, spec.label, spec.index, games)


@dataclass
class GameRecord:
    agent: str
    seed: int  # scenario seed == official configuration seed == pool index
    slot: int  # game index within the agent (bench load policy key, batch slot)
    actions: list[list[list[Move]]]  # actions[t][player] = moves sent at turn t
    rust_steps: int = 0  # turns Rust played until done
    rust_rewards: list[int] = field(default_factory=list)
    rust_wall_s: float = 0.0  # generation time (agent + Rust), per game share
    orders_max: list[int] = field(default_factory=list)  # per player, per turn


def moves_from_rows(rows: npt.NDArray[np.float64]) -> list[Move]:
    """One player's rows (M, 3) of a Rust batch action array -> the moves Rust
    applies (`batch.rs` keeps rows with ships >= 1 and truncates ships)."""
    out: list[Move] = []
    for from_id, angle, ships in rows.tolist():
        if not ships >= 1.0:  # also drops NaN
            continue
        if from_id != math.floor(from_id):
            raise ValueError(f"non-integer from_id {from_id}")
        out.append([int(from_id), float(angle), int(ships)])
    return out


def clean_moves(moves: list[list[Any]]) -> list[Move]:
    """Moves a State policy sent through `rust.env.step` -> the recorded form
    (Rust truncates ships and ignores ships <= 0)."""
    out: list[Move] = []
    for from_id, angle, ships in moves:
        n = int(ships)
        if n <= 0:
            continue
        out.append([int(from_id), float(angle), n])
    return out


def append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut short by an interruption
                continue
    return rows


def write_games(path: Path, games: list[GameRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for g in games:
            f.write(json.dumps(asdict(g)) + "\n")
    tmp.replace(path)


def read_games(path: Path) -> list[GameRecord]:
    return [GameRecord(**d) for d in read_jsonl(path)]
