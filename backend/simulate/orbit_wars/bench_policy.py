"""Benchmark load policy and batched play, the reference for every port.

The load policy has no learning in it; it exists so a benchmark can drive the
environment at a chosen fleet load without timing a policy network. Each
owned planet with >= 2 ships launches half of them, with probability
`threshold / 65536`, at another planet. Every decision is integer arithmetic on
a 32-bit hash of (key, step, planet id, player), so the Python, JAX and Rust
versions make the same choices; only the launch angle (`atan2`) is a float.

`ReferenceBatch` plays N games with automatic reset from a scenario pool in the
order the ports use (`rust/src/batch.rs`, `jax/batch.py`): slot `i` starts on
scenario `i % pool`; after each step, finished slots in ascending order take
scenarios `cursor, cursor + 1, ...` (mod pool), with `cursor` starting at N.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from simulate.orbit_wars.python.env import (
    CometSpawn,
    Config,
    Move,
    Scenario,
    State,
    make_scenario,
    reset,
    step,
)

M32 = 0xFFFFFFFF

# Launch probability per owned planet and turn, out of 65536. Measured live
# fleets per game (16 scenarios x 64 games x 1000 steps): low ~2 (max 19),
# standard ~28 (max 101; starter self-play: ~29, max 84), high ~63 (max 215,
# inside the JAX port's F_MAX = 256).
LOAD_LEVELS: dict[str, int] = {"low": 1024, "standard": 6554, "high": 13107}


def mix32(x: int) -> int:
    """Chris Wellons' `lowbias32` integer hash."""
    x &= M32
    x ^= x >> 16
    x = (x * 0x7FEB352D) & M32
    x ^= x >> 15
    x = (x * 0x846CA68B) & M32
    x ^= x >> 16
    return x


def game_key(seed: int, slot: int, episode: int) -> int:
    """Policy key of a game: one per (batch seed, slot, episode of that slot)."""
    return mix32(mix32((seed + slot) & M32) + episode)


def decision_hash(key: int, step_: int, planet_id: int, player: int) -> int:
    inner = mix32(planet_id * 2 + player)
    return mix32(key + mix32(step_ + inner))


def load_moves(state: State, key: int, threshold: int) -> list[list[Move]]:
    """Both players' moves for one turn."""
    planets = sorted(state.planets, key=lambda p: p[0])
    n = len(planets)
    out: list[list[Move]] = [[] for _ in state.rewards]
    if n < 2:
        return out
    for i, p in enumerate(planets):
        owner, ships = p[1], p[5]
        if owner < 0 or ships // 2 <= 0:
            continue
        h = decision_hash(key, state.step, p[0], owner)
        if (h & 0xFFFF) >= threshold:
            continue
        k = (h >> 16) % (n - 1)  # k-th of the other planets, ascending id
        t = planets[k if k < i else k + 1]
        angle = math.atan2(t[3] - p[3], t[2] - p[2])
        out[owner].append([p[0], angle, ships // 2])
    return out


@dataclass
class Totals:
    """Counted after each turn, before finished games reset (as in the ports)."""

    turns: int = 0
    episodes: int = 0
    fleet_sum: int = 0
    fleet_max: int = 0


class ReferenceBatch:
    """N games on the Python reference with the ports' reset order.

    `slot_offset` makes this batch play global slots `offset .. offset + N`
    of a larger batch split across processes: same policy keys and starting
    scenarios as those slots. Resets then draw from the pool in this batch's
    own order (cursor starting at `offset + N`), so only an unsplit batch
    (offset 0) replays the ports exactly.
    """

    def __init__(
        self,
        scenarios: Sequence[Scenario],
        num_games: int,
        seed: int,
        config: Config | None = None,
        slot_offset: int = 0,
    ) -> None:
        if not scenarios or num_games < 1:
            raise ValueError("need >= 1 scenario and >= 1 game")
        if not 0 <= seed <= M32:
            raise ValueError(f"seed must be in [0, 2**32): {seed}")
        if len({s.num_agents for s in scenarios}) != 1:
            raise ValueError("scenarios differ in num_agents")
        self.scenarios = list(scenarios)
        self.config = config or Config()
        self.seed = seed
        self.slots = list(range(slot_offset, slot_offset + num_games))
        self.scenario_index = [i % len(self.scenarios) for i in self.slots]
        self.states = [reset(self.scenarios[k]) for k in self.scenario_index]
        self.episode = [0] * num_games
        self.cursor = slot_offset + num_games
        self.totals = Totals()

    def step_load(self, threshold: int) -> tuple[list[bool], list[list[int]]]:
        """One turn of every game -> (done per slot, final rewards per slot)."""
        dones: list[bool] = []
        rewards: list[list[int]] = []
        t = self.totals
        for i, s in enumerate(self.states):
            sc = self.scenarios[self.scenario_index[i]]
            key = game_key(self.seed, self.slots[i], self.episode[i])
            nxt = step(sc, s, load_moves(s, key, threshold), self.config)
            done = nxt.done
            dones.append(done)
            rewards.append(list(nxt.rewards) if done else [0] * len(nxt.rewards))
            self.states[i] = nxt
            t.turns += 1
            t.episodes += done
            t.fleet_sum += len(nxt.fleets)
            t.fleet_max = max(t.fleet_max, len(nxt.fleets))
        for i, done in enumerate(dones):
            if done:
                k = self.cursor % len(self.scenarios)
                self.cursor += 1
                self.states[i] = reset(self.scenarios[k])
                self.scenario_index[i] = k
                self.episode[i] += 1
        return dones, rewards


# --- scenario pool -------------------------------------------------------------


def scenarios_json(scenarios: Sequence[Scenario]) -> str:
    return json.dumps([dataclasses.asdict(s) for s in scenarios])


def scenario_from_dict(d: dict[str, object]) -> Scenario:
    spawns = [CometSpawn(**c) for c in d["comet_spawns"]]  # type: ignore[attr-defined]
    return Scenario(**{**d, "comet_spawns": spawns})  # type: ignore[arg-type]


def build_pool(seeds: Sequence[int], workers: int = 1) -> list[Scenario]:
    if workers <= 1:
        return [make_scenario(s) for s in seeds]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(make_scenario, seeds, chunksize=8))


def save_pool(path: Path, scenarios: Sequence[Scenario]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scenarios_json(scenarios))


def load_pool(path: Path) -> list[Scenario]:
    return [scenario_from_dict(d) for d in json.loads(path.read_text())]
