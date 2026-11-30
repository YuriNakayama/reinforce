"""Python reference simulator for Orbit Wars, driven by a Scenario instead of a seed.

Ported from `kaggle_environments/envs/orbit_wars/orbit_wars.py` (version 1.33.0,
Apache License 2.0, Copyright Kaggle). The rule code is kept as close to the
original as possible so it stays bit-for-bit identical to the official engine.
Only two parts differ from the official `interpreter`:

1. Initialisation: the map comes from `Scenario` (`reset`) instead of being
   generated from a seed inside the first interpreter call.
2. Comet spawning: comets come from `Scenario.comet_spawns` instead of a
   per-spawn RNG seeded from the episode seed.

Everything the kaggle framework did implicitly is made explicit here:
`State.step` is advanced after each transition (the framework sets
`obs.step = len(steps)`), and the framework's own step-limit check is applied.

`make_scenario(seed)` produces the Scenario the official engine would play for
that seed: the map with the official generator and the same RNG, and the comet
schedule by running this simulator with no actions and the official per-spawn
RNG (the comet schedule does not depend on the players' actions).

`step` is a pure function: the next State depends only on (scenario, state,
actions), so any turn can be replayed from a recorded State.

Interface shared by every implementation's `env.py` (python / jax / rust):
    reset(scenario, config=None) -> State
    step(scenario, state, actions, config=None) -> State
    step_many(scenario, states, actions_list, config=None) -> list[State]
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

# Constants (official values)
BOARD_SIZE: float = 100.0
CENTER: float = BOARD_SIZE / 2.0
SUN_RADIUS: float = 10.0
ROTATION_RADIUS_LIMIT: float = 50.0
COMET_RADIUS: float = 1.0
COMET_PRODUCTION: int = 1
PLANET_CLEARANCE: int = 7
MIN_PLANET_GROUPS: int = 5
MAX_PLANET_GROUPS: int = 10
MIN_STATIC_GROUPS: int = 3
COMET_SPAWN_STEPS: tuple[int, ...] = (50, 150, 250, 350, 450)

Planet = list[Any]  # [id, owner, x, y, radius, ships, production]
Fleet = list[Any]  # [id, owner, x, y, angle, from_planet_id, ships]
Move = list[Any]  # [from_planet_id, angle, ships]


@dataclass(frozen=True)
class Config:
    """The official `configuration` values the rules read."""

    episode_steps: int = 500
    ship_speed: float = 6.0
    comet_speed: float = 4.0


@dataclass(frozen=True)
class CometSpawn:
    """One comet group appearing when `state.step + 1 == spawn_step`."""

    spawn_step: int
    planet_ids: list[int]
    ships: int
    paths: list[list[list[float]]]  # 4 paths of [x, y] points


@dataclass(frozen=True)
class Scenario:
    """Everything in an episode that does not depend on the players' actions."""

    num_agents: int
    angular_velocity: float
    planets: list[Planet]  # starting planets, home planets already assigned
    initial_planets: list[Planet]  # as generated, before home assignment
    comet_spawns: list[CometSpawn] = field(default_factory=list)
    seed: int | None = None  # provenance only; never read by `step`

    def spawn_at(self, spawn_step: int) -> CometSpawn | None:
        for s in self.comet_spawns:
            if s.spawn_step == spawn_step:
                return s
        return None


@dataclass
class State:
    """The full game state (the official `observation` of player 0)."""

    planets: list[Planet]
    initial_planets: list[Planet]
    fleets: list[Fleet]
    next_fleet_id: int
    comets: list[dict[str, Any]]  # {"planet_ids", "paths", "path_index"}
    comet_planet_ids: list[int]
    angular_velocity: float
    step: int
    done: bool = False
    rewards: list[int] = field(default_factory=list)


# --- official helpers (verbatim) ---------------------------------------------


def distance(p1: Any, p2: Any) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def point_to_segment_distance(p: Any, v: Any, w: Any) -> float:
    """Minimum distance from point p to line segment v-w."""
    l2 = (v[0] - w[0]) ** 2 + (v[1] - w[1]) ** 2
    if l2 == 0.0:
        return distance(p, v)
    t = max(
        0,
        min(1, ((p[0] - v[0]) * (w[0] - v[0]) + (p[1] - v[1]) * (w[1] - v[1])) / l2),
    )
    projection = (v[0] + t * (w[0] - v[0]), v[1] + t * (w[1] - v[1]))
    return distance(p, projection)


def swept_pair_hit(A: Any, B: Any, P0: Any, P1: Any, r: float) -> bool:  # noqa: N803
    """True iff a fleet moving A->B and a planet moving P0->P1 come within r
    of each other for some t in [0, 1]."""
    d0x, d0y = A[0] - P0[0], A[1] - P0[1]
    dvx = (B[0] - A[0]) - (P1[0] - P0[0])
    dvy = (B[1] - A[1]) - (P1[1] - P0[1])
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return bool(c <= 0.0)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    return bool(t2 >= 0.0 and t1 <= 1.0)


def generate_planets(rng: random.Random) -> list[Planet]:  # noqa: C901
    planets: list[Planet] = []
    num_q1 = rng.randint(MIN_PLANET_GROUPS, MAX_PLANET_GROUPS)
    id_counter = 0

    # Phase 1: guaranteed static planet groups using polar coordinates.
    static_groups = 0
    for _ in range(5000):
        if static_groups >= MIN_STATIC_GROUPS:
            break
        prod = rng.randint(1, 5)
        r = 1 + math.log(prod)
        angle = rng.uniform(0, math.pi / 2)
        min_orbital = ROTATION_RADIUS_LIMIT - r
        max_orbital = (BOARD_SIZE - CENTER - r) / max(math.cos(angle), math.sin(angle))
        if min_orbital > max_orbital:
            continue
        orbital_r = rng.uniform(min_orbital, max_orbital)
        x = CENTER + orbital_r * math.cos(angle)
        y = CENTER + orbital_r * math.sin(angle)

        if x + r > BOARD_SIZE or x - r < 0 or y + r > BOARD_SIZE or y - r < 0:
            continue
        if (BOARD_SIZE - x) - r < 0 or (BOARD_SIZE - y) - r < 0:
            continue
        if (x - CENTER) < r + 5 or (y - CENTER) < r + 5:
            continue

        ships = min(rng.randint(5, 99), rng.randint(5, 99))
        temp_planets = [
            [id_counter, -1, y, x, r, ships, prod],
            [id_counter + 1, -1, BOARD_SIZE - x, y, r, ships, prod],
            [id_counter + 2, -1, x, BOARD_SIZE - y, r, ships, prod],
            [id_counter + 3, -1, BOARD_SIZE - y, BOARD_SIZE - x, r, ships, prod],
        ]

        valid = True
        for tp in temp_planets:
            for p in planets:
                if (
                    distance((p[2], p[3]), (tp[2], tp[3]))
                    < p[4] + tp[4] + PLANET_CLEARANCE
                ):
                    valid = False
                    break
            if not valid:
                break

        if valid:
            planets.extend(temp_planets)
            id_counter += 4
            static_groups += 1

    # Phase 2: fill remaining planet groups with the normal random loop.
    attempts = 0
    max_attempts = 5000
    has_orbiting = False

    while len(planets) < num_q1 * 4 or (not has_orbiting and attempts < max_attempts):
        attempts += 1
        if attempts >= max_attempts:
            break
        prod = rng.randint(1, 5)
        r = 1 + math.log(prod)
        x = rng.uniform(CENTER + 15, BOARD_SIZE - r - 5)
        y = rng.uniform(CENTER + 15, BOARD_SIZE - r - 5)

        orbital_radius = distance((x, y), (CENTER, CENTER))

        if orbital_radius < SUN_RADIUS + r + 10:
            continue

        if orbital_radius + r >= ROTATION_RADIUS_LIMIT:
            if x + r > BOARD_SIZE or x - r < 0 or y + r > BOARD_SIZE or y - r < 0:
                continue

        valid = True
        ships = rng.randint(5, 30)
        temp_planets = [
            [id_counter, -1, y, x, r, ships, prod],
            [id_counter + 1, -1, BOARD_SIZE - x, y, r, ships, prod],
            [id_counter + 2, -1, x, BOARD_SIZE - y, r, ships, prod],
            [id_counter + 3, -1, BOARD_SIZE - y, BOARD_SIZE - x, r, ships, prod],
        ]

        for tp in temp_planets:
            tp_orbital = distance((tp[2], tp[3]), (CENTER, CENTER))
            tp_is_rotating = tp_orbital + tp[4] < ROTATION_RADIUS_LIMIT

            for p in planets:
                p_orbital = distance((p[2], p[3]), (CENTER, CENTER))
                p_is_rotating = p_orbital + p[4] < ROTATION_RADIUS_LIMIT

                if (
                    distance((p[2], p[3]), (tp[2], tp[3]))
                    < p[4] + tp[4] + PLANET_CLEARANCE
                ):
                    valid = False
                    break

                if tp_is_rotating != p_is_rotating:
                    if abs(tp_orbital - p_orbital) < tp[4] + p[4] + PLANET_CLEARANCE:
                        valid = False
                        break

            if not valid:
                break

        if valid:
            if orbital_radius + r < ROTATION_RADIUS_LIMIT:
                has_orbiting = True
            planets.extend(temp_planets)
            id_counter += 4

    return planets


def generate_comet_paths(  # noqa: C901
    initial_planets: list[Planet],
    angular_velocity: float,
    spawn_step: int,
    comet_planet_ids: list[int] | None,
    comet_speed: float,
    rng: random.Random,
) -> list[list[list[float]]] | None:
    """4 symmetric elliptical comet paths, or None when generation fails."""
    comet_ids = set(comet_planet_ids or [])
    for _ in range(300):
        e = rng.uniform(0.75, 0.93)
        a = rng.uniform(60, 150)
        perihelion = a * (1 - e)
        if perihelion < SUN_RADIUS + COMET_RADIUS:
            continue

        b = a * math.sqrt(1 - e**2)
        c_val = a * e
        phi = rng.uniform(math.pi / 6, math.pi / 3)

        dense = []
        num = 5000
        for i in range(num):
            t = 0.3 * math.pi + 1.4 * math.pi * i / (num - 1)
            ex = c_val + a * math.cos(t)
            ey = b * math.sin(t)
            x = CENTER + ex * math.cos(phi) - ey * math.sin(phi)
            y = CENTER + ex * math.sin(phi) + ey * math.cos(phi)
            dense.append((x, y))

        path = [dense[0]]
        cum = 0.0
        target = comet_speed
        for i in range(1, len(dense)):
            cum += distance(dense[i], dense[i - 1])
            if cum >= target:
                path.append(dense[i])
                target += comet_speed

        board_start = None
        board_end = None
        for i, (x, y) in enumerate(path):
            if 0 <= x <= BOARD_SIZE and 0 <= y <= BOARD_SIZE:
                if board_start is None:
                    board_start = i
                board_end = i

        if board_start is None or board_end is None:
            continue
        visible = path[board_start : board_end + 1]
        if not (5 <= len(visible) <= 40):
            continue

        paths = [
            [[y, x] for x, y in visible],
            [[BOARD_SIZE - x, y] for x, y in visible],
            [[x, BOARD_SIZE - y] for x, y in visible],
            [[BOARD_SIZE - y, BOARD_SIZE - x] for x, y in visible],
        ]

        static_planets = []
        orbiting_planets = []
        for planet in initial_planets:
            if planet[0] in comet_ids:
                continue
            pr = distance((planet[2], planet[3]), (CENTER, CENTER))
            if pr + planet[4] < ROTATION_RADIUS_LIMIT:
                orbiting_planets.append(planet)
            else:
                static_planets.append(planet)

        valid = True
        buf = COMET_RADIUS + 0.5
        for k, (cx, cy) in enumerate(visible):
            if distance((cx, cy), (CENTER, CENTER)) < SUN_RADIUS + COMET_RADIUS:
                valid = False
                break

            sym_pts = [
                (cy, cx),
                (BOARD_SIZE - cx, cy),
                (cx, BOARD_SIZE - cy),
                (BOARD_SIZE - cy, BOARD_SIZE - cx),
            ]
            for planet in static_planets:
                for sp in sym_pts:
                    if distance(sp, (planet[2], planet[3])) < planet[4] + buf:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                break

            game_step = spawn_step - 1 + k
            for planet in orbiting_planets:
                dx = planet[2] - CENTER
                dy = planet[3] - CENTER
                orb_r = math.sqrt(dx**2 + dy**2)
                init_angle = math.atan2(dy, dx)
                cur_angle = init_angle + angular_velocity * game_step
                px = CENTER + orb_r * math.cos(cur_angle)
                py = CENTER + orb_r * math.sin(cur_angle)
                for sp in sym_pts:
                    if distance(sp, (px, py)) < planet[4] + COMET_RADIUS:
                        valid = False
                        break
                if not valid:
                    break
            if not valid:
                break

        if valid:
            return paths
    return None


# --- scenario ----------------------------------------------------------------

CometSource = Callable[[Any, int], CometSpawn | None]  # (obs0, spawn_step) -> spawn


def _official_comet_source(seed: int, config: Config) -> CometSource:
    """The official per-spawn comet generation (interpreter lines 418-461)."""

    def source(obs0: Any, spawn_step: int) -> CometSpawn | None:
        comet_rng = random.Random(f"orbit_wars-comet-{seed}-{spawn_step}")
        comet_paths = generate_comet_paths(
            obs0.initial_planets,
            obs0.angular_velocity,
            spawn_step,
            obs0.comet_planet_ids,
            config.comet_speed,
            rng=comet_rng,
        )
        if not comet_paths:
            return None
        next_id = max(p[0] for p in obs0.planets) + 1
        comet_ships = min(
            comet_rng.randint(1, 99),
            comet_rng.randint(1, 99),
            comet_rng.randint(1, 99),
            comet_rng.randint(1, 99),
        )
        return CometSpawn(
            spawn_step=spawn_step,
            planet_ids=[next_id + i for i in range(len(comet_paths))],
            ships=comet_ships,
            paths=comet_paths,
        )

    return source


def make_scenario(
    seed: int, num_agents: int = 2, config: Config | None = None
) -> Scenario:
    """The Scenario the official engine plays for `configuration.seed == seed`."""
    config = config or Config()
    # Initialisation, as in the official interpreter (lines 350-378).
    init_rng = random.Random(seed)
    angular_velocity = init_rng.uniform(0.025, 0.05)
    planets = generate_planets(init_rng)
    initial_planets = [p.copy() for p in planets]
    num_groups = len(planets) // 4
    if num_groups > 0:
        home_group = init_rng.randint(0, num_groups - 1)
        base = home_group * 4
        if num_agents == 2:
            planets[base][1] = 0
            planets[base][5] = 10
            planets[base + 3][1] = 1
            planets[base + 3][5] = 10
        elif num_agents == 4:
            for j in range(4):
                planets[base + j][1] = j
                planets[base + j][5] = 10
    scenario = Scenario(
        num_agents=num_agents,
        angular_velocity=angular_velocity,
        planets=planets,
        initial_planets=initial_planets,
        seed=seed,
    )
    # Comet schedule: play the episode without actions, recording each spawn.
    # The official episode seed fallback is `env.info.get("seed", 0) or 0`.
    official = _official_comet_source(seed or 0, config)
    spawns: list[CometSpawn] = []

    def recording(obs0: Any, spawn_step: int) -> CometSpawn | None:
        spawn = official(obs0, spawn_step)
        if spawn is not None:
            spawns.append(spawn)
        return spawn

    state = reset(scenario)
    no_moves: list[list[Move]] = [[] for _ in range(num_agents)]
    while not state.done:
        state = _step(state, no_moves, recording, config)
    return Scenario(
        num_agents=num_agents,
        angular_velocity=angular_velocity,
        planets=planets,
        initial_planets=initial_planets,
        comet_spawns=spawns,
        seed=seed,
    )


# --- simulation --------------------------------------------------------------


def reset(scenario: Scenario, config: Config | None = None) -> State:
    """State before the first turn (the official observation at step 0).

    `config` is unused; it keeps the signature shared by every `env.py`.
    """
    return State(
        planets=copy.deepcopy(scenario.planets),
        initial_planets=copy.deepcopy(scenario.initial_planets),
        fleets=[],
        next_fleet_id=0,
        comets=[],
        comet_planet_ids=[],
        angular_velocity=scenario.angular_velocity,
        step=0,
        done=False,
        rewards=[0] * scenario.num_agents,
    )


def step(
    scenario: Scenario,
    state: State,
    actions: list[list[Move]],
    config: Config | None = None,
) -> State:
    """One turn: (scenario, state, actions) -> next state. `state` is not modified."""

    def scheduled(obs0: Any, spawn_step: int) -> CometSpawn | None:
        return scenario.spawn_at(spawn_step)

    return _step(state, actions, scheduled, config or Config())


def step_many(
    scenario: Scenario,
    states: list[State],
    actions: list[list[list[Move]]],
    config: Config | None = None,
) -> list[State]:
    """Independent transitions `states[i] --actions[i]--> result[i]`."""
    return [step(scenario, s, a, config) for s, a in zip(states, actions, strict=True)]


def _step(  # noqa: C901
    state: State,
    actions: list[list[Move]],
    comet_source: CometSource,
    config: Config,
) -> State:
    if state.done:
        return copy.deepcopy(state)
    obs0 = SimpleNamespace(**copy.deepcopy(state.__dict__))
    num_agents = len(obs0.rewards)

    # --- official interpreter body (lines 396-702), comet spawn swapped -----

    # Remove expired comets before fleet launch so agents can't act on them
    expired_comet_pids = []
    for group in obs0.comets:
        idx = group["path_index"]
        for i, pid in enumerate(group["planet_ids"]):
            if idx >= len(group["paths"][i]):
                expired_comet_pids.append(pid)
    if expired_comet_pids:
        expired_set = set(expired_comet_pids)
        obs0.planets = [p for p in obs0.planets if p[0] not in expired_set]
        obs0.initial_planets = [
            p for p in obs0.initial_planets if p[0] not in expired_set
        ]
        obs0.comet_planet_ids = [
            pid for pid in obs0.comet_planet_ids if pid not in expired_set
        ]
        for group in obs0.comets:
            group["planet_ids"] = [
                pid for pid in group["planet_ids"] if pid not in expired_set
            ]
        obs0.comets = [g for g in obs0.comets if g["planet_ids"]]

    # Spawn comets at designated steps (from the scenario instead of an RNG)
    step = obs0.step
    if (step + 1) in COMET_SPAWN_STEPS:
        spawn = comet_source(obs0, step + 1)
        if spawn is not None:
            new_group: dict[str, Any] = {
                "planet_ids": [],
                "paths": copy.deepcopy(spawn.paths),
                "path_index": -1,
            }
            for pid in spawn.planet_ids:
                new_group["planet_ids"].append(pid)
                obs0.comet_planet_ids.append(pid)
                # Start off-board; first advancement will place at path[0]
                planet = [
                    pid,
                    -1,
                    -99,
                    -99,
                    COMET_RADIUS,
                    spawn.ships,
                    COMET_PRODUCTION,
                ]
                obs0.planets.append(planet)
                obs0.initial_planets.append(planet[:])
            obs0.comets.append(new_group)

    # 0. Fleet Launch
    def process_moves(player_id: int, action: Any) -> None:
        if not action or not isinstance(action, list):
            return
        for move in action:
            if len(move) != 3:
                continue
            from_id, angle, ships = move
            ships = int(ships)  # Sanitize to integer

            from_planet = next((p for p in obs0.planets if p[0] == from_id), None)

            if from_planet and from_planet[1] == player_id:
                if from_planet[5] >= ships and ships > 0:
                    from_planet[5] -= ships
                    start_x = from_planet[2] + math.cos(angle) * (from_planet[4] + 0.1)
                    start_y = from_planet[3] + math.sin(angle) * (from_planet[4] + 0.1)
                    obs0.fleets.append(
                        [
                            obs0.next_fleet_id,
                            player_id,
                            start_x,
                            start_y,
                            angle,
                            from_id,
                            ships,
                        ]
                    )
                    obs0.next_fleet_id += 1

    for i in range(num_agents):
        process_moves(i, actions[i] if i < len(actions) else None)

    # 1. Production
    for planet in obs0.planets:
        if planet[1] != -1:
            planet[5] += planet[6]

    # 2. Each planet's end-of-tick position (swept-pair collision input)
    angular_velocity = obs0.angular_velocity
    comet_pid_set = set(obs0.comet_planet_ids)
    initial_by_id = {p[0]: p for p in obs0.initial_planets}

    planet_paths: dict[int, tuple[Any, Any, bool]] = {}
    expired_comet_pids = []

    for planet in obs0.planets:
        if planet[0] in comet_pid_set:
            continue
        old_pos = (planet[2], planet[3])
        new_pos = old_pos
        initial_p = initial_by_id.get(planet[0])
        if initial_p is not None:
            dx = initial_p[2] - CENTER
            dy = initial_p[3] - CENTER
            r = math.sqrt(dx**2 + dy**2)
            if r + planet[4] < ROTATION_RADIUS_LIMIT:
                initial_angle = math.atan2(dy, dx)
                current_angle = initial_angle + angular_velocity * step
                new_pos = (
                    CENTER + r * math.cos(current_angle),
                    CENTER + r * math.sin(current_angle),
                )
        planet_paths[planet[0]] = (old_pos, new_pos, True)

    for group in obs0.comets:
        group["path_index"] += 1
        idx = group["path_index"]
        for i, pid in enumerate(group["planet_ids"]):
            comet = next((p for p in obs0.planets if p[0] == pid), None)
            if comet is None:
                continue
            p_path = group["paths"][i]
            old_pos = (comet[2], comet[3])
            if idx >= len(p_path):
                expired_comet_pids.append(pid)
                planet_paths[pid] = (old_pos, old_pos, True)
            else:
                new_pos = (p_path[idx][0], p_path[idx][1])
                check = old_pos[0] >= 0
                planet_paths[pid] = (old_pos, new_pos, check)

    # 3. Fleet Movement (with continuous swept-pair collision detection)
    max_speed = config.ship_speed
    fleets_to_remove = []
    combat_lists: dict[int, list[Fleet]] = {p[0]: [] for p in obs0.planets}

    for fleet in obs0.fleets:
        angle = fleet[4]
        ships = fleet[6]
        speed = 1.0 + (max_speed - 1.0) * (math.log(ships) / math.log(1000)) ** 1.5
        speed = min(speed, max_speed)
        old_pos = (fleet[2], fleet[3])
        fleet[2] += math.cos(angle) * speed
        fleet[3] += math.sin(angle) * speed
        new_pos = (fleet[2], fleet[3])

        hit_planet = False
        for planet in obs0.planets:
            path = planet_paths.get(planet[0])
            if path is None or not path[2]:
                continue
            p_old, p_new, _ = path
            if swept_pair_hit(old_pos, new_pos, p_old, p_new, planet[4]):
                combat_lists[planet[0]].append(fleet)
                fleets_to_remove.append(fleet)
                hit_planet = True
                break
        if hit_planet:
            continue

        if not (0 <= fleet[2] <= BOARD_SIZE and 0 <= fleet[3] <= BOARD_SIZE):
            fleets_to_remove.append(fleet)
            continue

        if point_to_segment_distance((CENTER, CENTER), old_pos, new_pos) < SUN_RADIUS:
            fleets_to_remove.append(fleet)
            continue

    # 4. Apply planet movement
    for planet in obs0.planets:
        path = planet_paths.get(planet[0])
        if path is not None:
            planet[2], planet[3] = path[1]

    if expired_comet_pids:
        expired_set = set(expired_comet_pids)
        obs0.planets = [p for p in obs0.planets if p[0] not in expired_set]
        obs0.initial_planets = [
            p for p in obs0.initial_planets if p[0] not in expired_set
        ]
        obs0.comet_planet_ids = [
            pid for pid in obs0.comet_planet_ids if pid not in expired_set
        ]
        for group in obs0.comets:
            group["planet_ids"] = [
                pid for pid in group["planet_ids"] if pid not in expired_set
            ]
        obs0.comets = [g for g in obs0.comets if g["planet_ids"]]

    obs0.fleets = [f for f in obs0.fleets if f not in fleets_to_remove]

    # 5. Combat Resolution
    for pid, planet_fleets in combat_lists.items():
        target = next((p for p in obs0.planets if p[0] == pid), None)
        if not target or not planet_fleets:
            continue

        player_ships: dict[int, int] = {}
        for fleet in planet_fleets:
            owner = fleet[1]
            player_ships[owner] = player_ships.get(owner, 0) + fleet[6]

        if not player_ships:
            continue

        sorted_players = sorted(
            player_ships.items(), key=lambda item: item[1], reverse=True
        )
        top_player, top_ships = sorted_players[0]

        if len(sorted_players) > 1:
            second_ships = sorted_players[1][1]
            survivor_ships = top_ships - second_ships
            if sorted_players[0][1] == sorted_players[1][1]:
                survivor_ships = 0
            survivor_owner = top_player if survivor_ships > 0 else -1
        else:
            survivor_owner = top_player
            survivor_ships = top_ships

        if survivor_ships > 0:
            if target[1] == survivor_owner:
                target[5] += survivor_ships
            else:
                target[5] -= survivor_ships
                if target[5] < 0:
                    target[1] = survivor_owner
                    target[5] = abs(target[5])

    terminated = False
    if step >= config.episode_steps - 2:
        terminated = True

    alive_players = set()
    for p in obs0.planets:
        if p[1] != -1:
            alive_players.add(p[1])
    for f in obs0.fleets:
        alive_players.add(f[1])

    if len(alive_players) <= 1:
        terminated = True

    if terminated:
        obs0.done = True
        scores = [0] * num_agents
        for p in obs0.planets:
            if p[1] != -1:
                scores[p[1]] += p[5]
        for f in obs0.fleets:
            scores[f[1]] += f[6]
        max_score = max(scores)
        obs0.rewards = [
            1 if scores[i] == max_score and max_score > 0 else -1
            for i in range(num_agents)
        ]

    # --- framework responsibilities (kaggle_environments core) --------------
    obs0.step = step + 1  # core: obs.step = len(steps)
    if obs0.step >= config.episode_steps - 1:  # core: step-limit check
        obs0.done = True
    return State(**vars(obs0))
