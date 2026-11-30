"""JAX port of the Orbit Wars rules (2 players), driven by a Scenario.

`array_step(scenario, state, actions)` is a pure function over fixed-size
per-game arrays, so it can be `jit`ted and `vmap`ped over a batch of games.
The shared interface (`reset` / `step` / `step_many` on reference types, see
`simulate.orbit_wars.python.env`) runs on the shared fleet pool of `pool.py`
instead, which reuses these rules and has no fleet cap; pick the precision
with `dtype="f64"|"f32"`. For training, `rollout.py` drives the pool in chunks
of turns and reruns a chunk that overflowed. Every rule follows the
Python reference (`simulate.orbit_wars.python.env`, itself bit-identical to the
official engine) in the same order of operations:

  expire comets -> spawn comets -> launch (sequential, in move order) ->
  production -> planet/comet motion -> fleet motion + swept collision ->
  apply motion -> remove expired comets -> combat -> termination.

Layout: planet slot == planet id (ids are < P_MAX), so "the first planet a
fleet hits in list order" is the lowest slot index. Fleets live in F_MAX slots
in any order (list order only matters for the observation, rebuilt by id).
Launches beyond the free fleet slots set `overflow` instead of failing (the
per-game slots are kept for the earlier verifications; new code uses the pool).

Floating point: pass `dtype=jnp.float64` (needs `jax_enable_x64`) or
`jnp.float32`. Integers are int32.
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from simulate.orbit_wars.python.env import (
    BOARD_SIZE,
    CENTER,
    COMET_PRODUCTION,
    COMET_RADIUS,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
    Config,
    Move,
    Scenario,
    State,
)
from simulate.orbit_wars.python.env import reset as _reference_reset

P_MAX: int = 48  # planet slots (ids < 48: <= 40 planets + 4 live comets)
F_MAX: int = 256  # fleet slots
M_MAX: int = 64  # launch orders per player per turn
S_MAX: int = 5  # comet spawn events per episode
L_MAX: int = 40  # points per comet path
N_PLAYERS: int = 2

Array = jax.Array


class JaxScenario(NamedTuple):
    angular_velocity: Array  # ()
    init_x: Array  # (P,) generated position of each normal planet (rotation)
    init_y: Array  # (P,)
    spawn_valid: Array  # (S,) bool
    spawn_step: Array  # (S,) int
    spawn_ids: Array  # (S, 4) int
    spawn_ships: Array  # (S,) int
    spawn_len: Array  # (S,) int
    spawn_paths: Array  # (S, 4, L, 2)


class JaxState(NamedTuple):
    p_exists: Array  # (P,) bool
    p_owner: Array  # (P,) int
    p_x: Array  # (P,)
    p_y: Array  # (P,)
    p_radius: Array  # (P,)
    p_ships: Array  # (P,) int
    p_prod: Array  # (P,) int
    p_comet_spawn: Array  # (P,) int, spawn index for comets, -1 otherwise
    p_comet_k: Array  # (P,) int, which of the 4 symmetric paths
    c_alive: Array  # (S,) bool, comet group alive
    c_path_index: Array  # (S,) int
    f_exists: Array  # (F,) bool
    f_id: Array  # (F,) int
    f_owner: Array  # (F,) int
    f_x: Array  # (F,)
    f_y: Array  # (F,)
    f_angle: Array  # (F,)
    f_from: Array  # (F,) int
    f_ships: Array  # (F,) int
    next_fleet_id: Array  # () int
    step: Array  # () int
    done: Array  # () bool
    rewards: Array  # (N,) int
    overflow: Array  # () bool, a launch found no free fleet slot


class JaxActions(NamedTuple):
    valid: Array  # (N, M) bool
    from_id: Array  # (N, M) int
    angle: Array  # (N, M)
    ships: Array  # (N, M) int


# --- conversion from / to the Python reference -------------------------------


def scenario_to_jax(scenario: Scenario, dtype: Any = jnp.float64) -> JaxScenario:
    if scenario.num_agents != N_PLAYERS:
        raise ValueError("the JAX port supports 2-player games only")
    init_x = np.zeros(P_MAX)
    init_y = np.zeros(P_MAX)
    for p in scenario.initial_planets:
        init_x[p[0]], init_y[p[0]] = p[2], p[3]
    valid = np.zeros(S_MAX, bool)
    sstep = np.zeros(S_MAX, np.int32)
    ids = np.zeros((S_MAX, 4), np.int32)
    ships = np.zeros(S_MAX, np.int32)
    length = np.zeros(S_MAX, np.int32)
    paths = np.zeros((S_MAX, 4, L_MAX, 2))
    for s, spawn in enumerate(scenario.comet_spawns):
        valid[s], sstep[s], ships[s] = True, spawn.spawn_step, spawn.ships
        ids[s] = spawn.planet_ids
        length[s] = len(spawn.paths[0])
        for k, path in enumerate(spawn.paths):
            paths[s, k, : len(path)] = path
    if ids.max() >= P_MAX or max(p[0] for p in scenario.planets) >= P_MAX:
        raise ValueError(f"planet id >= P_MAX ({P_MAX})")
    return JaxScenario(
        angular_velocity=jnp.asarray(scenario.angular_velocity, dtype),
        init_x=jnp.asarray(init_x, dtype),
        init_y=jnp.asarray(init_y, dtype),
        spawn_valid=jnp.asarray(valid),
        spawn_step=jnp.asarray(sstep),
        spawn_ids=jnp.asarray(ids),
        spawn_ships=jnp.asarray(ships),
        spawn_len=jnp.asarray(length),
        spawn_paths=jnp.asarray(paths, dtype),
    )


def _spawn_index(scenario: Scenario, ids: list[int], step: int) -> int:
    """The spawn a live comet group came from (ids are reused across spawns)."""
    candidates = [
        s
        for s, c in enumerate(scenario.comet_spawns)
        if c.spawn_step <= step and set(ids) <= set(c.planet_ids)
    ]
    if not candidates:
        raise ValueError(f"comet group {ids} not in scenario at step {step}")
    return max(candidates, key=lambda s: scenario.comet_spawns[s].spawn_step)


def state_to_jax(
    scenario: Scenario,
    state: State,
    dtype: Any = jnp.float64,
    *,
    f_max: int = F_MAX,
) -> JaxState:
    """Reference state -> arrays with `f_max` fleet slots (the step is shape-driven,
    so a larger capacity only needs a larger initial state)."""
    p = {k: np.zeros(P_MAX, t) for k, t in _P_FIELDS.items()}
    p["p_comet_spawn"][:] = -1
    for pl in state.planets:
        i = pl[0]
        p["p_exists"][i] = True
        p["p_owner"][i], p["p_x"][i], p["p_y"][i] = pl[1], pl[2], pl[3]
        p["p_radius"][i], p["p_ships"][i], p["p_prod"][i] = pl[4], pl[5], pl[6]
    c_alive = np.zeros(S_MAX, bool)
    c_index = np.zeros(S_MAX, np.int32)
    for group in state.comets:
        s = _spawn_index(scenario, group["planet_ids"], state.step)
        c_alive[s], c_index[s] = True, group["path_index"]
        spawn_ids = scenario.comet_spawns[s].planet_ids
        for pid in group["planet_ids"]:
            p["p_comet_spawn"][pid] = s
            p["p_comet_k"][pid] = spawn_ids.index(pid)
    if len(state.fleets) > f_max:
        raise ValueError(f"{len(state.fleets)} fleets > f_max ({f_max})")
    f = {k: np.zeros(f_max, t) for k, t in _F_FIELDS.items()}
    for j, fl in enumerate(state.fleets):
        f["f_exists"][j] = True
        f["f_id"][j], f["f_owner"][j], f["f_x"][j], f["f_y"][j] = (
            fl[0],
            fl[1],
            fl[2],
            fl[3],
        )
        f["f_angle"][j], f["f_from"][j], f["f_ships"][j] = fl[4], fl[5], fl[6]
    floats = {"p_x", "p_y", "p_radius", "f_x", "f_y", "f_angle"}
    arrays = {
        k: jnp.asarray(v, dtype) if k in floats else jnp.asarray(v)
        for k, v in {**p, **f}.items()
    }
    return JaxState(
        **arrays,
        c_alive=jnp.asarray(c_alive),
        c_path_index=jnp.asarray(c_index),
        next_fleet_id=jnp.asarray(state.next_fleet_id, jnp.int32),
        step=jnp.asarray(state.step, jnp.int32),
        done=jnp.asarray(state.done),
        rewards=jnp.asarray(state.rewards or [0] * N_PLAYERS, jnp.int32),
        overflow=jnp.asarray(False),
    )


_P_FIELDS: dict[str, Any] = {
    "p_exists": bool,
    "p_owner": np.int32,
    "p_x": np.float64,
    "p_y": np.float64,
    "p_radius": np.float64,
    "p_ships": np.int32,
    "p_prod": np.int32,
    "p_comet_spawn": np.int32,
    "p_comet_k": np.int32,
}
_F_FIELDS: dict[str, Any] = {
    "f_exists": bool,
    "f_id": np.int32,
    "f_owner": np.int32,
    "f_x": np.float64,
    "f_y": np.float64,
    "f_angle": np.float64,
    "f_from": np.int32,
    "f_ships": np.int32,
}


def state_from_jax(scenario: Scenario, js: JaxState) -> State:
    """JaxState -> reference State (lists in the official order)."""
    s = jax.tree.map(np.asarray, js)
    init_by_id = {p[0]: p for p in scenario.initial_planets}
    planets, initial, comet_ids = [], [], []
    for i in np.flatnonzero(s.p_exists):
        planets.append(
            [
                int(i),
                int(s.p_owner[i]),
                float(s.p_x[i]),
                float(s.p_y[i]),
                float(s.p_radius[i]),
                int(s.p_ships[i]),
                int(s.p_prod[i]),
            ]
        )
        spawn_idx = int(s.p_comet_spawn[i])
        if spawn_idx < 0:
            initial.append(list(init_by_id[int(i)]))
        else:
            spawn = scenario.comet_spawns[spawn_idx]
            initial.append(
                [int(i), -1, -99, -99, COMET_RADIUS, spawn.ships, COMET_PRODUCTION]
            )
    comets = []
    for sp in np.flatnonzero(s.c_alive):
        spawn = scenario.comet_spawns[int(sp)]
        live = [pid for pid in spawn.planet_ids if s.p_exists[pid]]
        comet_ids.extend(live)
        comets.append(
            {
                "planet_ids": live,
                "paths": [
                    spawn.paths[k]
                    for k, pid in enumerate(spawn.planet_ids)
                    if pid in live
                ],
                "path_index": int(s.c_path_index[sp]),
            }
        )
    order = np.argsort(np.where(s.f_exists, s.f_id, np.iinfo(np.int32).max))
    fleets = [
        [
            int(s.f_id[j]),
            int(s.f_owner[j]),
            float(s.f_x[j]),
            float(s.f_y[j]),
            float(s.f_angle[j]),
            int(s.f_from[j]),
            int(s.f_ships[j]),
        ]
        for j in order
        if s.f_exists[j]
    ]
    return State(
        planets=planets,
        initial_planets=initial,
        fleets=fleets,
        next_fleet_id=int(s.next_fleet_id),
        comets=comets,
        comet_planet_ids=comet_ids,
        angular_velocity=scenario.angular_velocity,
        step=int(s.step),
        done=bool(s.done),
        rewards=[int(r) for r in s.rewards],
    )


def actions_to_jax(actions: list[list[Move]], dtype: Any = jnp.float64) -> JaxActions:
    valid = np.zeros((N_PLAYERS, M_MAX), bool)
    from_id = np.zeros((N_PLAYERS, M_MAX), np.int32)
    angle = np.zeros((N_PLAYERS, M_MAX))
    ships = np.zeros((N_PLAYERS, M_MAX), np.int32)
    for i, moves in enumerate(actions[:N_PLAYERS]):
        moves = [m for m in (moves or []) if len(m) == 3]  # official: skip others
        if len(moves) > M_MAX:
            raise ValueError(f"{len(moves)} moves > M_MAX ({M_MAX})")
        for j, (fid, ang, n) in enumerate(moves):
            valid[i, j] = float(fid).is_integer()
            from_id[i, j], angle[i, j], ships[i, j] = int(fid), ang, int(n)
    return JaxActions(
        valid=jnp.asarray(valid),
        from_id=jnp.asarray(from_id),
        angle=jnp.asarray(angle, dtype),
        ships=jnp.asarray(ships),
    )


# --- rules ---------------------------------------------------------------------


def _remove_expired(s: JaxState, sc: JaxScenario, expired_group: Array) -> JaxState:
    gone = (s.p_comet_spawn >= 0) & expired_group[jnp.maximum(s.p_comet_spawn, 0)]
    return s._replace(
        p_exists=s.p_exists & ~gone,
        p_comet_spawn=jnp.where(gone, -1, s.p_comet_spawn),
        c_alive=s.c_alive & ~expired_group,
    )


def _spawn(s: JaxState, sc: JaxScenario, dtype: Any) -> JaxState:
    due = sc.spawn_valid & (sc.spawn_step == s.step + 1)  # at most one
    slot = jnp.arange(P_MAX)
    # (S, P): spawn s puts comet k at slot spawn_ids[s, k]
    hit = (sc.spawn_ids[:, :, None] == slot[None, None, :]) & due[:, None, None]
    new = hit.any(axis=(0, 1))
    # argmax is int64 under jax_enable_x64; keep the state's int32 dtypes
    sp = jnp.argmax(hit.any(axis=1), axis=0).astype(jnp.int32)  # spawn index per slot
    k = jnp.argmax(hit[sp, :, slot], axis=1).astype(jnp.int32)  # path index per slot
    return s._replace(
        p_exists=s.p_exists | new,
        p_owner=jnp.where(new, -1, s.p_owner),
        p_x=jnp.where(new, jnp.asarray(-99, dtype), s.p_x),
        p_y=jnp.where(new, jnp.asarray(-99, dtype), s.p_y),
        p_radius=jnp.where(new, jnp.asarray(COMET_RADIUS, dtype), s.p_radius),
        p_ships=jnp.where(new, sc.spawn_ships[sp], s.p_ships),
        p_prod=jnp.where(new, COMET_PRODUCTION, s.p_prod),
        p_comet_spawn=jnp.where(new, sp, s.p_comet_spawn),
        p_comet_k=jnp.where(new, k, s.p_comet_k),
        c_alive=s.c_alive | due,
        c_path_index=jnp.where(due, -1, s.c_path_index),
    )


def _launch(s: JaxState, a: JaxActions, dtype: Any) -> JaxState:
    """Process moves one by one: player 0's list, then player 1's (official order)."""
    player = jnp.repeat(jnp.arange(N_PLAYERS, dtype=jnp.int32), M_MAX)
    moves = (
        a.valid.reshape(-1),
        a.from_id.reshape(-1),
        a.angle.reshape(-1),
        a.ships.reshape(-1),
        player,
    )

    def body(st: JaxState, mv: tuple[Array, ...]) -> tuple[JaxState, None]:
        valid, fid, angle, ships, pl = mv
        src = jnp.clip(fid, 0, P_MAX - 1)
        ok = (
            valid
            & (fid >= 0)
            & (fid < P_MAX)
            & st.p_exists[src]
            & (st.p_owner[src] == pl)
            & (st.p_ships[src] >= ships)
            & (ships > 0)
        )
        free = ~st.f_exists
        slot = jnp.argmax(free)
        has_slot = free[slot]
        do = ok & has_slot
        r = st.p_radius[src] + 0.1
        sx = st.p_x[src] + jnp.cos(angle) * r
        sy = st.p_y[src] + jnp.sin(angle) * r

        def put(arr: Array, val: Any) -> Array:
            return arr.at[slot].set(jnp.where(do, val, arr[slot]))

        st = st._replace(
            p_ships=st.p_ships.at[src].add(jnp.where(do, -ships, 0)),
            f_exists=put(st.f_exists, True),
            f_id=put(st.f_id, st.next_fleet_id),
            f_owner=put(st.f_owner, pl),
            f_x=put(st.f_x, sx),
            f_y=put(st.f_y, sy),
            f_angle=put(st.f_angle, angle),
            f_from=put(st.f_from, fid),
            f_ships=put(st.f_ships, ships),
            next_fleet_id=st.next_fleet_id + do.astype(jnp.int32),
            overflow=st.overflow | (ok & ~has_slot),
        )
        return st, None

    s, _ = jax.lax.scan(body, s, moves)
    return s


def _swept_pair_hit(
    ax: Array, ay: Array, bx: Array, by: Array,
    p0x: Array, p0y: Array, p1x: Array, p1y: Array, r: Array,
) -> Array:  # fmt: skip
    d0x, d0y = ax - p0x, ay - p0y
    dvx = (bx - ax) - (p1x - p0x)
    dvy = (by - ay) - (p1y - p0y)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    disc = b * b - 4.0 * a * c
    sq = jnp.sqrt(jnp.maximum(disc, 0.0))
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    moving = (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)
    return jnp.where(a < 1e-12, c <= 0.0, moving)


def _dist(px: Array | float, py: Array | float, qx: Array, qy: Array) -> Array:
    return jnp.sqrt((px - qx) ** 2 + (py - qy) ** 2)


def _sun_distance(vx: Array, vy: Array, wx: Array, wy: Array) -> Array:
    """point_to_segment_distance(CENTER, v, w)."""
    l2 = (vx - wx) ** 2 + (vy - wy) ** 2
    safe = jnp.where(l2 == 0.0, 1.0, l2)
    t = jnp.maximum(
        0.0,
        jnp.minimum(
            1.0, ((CENTER - vx) * (wx - vx) + (CENTER - vy) * (wy - vy)) / safe
        ),
    )
    proj = _dist(CENTER, CENTER, vx + t * (wx - vx), vy + t * (wy - vy))
    return jnp.where(l2 == 0.0, _dist(CENTER, CENTER, vx, vy), proj)


def _move_and_fight(s: JaxState, sc: JaxScenario, cfg: Config, dtype: Any) -> JaxState:  # noqa: PLR0914
    # Planet end-of-tick positions (rotation uses the step *before* increment).
    dx, dy = sc.init_x - CENTER, sc.init_y - CENTER
    orbit_r = jnp.sqrt(dx**2 + dy**2)
    is_comet = s.p_comet_spawn >= 0
    rotating = ~is_comet & (orbit_r + s.p_radius < ROTATION_RADIUS_LIMIT)
    ang = jnp.arctan2(dy, dx) + sc.angular_velocity * s.step.astype(dtype)
    new_x = jnp.where(rotating, CENTER + orbit_r * jnp.cos(ang), s.p_x)
    new_y = jnp.where(rotating, CENTER + orbit_r * jnp.sin(ang), s.p_y)
    check = s.p_exists

    # Comets advance along their paths.
    c_index = jnp.where(s.c_alive, s.c_path_index + 1, s.c_path_index)
    sp = jnp.maximum(s.p_comet_spawn, 0)
    idx = c_index[sp]
    expired_group = s.c_alive & (c_index >= sc.spawn_len)
    on_path = is_comet & (idx < sc.spawn_len[sp])
    pidx = jnp.clip(idx, 0, L_MAX - 1)
    path_x = sc.spawn_paths[sp, s.p_comet_k, pidx, 0]
    path_y = sc.spawn_paths[sp, s.p_comet_k, pidx, 1]
    new_x = jnp.where(on_path, path_x, new_x)
    new_y = jnp.where(on_path, path_y, new_y)
    check = check & ~(on_path & (s.p_x < 0))  # first placement: no collision

    # Fleets move; first planet hit in list (= slot) order wins.
    ships_f = s.f_ships.astype(dtype)
    speed = (
        1.0
        + (cfg.ship_speed - 1.0)
        * (jnp.log(jnp.maximum(ships_f, 1.0)) / math.log(1000)) ** 1.5
    )
    speed = jnp.minimum(speed, cfg.ship_speed)
    fx = s.f_x + jnp.cos(s.f_angle) * speed
    fy = s.f_y + jnp.sin(s.f_angle) * speed
    hit = _swept_pair_hit(
        s.f_x[:, None], s.f_y[:, None], fx[:, None], fy[:, None],
        s.p_x[None, :], s.p_y[None, :], new_x[None, :], new_y[None, :],
        s.p_radius[None, :],
    ) & check[None, :] & s.f_exists[:, None]  # fmt: skip
    any_hit = hit.any(axis=1)
    target = jnp.argmax(hit, axis=1)
    out = ~((fx >= 0) & (fx <= BOARD_SIZE) & (fy >= 0) & (fy <= BOARD_SIZE))
    sun = _sun_distance(s.f_x, s.f_y, fx, fy) < SUN_RADIUS
    removed = s.f_exists & (any_hit | out | sun)

    s = s._replace(
        p_x=new_x, p_y=new_y, f_x=fx, f_y=fy, c_path_index=c_index,
        f_exists=s.f_exists & ~removed,
    )  # fmt: skip
    s = _remove_expired(s, sc, expired_group)

    # Combat: sum arriving ships per owner, largest vs second largest.
    by_owner = (
        jnp.zeros((P_MAX, N_PLAYERS), jnp.int32)
        .at[target, s.f_owner]
        .add(jnp.where(any_hit, s.f_ships, 0))
    )
    s0, s1 = by_owner[:, 0], by_owner[:, 1]
    surv = jnp.abs(s0 - s1)
    surv_owner = jnp.where(s0 > s1, 0, 1)
    applies = s.p_exists & (surv > 0)
    same = s.p_owner == surv_owner
    after = jnp.where(same, s.p_ships + surv, s.p_ships - surv)
    flip = ~same & (after < 0)
    return s._replace(
        p_ships=jnp.where(applies, jnp.where(flip, -after, after), s.p_ships),
        p_owner=jnp.where(applies & flip, surv_owner, s.p_owner),
    )


def _finish(s: JaxState, t: Array, cfg: Config) -> JaxState:
    owned = s.p_exists & (s.p_owner >= 0)
    alive = jnp.stack(
        [
            (owned & (s.p_owner == i)).any() | (s.f_exists & (s.f_owner == i)).any()
            for i in range(N_PLAYERS)
        ]
    )
    terminated = (t >= cfg.episode_steps - 2) | (alive.sum() <= 1)
    scores = jnp.stack(
        [
            jnp.where(owned & (s.p_owner == i), s.p_ships, 0).sum()
            + jnp.where(s.f_exists & (s.f_owner == i), s.f_ships, 0).sum()
            for i in range(N_PLAYERS)
        ]
    )
    best = scores.max()
    rewards = jnp.where((scores == best) & (best > 0), 1, -1).astype(jnp.int32)
    new_step = t + 1
    return s._replace(
        rewards=jnp.where(terminated, rewards, s.rewards),
        done=terminated | (new_step >= cfg.episode_steps - 1),
        step=new_step,
    )


def array_step(
    scenario: JaxScenario,
    state: JaxState,
    actions: JaxActions,
    config: Config = Config(),  # noqa: B008
    dtype: Any = jnp.float64,
) -> JaxState:
    """One turn on arrays. Pure; returns `state` unchanged once the game is done."""
    s = state
    t = s.step
    # Comets past the end of their path leave before launches.
    expired = s.c_alive & (s.c_path_index >= scenario.spawn_len)
    s = _remove_expired(s, scenario, expired)
    s = _spawn(s, scenario, dtype)
    s = _launch(s, actions, dtype)
    owned = s.p_exists & (s.p_owner >= 0)
    s = s._replace(p_ships=jnp.where(owned, s.p_ships + s.p_prod, s.p_ships))
    s = _move_and_fight(s, scenario, config, dtype)
    s = _finish(s, t, config)
    out: JaxState = jax.tree.map(
        lambda new, old: jnp.where(state.done, old, new), s, state
    )
    return out


def make_array_step(
    config: Config = Config(),  # noqa: B008
    dtype: Any = jnp.float64,
    batched: bool = False,
) -> Any:
    """`jit`ted `array_step`; `batched=True` vmaps over a leading game axis."""

    def fn(sc: JaxScenario, st: JaxState, ac: JaxActions) -> JaxState:
        return array_step(sc, st, ac, config, dtype)

    return jax.jit(jax.vmap(fn) if batched else fn)


# --- interface shared by every env.py (reference types in, reference types out)
#
# The interface runs on the shared fleet pool (`pool.py`), not on the per-game
# `F_MAX` / `M_MAX` slots above, so it has no fleet or launch-order cap: the
# pool is sized to the fleets already present plus one slot per launch order
# (a turn cannot launch more fleets than it has orders), and grows on the
# (then impossible) overflow anyway. Verification 6 of
# `pipeline/orbit_wars/simulator/case1` matched this pool with the official
# engine on 481 games up to 21,327 fleets.

DTYPES: dict[str, Any] = {"f64": jnp.float64, "f32": jnp.float32}


def _pow2_at_least(n: int, floor: int = 64) -> int:
    cap = floor
    while cap < n:
        cap *= 2
    return cap


@functools.cache
def _compiled(config: Config, dtype: str) -> tuple[Any, Any]:
    """(jax dtype, jitted pooled step)."""
    from simulate.orbit_wars.jax import pool

    if dtype == "f64":
        jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    jdtype = DTYPES[dtype]
    fn = jax.jit(lambda sc, st, od: pool.pool_step(sc, st, od, config, jdtype))
    return jdtype, fn


def _pooled(
    scenarios: list[Scenario],
    states: list[State],
    actions: list[list[list[Move]]],
    config: Config | None,
    dtype: str,
) -> list[State]:
    from simulate.orbit_wars.jax import pool

    jdtype, fn = _compiled(config or Config(), dtype)
    n_orders = sum(len(m or []) for a in actions for m in a[:N_PLAYERS])
    n_fleets = sum(len(s.fleets) for s in states)
    capacity = _pow2_at_least(n_fleets + n_orders)
    sc, ps = pool.to_pool(scenarios, states, capacity, jdtype)
    orders = pool.orders_from_moves(actions, _pow2_at_least(n_orders), jdtype)
    while True:
        out = fn(sc, ps, orders)
        if not bool(out.overflow):
            break
        capacity *= 2
        ps = pool.grow(ps, capacity)
    return [pool.game_state(s, out, b) for b, s in enumerate(scenarios)]


def reset(
    scenario: Scenario, config: Config | None = None, *, dtype: str = "f64"
) -> State:
    """State before the first turn, round-tripped through this port's arrays."""
    from simulate.orbit_wars.jax import pool

    jdtype, _ = _compiled(config or Config(), dtype)
    _, ps = pool.to_pool([scenario], [_reference_reset(scenario)], 64, jdtype)
    return pool.game_state(scenario, ps, 0)


def step(
    scenario: Scenario,
    state: State,
    actions: list[list[Move]],
    config: Config | None = None,
    *,
    dtype: str = "f64",
) -> State:
    """One turn: (scenario, state, actions) -> next state (no fleet cap)."""
    return _pooled([scenario], [state], [actions], config, dtype)[0]


def step_many(
    scenario: Scenario,
    states: list[State],
    actions: list[list[list[Move]]],
    config: Config | None = None,
    *,
    dtype: str = "f64",
) -> list[State]:
    """Independent transitions, computed in one pooled call."""
    if not states:
        return []
    return _pooled([scenario] * len(states), states, actions, config, dtype)
