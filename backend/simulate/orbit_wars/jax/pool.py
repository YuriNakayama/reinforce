"""JAX port with one fleet pool and one launch-order pool shared by all games.

`env.py` gives every game its own `F_MAX` fleet slots and `M_MAX` launch orders
per player, so a batch must be sized for its largest game. Here the planets
stay per game (`(B, P)` arrays) but the fleets of every game live in one flat
pool of `F` slots, each tagged with the index of its game, and the launch
orders of a turn are one flat list of `M` orders. The pool only overflows when
the *total* number of live fleets in the batch exceeds `F`.

Orbit Wars fleets never interact with each other: a fleet moves on its own,
hits at most one planet of its game (the lowest planet id it sweeps, as in
`env.py`), and combat only sums the ships that arrive per (game, planet,
owner). So the pooled step is the per-game rule set of `env.py` with the fleet
arrays flattened across games; the order of fleets in the pool does not
matter (observations are rebuilt by fleet id).

Launch orders `PoolOrders` are flat `(M,)` arrays sorted by game, and inside a
game in the official order (player 0's list, then player 1's). A move is
accepted when the source planet still has the ships after the earlier moves of
the same turn; this is computed with a per-planet prefix sum, and falls back to
an exact sequential scan in the (rare) turn where an earlier move from the same
planet was rejected and a later one might still fit.

When more fleets are launched than there are free slots, the extra launches
are dropped and `overflow` is set; the caller must then rerun the turn(s) with
a larger pool (`grow`) to stay exact. `env.py`'s helpers are reused for the
per-game rules (comet expiry / spawn), so the rules stay in one place.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from simulate.orbit_wars.jax.env import (
    L_MAX,
    N_PLAYERS,
    P_MAX,
    JaxScenario,
    JaxState,
    _remove_expired,
    _spawn,
    _sun_distance,
    _swept_pair_hit,
    scenario_to_jax,
    state_from_jax,
    state_to_jax,
)
from simulate.orbit_wars.python.env import (
    BOARD_SIZE,
    CENTER,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
    Config,
    Move,
    Scenario,
    State,
)

Array = jax.Array
I32 = jnp.int32


class Games(NamedTuple):
    """Per-game fields, all with a leading game axis (B, ...)."""

    p_exists: Array  # (B, P) bool
    p_owner: Array  # (B, P) int
    p_x: Array  # (B, P)
    p_y: Array  # (B, P)
    p_radius: Array  # (B, P)
    p_ships: Array  # (B, P) int
    p_prod: Array  # (B, P) int
    p_comet_spawn: Array  # (B, P) int
    p_comet_k: Array  # (B, P) int
    c_alive: Array  # (B, S) bool
    c_path_index: Array  # (B, S) int
    next_fleet_id: Array  # (B,) int
    step: Array  # (B,) int
    done: Array  # (B,) bool
    rewards: Array  # (B, N) int


class Fleets(NamedTuple):
    """The shared fleet pool (F,)."""

    exists: Array  # bool
    game: Array  # int, index of the game in the batch
    id: Array  # int
    owner: Array  # int
    x: Array
    y: Array
    angle: Array
    from_id: Array  # int
    ships: Array  # int


class PoolState(NamedTuple):
    games: Games
    fleets: Fleets
    overflow: Array  # () bool: a launch found no free slot since the last clear


class PoolOrders(NamedTuple):
    """Flat launch orders (M,), sorted by game, official order inside a game."""

    valid: Array  # bool
    game: Array  # int
    player: Array  # int
    from_id: Array  # int
    angle: Array
    ships: Array  # int


_GAME_FIELDS: tuple[str, ...] = Games._fields
_PLANET_KEYS: tuple[str, ...] = (
    "p_exists",
    "p_owner",
    "p_x",
    "p_y",
    "p_radius",
    "p_ships",
    "p_prod",
    "p_comet_spawn",
    "p_comet_k",
    "c_alive",
    "c_path_index",
)


# --- per-game views reusing env.py's rules ------------------------------------


def planet_state(g: Games, dtype: Any) -> JaxState:
    """One game's fields as a JaxState with zero fleet slots (planet rules only)."""
    empty_i = jnp.zeros((0,), I32)
    empty_f = jnp.zeros((0,), dtype)
    return JaxState(
        **{k: getattr(g, k) for k in _PLANET_KEYS},
        f_exists=jnp.zeros((0,), bool),
        f_id=empty_i,
        f_owner=empty_i,
        f_x=empty_f,
        f_y=empty_f,
        f_angle=empty_f,
        f_from=empty_i,
        f_ships=empty_i,
        next_fleet_id=g.next_fleet_id,
        step=g.step,
        done=g.done,
        rewards=g.rewards,
        overflow=jnp.asarray(False),
    )


def _from_jax_state(s: JaxState, g: Games) -> Games:
    return g._replace(**{k: getattr(s, k) for k in _PLANET_KEYS})


def _expire_and_spawn(g: Games, sc: JaxScenario, dtype: Any) -> Games:
    s = planet_state(g, dtype)
    expired = s.c_alive & (s.c_path_index >= sc.spawn_len)
    s = _remove_expired(s, sc, expired)
    s = _spawn(s, sc, dtype)
    return _from_jax_state(s, g)


def _planet_motion(
    g: Games, sc: JaxScenario, dtype: Any
) -> tuple[Array, Array, Array, Array, Array]:
    """End-of-tick planet positions (as `env._move_and_fight`).

    -> new_x, new_y (P,), collision check mask (P,), comet path index (S,),
    expired comet groups (S,).
    """
    dx, dy = sc.init_x - CENTER, sc.init_y - CENTER
    orbit_r = jnp.sqrt(dx**2 + dy**2)
    is_comet = g.p_comet_spawn >= 0
    rotating = ~is_comet & (orbit_r + g.p_radius < ROTATION_RADIUS_LIMIT)
    ang = jnp.arctan2(dy, dx) + sc.angular_velocity * g.step.astype(dtype)
    new_x = jnp.where(rotating, CENTER + orbit_r * jnp.cos(ang), g.p_x)
    new_y = jnp.where(rotating, CENTER + orbit_r * jnp.sin(ang), g.p_y)
    check = g.p_exists
    c_index = jnp.where(g.c_alive, g.c_path_index + 1, g.c_path_index)
    sp = jnp.maximum(g.p_comet_spawn, 0)
    idx = c_index[sp]
    expired_group = g.c_alive & (c_index >= sc.spawn_len)
    on_path = is_comet & (idx < sc.spawn_len[sp])
    pidx = jnp.clip(idx, 0, L_MAX - 1)
    new_x = jnp.where(on_path, sc.spawn_paths[sp, g.p_comet_k, pidx, 0], new_x)
    new_y = jnp.where(on_path, sc.spawn_paths[sp, g.p_comet_k, pidx, 1], new_y)
    check = check & ~(on_path & (g.p_x < 0))  # first placement: no collision
    return new_x, new_y, check, c_index, expired_group


def _remove_expired_after_move(g: Games, sc: JaxScenario, expired: Array) -> Games:
    gone = (g.p_comet_spawn >= 0) & expired[jnp.maximum(g.p_comet_spawn, 0)]
    return g._replace(
        p_exists=g.p_exists & ~gone,
        p_comet_spawn=jnp.where(gone, -1, g.p_comet_spawn),
        c_alive=g.c_alive & ~expired,
    )


# --- launch ---------------------------------------------------------------------


def _accept_sequential(ok: Array, key: Array, ships: Array, avail: Array) -> Array:
    """Exact official rule: walk the orders in order, deducting as accepted."""

    def body(left: Array, x: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        o, k, n = x
        acc = o & (left[k] >= n)
        return left.at[k].add(jnp.where(acc, -n, 0)), acc

    _, acc = jax.lax.scan(body, avail, (ok, key, ships))
    return acc


def _accept(ok: Array, key: Array, ships: Array, avail: Array) -> Array:
    """Which orders launch. `key` = game * P + source planet; `avail` (B*P,)."""
    m = ok.shape[0]
    order = jnp.argsort(key, stable=True)
    k_s = key[order]
    n_s = jnp.where(ok, ships, 0)[order]
    ok_s = ok[order]
    cum = jnp.cumsum(n_s)
    first = jnp.concatenate([jnp.ones((1,), bool), k_s[1:] != k_s[:-1]])
    start = jax.lax.cummax(jnp.where(first, jnp.arange(m), 0))
    before = jnp.where(start > 0, cum[jnp.maximum(start - 1, 0)], 0)
    seg = cum - before  # ships of ok orders up to and including this one
    acc_s = ok_s & (seg <= avail[k_s])
    # A rejected order followed by another ok order of the same planet: the
    # prefix rule may reject a later order that still fits -> sequential.
    ok_cnt = jnp.cumsum(ok_s.astype(I32))
    seg_total = jax.ops.segment_sum(ok_s.astype(I32), k_s, avail.shape[0])
    before_ok = jnp.where(start > 0, ok_cnt[jnp.maximum(start - 1, 0)], 0)
    later_ok = seg_total[k_s] - (ok_cnt - before_ok)
    tricky = (ok_s & ~acc_s & (later_ok > 0)).any()
    acc_fast = jnp.zeros_like(ok).at[order].set(acc_s)
    out: Array = jax.lax.cond(
        tricky,
        lambda: _accept_sequential(ok, key, ships, avail),
        lambda: acc_fast,
    )
    return out


def _launch(
    g: Games, f: Fleets, o: PoolOrders, dtype: Any
) -> tuple[Games, Fleets, Array]:
    b = g.p_exists.shape[0]
    m = o.valid.shape[0]
    cap = f.exists.shape[0]
    gi = jnp.clip(o.game, 0, b - 1)
    src = jnp.clip(o.from_id, 0, P_MAX - 1)
    ok = (
        o.valid
        & (o.game >= 0)
        & (o.game < b)
        & ~g.done[gi]
        & (o.from_id >= 0)
        & (o.from_id < P_MAX)
        & g.p_exists[gi, src]
        & (g.p_owner[gi, src] == o.player)
        & (o.ships > 0)
    )
    key = gi * P_MAX + src
    acc = _accept(ok, key, o.ships, g.p_ships.reshape(-1))
    acc_i = acc.astype(I32)
    # fleet ids: per game, in order
    counts = jax.ops.segment_sum(acc_i, gi, b)
    offset = jnp.cumsum(counts) - counts
    rank_all = jnp.cumsum(acc_i) - 1  # global rank among accepted
    fid = g.next_fleet_id[gi] + rank_all - offset[gi]
    # destinations: the k-th accepted order goes to the k-th free slot
    free = ~f.exists
    n_free = free.sum()
    free_idx = jnp.nonzero(free, size=m, fill_value=cap)[0]
    dest = jnp.where(acc, free_idx[jnp.clip(rank_all, 0, m - 1)], cap)
    placed = acc & (dest < cap)
    overflow = acc_i.sum() > n_free
    # The official engine deducts ships and assigns the id even though our pool
    # has no slot; keep the planets exact and only drop the fleet (overflow).
    p_ships = (
        g.p_ships.reshape(-1).at[key].add(jnp.where(acc, -o.ships, 0)).reshape(b, -1)
    )
    r = g.p_radius[gi, src] + 0.1
    sx = g.p_x[gi, src] + jnp.cos(o.angle) * r
    sy = g.p_y[gi, src] + jnp.sin(o.angle) * r
    d = jnp.where(placed, dest, cap)

    def put(arr: Array, val: Array) -> Array:
        return arr.at[d].set(val.astype(arr.dtype), mode="drop")

    f = Fleets(
        exists=put(f.exists, jnp.ones((m,), bool)),
        game=put(f.game, gi),
        id=put(f.id, fid),
        owner=put(f.owner, o.player),
        x=put(f.x, sx),
        y=put(f.y, sy),
        angle=put(f.angle, o.angle.astype(dtype)),
        from_id=put(f.from_id, o.from_id),
        ships=put(f.ships, o.ships),
    )
    g = g._replace(p_ships=p_ships, next_fleet_id=g.next_fleet_id + counts)
    return g, f, overflow


# --- one turn ---------------------------------------------------------------------


def pool_step(
    scenarios: JaxScenario,
    state: PoolState,
    orders: PoolOrders,
    config: Config = Config(),  # noqa: B008
    dtype: Any = jnp.float64,
) -> PoolState:
    """One turn of every game (`scenarios` stacked (B, ...)). Games already done
    stay unchanged, as `env.array_step`."""
    g0, f0 = state.games, state.fleets
    b = g0.p_exists.shape[0]
    active = ~g0.done
    t = g0.step
    g = jax.vmap(lambda gg, sc: _expire_and_spawn(gg, sc, dtype))(g0, scenarios)
    g, f, overflow = _launch(g, f0, orders, dtype)
    owned = g.p_exists & (g.p_owner >= 0)
    g = g._replace(p_ships=jnp.where(owned, g.p_ships + g.p_prod, g.p_ships))

    new_x, new_y, check, c_index, expired = jax.vmap(
        lambda gg, sc: _planet_motion(gg, sc, dtype)
    )(g, scenarios)
    fg = jnp.clip(f.game, 0, b - 1)
    live = f.exists & active[fg]
    ships_f = f.ships.astype(dtype)
    speed = (
        1.0
        + (config.ship_speed - 1.0)
        * (jnp.log(jnp.maximum(ships_f, 1.0)) / math.log(1000)) ** 1.5
    )
    speed = jnp.minimum(speed, config.ship_speed)
    fx = f.x + jnp.cos(f.angle) * speed
    fy = f.y + jnp.sin(f.angle) * speed
    hit = _swept_pair_hit(
        f.x[:, None], f.y[:, None], fx[:, None], fy[:, None],
        g.p_x[fg], g.p_y[fg], new_x[fg], new_y[fg], g.p_radius[fg],
    ) & check[fg] & live[:, None]  # fmt: skip
    any_hit = hit.any(axis=1)
    target = jnp.argmax(hit, axis=1).astype(I32)
    out = ~((fx >= 0) & (fx <= BOARD_SIZE) & (fy >= 0) & (fy <= BOARD_SIZE))
    sun = _sun_distance(f.x, f.y, fx, fy) < SUN_RADIUS
    removed = live & (any_hit | out | sun)
    f = f._replace(
        x=jnp.where(live, fx, f.x),
        y=jnp.where(live, fy, f.y),
        exists=f.exists & ~removed,
    )
    g = g._replace(p_x=new_x, p_y=new_y, c_path_index=c_index)
    g = jax.vmap(_remove_expired_after_move)(g, scenarios, expired)

    # Combat per (game, planet): largest arriving owner vs second largest.
    arriving = jnp.where(any_hit & live, f.ships, 0)
    by_owner = (
        jnp.zeros((b, P_MAX, N_PLAYERS), I32)
        .at[fg, target, jnp.clip(f.owner, 0, N_PLAYERS - 1)]
        .add(arriving)
    )
    s0, s1 = by_owner[..., 0], by_owner[..., 1]
    surv = jnp.abs(s0 - s1)
    surv_owner = jnp.where(s0 > s1, 0, 1)
    applies = g.p_exists & (surv > 0)
    same = g.p_owner == surv_owner
    after = jnp.where(same, g.p_ships + surv, g.p_ships - surv)
    flip = ~same & (after < 0)
    g = g._replace(
        p_ships=jnp.where(applies, jnp.where(flip, -after, after), g.p_ships),
        p_owner=jnp.where(applies & flip, surv_owner, g.p_owner),
    )

    # Termination per game.
    owner_i = jnp.clip(f.owner, 0, N_PLAYERS - 1)
    fleet_cnt = jnp.zeros((b, N_PLAYERS), I32).at[fg, owner_i].add(f.exists.astype(I32))
    fleet_ships = (
        jnp.zeros((b, N_PLAYERS), I32)
        .at[fg, owner_i]
        .add(jnp.where(f.exists, f.ships, 0))
    )
    owned = g.p_exists & (g.p_owner >= 0)
    players = jnp.arange(N_PLAYERS, dtype=I32)
    mine = owned[:, :, None] & (g.p_owner[:, :, None] == players)  # (B, P, N)
    alive = mine.any(axis=1) | (fleet_cnt > 0)
    terminated = (t >= config.episode_steps - 2) | (alive.sum(axis=1) <= 1)
    scores = jnp.where(mine, g.p_ships[:, :, None], 0).sum(axis=1) + fleet_ships
    best = scores.max(axis=1, keepdims=True)
    rewards = jnp.where((scores == best) & (best > 0), 1, -1).astype(I32)
    new_step = t + 1
    g = g._replace(
        rewards=jnp.where(terminated[:, None], rewards, g.rewards),
        done=terminated | (new_step >= config.episode_steps - 1),
        step=new_step,
    )
    # Finished games keep their previous values.
    g = jax.tree.map(
        lambda new, old: jnp.where(
            active.reshape((-1,) + (1,) * (new.ndim - 1)), new, old
        ),
        g,
        g0,
    )
    return PoolState(games=g, fleets=f, overflow=state.overflow | overflow)


# --- pool size, conversion -----------------------------------------------------------


def grow(state: PoolState, capacity: int) -> PoolState:
    """Pad the pool to `capacity` slots (the order of slots does not matter)."""
    f = state.fleets
    pad = capacity - f.exists.shape[0]
    if pad < 0:
        raise ValueError("grow() cannot shrink; use compact()")
    if pad == 0:
        return state
    return state._replace(
        fleets=Fleets(*(jnp.pad(x, (0, pad)) for x in f)),
    )


def compact(state: PoolState, capacity: int) -> PoolState:
    """Move live fleets to the front and keep `capacity` slots.

    The caller checks `live_fleets(state) <= capacity` first (fleets beyond it
    would be lost)."""
    f = state.fleets
    order = jnp.argsort(~f.exists, stable=True)[:capacity]
    return state._replace(fleets=Fleets(*(x[order] for x in f)))


def live_fleets(state: PoolState) -> Array:
    return state.fleets.exists.sum()


def empty_fleets(capacity: int, dtype: Any) -> Fleets:
    zi = jnp.zeros((capacity,), I32)
    zf = jnp.zeros((capacity,), dtype)
    return Fleets(jnp.zeros((capacity,), bool), zi, zi, zi, zf, zf, zf, zi, zi)


def to_pool(
    scenarios: Sequence[Scenario],
    states: Sequence[State],
    capacity: int,
    dtype: Any = jnp.float64,
) -> tuple[JaxScenario, PoolState]:
    """Reference games -> stacked scenarios and one pooled state."""
    per = [
        state_to_jax(sc, st, dtype, f_max=max(len(st.fleets), 1))
        for sc, st in zip(scenarios, states, strict=True)
    ]
    games = Games(**{k: jnp.stack([getattr(s, k) for s in per]) for k in _GAME_FIELDS})
    rows: dict[str, list[Any]] = {k: [] for k in Fleets._fields}
    for b, st in enumerate(states):
        for fl in st.fleets:
            for k, v in zip(
                ("id", "owner", "x", "y", "angle", "from_id", "ships"), fl, strict=True
            ):
                rows[k].append(v)
            rows["game"].append(b)
            rows["exists"].append(True)
    n = len(rows["exists"])
    if n > capacity:
        raise ValueError(f"{n} fleets > capacity ({capacity})")
    floats = {"x", "y", "angle"}

    def col(k: str) -> Array:
        dt = np.float64 if k in floats else (bool if k == "exists" else np.int32)
        a = np.zeros(capacity, dt)
        a[:n] = rows[k]
        return jnp.asarray(a, dtype if k in floats else None)

    fleets = Fleets(**{k: col(k) for k in Fleets._fields})
    sc = jax.tree.map(
        lambda *xs: jnp.stack(xs), *[scenario_to_jax(s, dtype) for s in scenarios]
    )
    return sc, PoolState(games=games, fleets=fleets, overflow=jnp.asarray(False))


def game_state(scenario: Scenario, state: PoolState, b: int) -> State:
    """Game `b` of the pool as a reference State."""
    g = jax.tree.map(lambda x: x[b], state.games)
    f = jax.tree.map(np.asarray, state.fleets)
    sel = np.flatnonzero(f.exists & (f.game == b))
    js = JaxState(
        **{k: getattr(g, k) for k in _PLANET_KEYS},
        f_exists=jnp.asarray(np.ones(len(sel), bool)),
        f_id=jnp.asarray(f.id[sel]),
        f_owner=jnp.asarray(f.owner[sel]),
        f_x=jnp.asarray(f.x[sel]),
        f_y=jnp.asarray(f.y[sel]),
        f_angle=jnp.asarray(f.angle[sel]),
        f_from=jnp.asarray(f.from_id[sel]),
        f_ships=jnp.asarray(f.ships[sel]),
        next_fleet_id=g.next_fleet_id,
        step=g.step,
        done=g.done,
        rewards=g.rewards,
        overflow=jnp.asarray(False),
    )
    return state_from_jax(scenario, js)


def orders_from_moves(
    actions: Sequence[list[list[Move]]], capacity: int, dtype: Any = jnp.float64
) -> PoolOrders:
    """Per-game reference actions -> flat orders padded to `capacity`."""
    cols: dict[str, list[Any]] = {k: [] for k in PoolOrders._fields}
    for b, per_game in enumerate(actions):
        for pl, moves in enumerate(per_game[:N_PLAYERS]):
            for mv in moves or []:
                if len(mv) != 3:  # official: skip malformed moves
                    continue
                fid, ang, n = mv
                cols["valid"].append(float(fid).is_integer())
                cols["game"].append(b)
                cols["player"].append(pl)
                cols["from_id"].append(int(fid))
                cols["angle"].append(float(ang))
                cols["ships"].append(int(n))
    m = len(cols["valid"])
    if m > capacity:
        raise ValueError(f"{m} orders > capacity ({capacity})")

    def col(k: str) -> Array:
        dt = np.float64 if k == "angle" else (bool if k == "valid" else np.int32)
        a = np.zeros(capacity, dt)
        a[:m] = cols[k]
        return jnp.asarray(a, dtype if k == "angle" else None)

    return PoolOrders(**{k: col(k) for k in PoolOrders._fields})
