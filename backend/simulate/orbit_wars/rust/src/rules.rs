//! Orbit Wars rules, ported line by line from the Python reference
//! (`simulate/orbit_wars/python/env.py`, itself bit-identical to the
//! official kaggle-environments 1.33.0 engine).
//!
//! Bit-for-bit fidelity rules followed here:
//! * the same order of operations as the Python source;
//! * Python's `x ** 2` / `x ** 1.5` are `powf` (libm `pow`), not `x * x`;
//!   explicit `x * x` in the source stays a multiplication;
//! * `math.cos/sin/atan2/log/sqrt` map to the f64 methods (libm), no FMA;
//! * lists keep their official order (planets by insertion, fleets by id),
//!   so "the first planet a fleet hits" means the same planet.

use serde::{Deserialize, Serialize};

pub const BOARD_SIZE: f64 = 100.0;
pub const CENTER: f64 = BOARD_SIZE / 2.0;
pub const SUN_RADIUS: f64 = 10.0;
pub const ROTATION_RADIUS_LIMIT: f64 = 50.0;
pub const COMET_RADIUS: f64 = 1.0;
pub const COMET_PRODUCTION: i64 = 1;
pub const COMET_SPAWN_STEPS: [i64; 5] = [50, 150, 250, 350, 450];

/// `[id, owner, x, y, radius, ships, production]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Planet(
    pub i64,
    pub i64,
    pub f64,
    pub f64,
    pub f64,
    pub i64,
    pub i64,
);

/// `[id, owner, x, y, angle, from_planet_id, ships]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fleet(
    pub i64,
    pub i64,
    pub f64,
    pub f64,
    pub f64,
    pub i64,
    pub i64,
);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CometGroup {
    pub planet_ids: Vec<i64>,
    pub paths: Vec<Vec<[f64; 2]>>,
    pub path_index: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CometSpawn {
    pub spawn_step: i64,
    pub planet_ids: Vec<i64>,
    pub ships: i64,
    pub paths: Vec<Vec<[f64; 2]>>,
}

/// The Python `Scenario` (its `seed` field is provenance only and ignored).
#[derive(Clone, Debug, Deserialize)]
pub struct Scenario {
    pub num_agents: usize,
    pub angular_velocity: f64,
    pub planets: Vec<Planet>,
    pub initial_planets: Vec<Planet>,
    pub comet_spawns: Vec<CometSpawn>,
}

impl Scenario {
    fn spawn_at(&self, spawn_step: i64) -> Option<&CometSpawn> {
        self.comet_spawns
            .iter()
            .find(|s| s.spawn_step == spawn_step)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub planets: Vec<Planet>,
    pub initial_planets: Vec<Planet>,
    pub fleets: Vec<Fleet>,
    pub next_fleet_id: i64,
    pub comets: Vec<CometGroup>,
    pub comet_planet_ids: Vec<i64>,
    pub angular_velocity: f64,
    pub step: i64,
    pub done: bool,
    pub rewards: Vec<i64>,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub episode_steps: i64,
    pub ship_speed: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            episode_steps: 500,
            ship_speed: 6.0,
        }
    }
}

/// One player's moves: each `[from_planet_id, angle, ships]` (as f64, like JSON).
pub type Moves = Vec<Vec<f64>>;

type Point = (f64, f64);

/// Python `x ** y` for floats: always the libm `pow` call. LLVM would
/// otherwise rewrite `powf(x, 2.0)` as `x * x`, which differs from Apple's /
/// glibc's `pow(x, 2.0)` in the last bit for ~0.1% of inputs (measured).
/// `black_box` keeps the exponent opaque so the call happens at run time.
#[inline]
fn py_pow(x: f64, y: f64) -> f64 {
    x.powf(std::hint::black_box(y))
}

/// Python `math.log(x)`, kept out of compile-time constant folding.
#[inline]
fn py_log(x: f64) -> f64 {
    std::hint::black_box(x).ln()
}

/// Python `math.cos` / `math.sin`: one libm call each. On Darwin LLVM merges a
/// `sin` and `cos` of the same value into one `__sincos_stret` call, whose
/// results can differ from separate `sin` / `cos` in the last bit; the opaque
/// argument prevents that fusion.
#[inline]
fn py_cos(x: f64) -> f64 {
    std::hint::black_box(x).cos()
}

#[inline]
fn py_sin(x: f64) -> f64 {
    std::hint::black_box(x).sin()
}

fn distance(p1: Point, p2: Point) -> f64 {
    (py_pow(p1.0 - p2.0, 2.0) + py_pow(p1.1 - p2.1, 2.0)).sqrt()
}

fn point_to_segment_distance(p: Point, v: Point, w: Point) -> f64 {
    let l2 = py_pow(v.0 - w.0, 2.0) + py_pow(v.1 - w.1, 2.0);
    if l2 == 0.0 {
        return distance(p, v);
    }
    let x = ((p.0 - v.0) * (w.0 - v.0) + (p.1 - v.1) * (w.1 - v.1)) / l2;
    // Python: max(0, min(1, x))
    let m = if x < 1.0 { x } else { 1.0 };
    let t = if m > 0.0 { m } else { 0.0 };
    let projection = (v.0 + t * (w.0 - v.0), v.1 + t * (w.1 - v.1));
    distance(p, projection)
}

fn swept_pair_hit(a_: Point, b_: Point, p0: Point, p1: Point, r: f64) -> bool {
    let (d0x, d0y) = (a_.0 - p0.0, a_.1 - p0.1);
    let dvx = (b_.0 - a_.0) - (p1.0 - p0.0);
    let dvy = (b_.1 - a_.1) - (p1.1 - p0.1);
    let a = dvx * dvx + dvy * dvy;
    let b = 2.0 * (d0x * dvx + d0y * dvy);
    let c = d0x * d0x + d0y * d0y - r * r;
    if a < 1e-12 {
        return c <= 0.0;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return false;
    }
    let sq = disc.sqrt();
    let t1 = (-b - sq) / (2.0 * a);
    let t2 = (-b + sq) / (2.0 * a);
    t2 >= 0.0 && t1 <= 1.0
}

fn remove_comets(s: &mut State, expired: &[i64]) {
    if expired.is_empty() {
        return;
    }
    let gone = |id: &i64| expired.contains(id);
    s.planets.retain(|p| !gone(&p.0));
    s.initial_planets.retain(|p| !gone(&p.0));
    s.comet_planet_ids.retain(|id| !gone(id));
    for g in &mut s.comets {
        g.planet_ids.retain(|id| !gone(id)); // paths are left as-is (official)
    }
    s.comets.retain(|g| !g.planet_ids.is_empty());
}

/// State before the first turn (the official observation at step 0).
pub fn reset(scenario: &Scenario) -> State {
    State {
        planets: scenario.planets.clone(),
        initial_planets: scenario.initial_planets.clone(),
        fleets: Vec::new(),
        next_fleet_id: 0,
        comets: Vec::new(),
        comet_planet_ids: Vec::new(),
        angular_velocity: scenario.angular_velocity,
        step: 0,
        done: false,
        rewards: vec![0; scenario.num_agents],
    }
}

/// One turn: (scenario, state, actions) -> next state. `state` is not modified.
pub fn step(scenario: &Scenario, state: &State, actions: &[Moves], cfg: &Config) -> State {
    let mut s = state.clone();
    step_in_place(scenario, &mut s, actions, cfg);
    s
}

/// One turn applied to `s` itself (no copy of the state); a no-op once done.
pub fn step_in_place(scenario: &Scenario, s: &mut State, actions: &[Moves], cfg: &Config) {
    if s.done {
        return;
    }
    let num_agents = s.rewards.len();

    // Remove expired comets before fleet launch.
    let mut expired = Vec::new();
    for g in &s.comets {
        for (i, pid) in g.planet_ids.iter().enumerate() {
            if g.path_index >= g.paths[i].len() as i64 {
                expired.push(*pid);
            }
        }
    }
    remove_comets(s, &expired);

    // Spawn comets from the scenario.
    let step = s.step;
    if COMET_SPAWN_STEPS.contains(&(step + 1)) {
        if let Some(spawn) = scenario.spawn_at(step + 1) {
            let mut group = CometGroup {
                planet_ids: Vec::new(),
                paths: spawn.paths.clone(),
                path_index: -1,
            };
            for &pid in &spawn.planet_ids {
                group.planet_ids.push(pid);
                s.comet_planet_ids.push(pid);
                let planet = Planet(
                    pid,
                    -1,
                    -99.0,
                    -99.0,
                    COMET_RADIUS,
                    spawn.ships,
                    COMET_PRODUCTION,
                );
                s.planets.push(planet.clone());
                s.initial_planets.push(planet);
            }
            s.comets.push(group);
        }
    }

    // 0. Fleet launch, player by player, move by move.
    for (player, moves) in actions.iter().enumerate().take(num_agents) {
        for mv in moves {
            if mv.len() != 3 {
                continue;
            }
            let (from_id, angle) = (mv[0], mv[1]);
            let ships = mv[2].trunc() as i64; // Python int()
            let Some(from) = s.planets.iter_mut().find(|p| p.0 as f64 == from_id) else {
                continue;
            };
            if from.1 == player as i64 && from.5 >= ships && ships > 0 {
                from.5 -= ships;
                let start_x = from.2 + py_cos(angle) * (from.4 + 0.1);
                let start_y = from.3 + py_sin(angle) * (from.4 + 0.1);
                s.fleets.push(Fleet(
                    s.next_fleet_id,
                    player as i64,
                    start_x,
                    start_y,
                    angle,
                    from_id as i64,
                    ships,
                ));
                s.next_fleet_id += 1;
            }
        }
    }

    // 1. Production.
    for p in &mut s.planets {
        if p.1 != -1 {
            p.5 += p.6;
        }
    }

    // 2. End-of-tick planet / comet positions: (id, old, new, check).
    let mut paths: Vec<(i64, Point, Point, bool)> = Vec::new();
    let mut expired = Vec::new();
    for p in &s.planets {
        if s.comet_planet_ids.contains(&p.0) {
            continue;
        }
        let old = (p.2, p.3);
        let mut new = old;
        if let Some(ip) = s.initial_planets.iter().rev().find(|ip| ip.0 == p.0) {
            let dx = ip.2 - CENTER;
            let dy = ip.3 - CENTER;
            let r = (py_pow(dx, 2.0) + py_pow(dy, 2.0)).sqrt();
            if r + p.4 < ROTATION_RADIUS_LIMIT {
                let current_angle = dy.atan2(dx) + s.angular_velocity * step as f64;
                new = (
                    CENTER + r * py_cos(current_angle),
                    CENTER + r * py_sin(current_angle),
                );
            }
        }
        paths.push((p.0, old, new, true));
    }
    for g in &mut s.comets {
        g.path_index += 1;
        let idx = g.path_index;
        for (i, pid) in g.planet_ids.iter().enumerate() {
            let Some(p) = s.planets.iter().find(|p| p.0 == *pid) else {
                continue;
            };
            let old = (p.2, p.3);
            let path = &g.paths[i];
            if idx >= path.len() as i64 {
                expired.push(*pid);
                set_path(&mut paths, *pid, old, old, true);
            } else {
                let pt = path[idx as usize];
                set_path(&mut paths, *pid, old, (pt[0], pt[1]), old.0 >= 0.0);
            }
        }
    }
    let path_of = |id: i64| paths.iter().find(|e| e.0 == id);

    // 3. Fleet movement with swept collision; the first planet in list order wins.
    let max_speed = cfg.ship_speed;
    let mut combat: Vec<(i64, Vec<(i64, i64)>)> =
        s.planets.iter().map(|p| (p.0, Vec::new())).collect();
    let mut removed = vec![false; s.fleets.len()];
    for (fi, f) in s.fleets.iter_mut().enumerate() {
        let angle = f.4;
        let ships = f.6 as f64;
        let speed = 1.0 + (max_speed - 1.0) * py_pow(py_log(ships) / py_log(1000.0), 1.5);
        // Python min(speed, max_speed): keeps `speed` unless max_speed < speed.
        let speed = if max_speed < speed { max_speed } else { speed };
        let old = (f.2, f.3);
        f.2 += py_cos(angle) * speed;
        f.3 += py_sin(angle) * speed;
        let new = (f.2, f.3);

        let mut hit = false;
        for p in &s.planets {
            let Some(&(_, p_old, p_new, check)) = path_of(p.0) else {
                continue;
            };
            if !check {
                continue;
            }
            if swept_pair_hit(old, new, p_old, p_new, p.4) {
                if let Some(entry) = combat.iter_mut().find(|e| e.0 == p.0) {
                    entry.1.push((f.1, f.6));
                }
                removed[fi] = true;
                hit = true;
                break;
            }
        }
        if hit {
            continue;
        }
        if !(0.0 <= f.2 && f.2 <= BOARD_SIZE && 0.0 <= f.3 && f.3 <= BOARD_SIZE) {
            removed[fi] = true;
            continue;
        }
        if point_to_segment_distance((CENTER, CENTER), old, new) < SUN_RADIUS {
            removed[fi] = true;
        }
    }

    // 4. Apply planet movement, then drop comets that left their path.
    for p in &mut s.planets {
        if let Some(&(_, _, new, _)) = paths.iter().find(|e| e.0 == p.0) {
            p.2 = new.0;
            p.3 = new.1;
        }
    }
    remove_comets(s, &expired);
    let mut keep = removed.iter().map(|r| !r);
    s.fleets.retain(|_| keep.next().unwrap_or(true));

    // 5. Combat: largest force vs second largest, then the garrison.
    for (pid, arrivals) in &combat {
        if arrivals.is_empty() {
            continue;
        }
        let Some(planet) = s.planets.iter_mut().find(|p| p.0 == *pid) else {
            continue;
        };
        let mut by_player: Vec<(i64, i64)> = Vec::new();
        for &(owner, ships) in arrivals {
            match by_player.iter_mut().find(|e| e.0 == owner) {
                Some(e) => e.1 += ships,
                None => by_player.push((owner, ships)),
            }
        }
        by_player.sort_by_key(|e| std::cmp::Reverse(e.1)); // stable, like Python sorted
        let (top_player, top_ships) = by_player[0];
        let (survivor_owner, survivor_ships) = if by_player.len() > 1 {
            let second = by_player[1].1;
            let mut surv = top_ships - second;
            if top_ships == second {
                surv = 0;
            }
            (if surv > 0 { top_player } else { -1 }, surv)
        } else {
            (top_player, top_ships)
        };
        if survivor_ships > 0 {
            if planet.1 == survivor_owner {
                planet.5 += survivor_ships;
            } else {
                planet.5 -= survivor_ships;
                if planet.5 < 0 {
                    planet.1 = survivor_owner;
                    planet.5 = planet.5.abs();
                }
            }
        }
    }

    // Termination and rewards.
    let mut terminated = step >= cfg.episode_steps - 2;
    let mut alive: Vec<i64> = Vec::new();
    for owner in s
        .planets
        .iter()
        .map(|p| p.1)
        .chain(s.fleets.iter().map(|f| f.1))
    {
        if owner != -1 && !alive.contains(&owner) {
            alive.push(owner);
        }
    }
    if alive.len() <= 1 {
        terminated = true;
    }
    if terminated {
        s.done = true;
        let mut scores = vec![0i64; num_agents];
        for p in &s.planets {
            if p.1 != -1 {
                scores[p.1 as usize] += p.5;
            }
        }
        for f in &s.fleets {
            scores[f.1 as usize] += f.6;
        }
        let max_score = *scores.iter().max().unwrap_or(&0);
        s.rewards = scores
            .iter()
            .map(|&sc| {
                if sc == max_score && max_score > 0 {
                    1
                } else {
                    -1
                }
            })
            .collect();
    }

    // Framework duties (kaggle_environments core).
    s.step = step + 1;
    if s.step >= cfg.episode_steps - 1 {
        s.done = true;
    }
}

fn set_path(
    paths: &mut Vec<(i64, Point, Point, bool)>,
    id: i64,
    old: Point,
    new: Point,
    check: bool,
) {
    match paths.iter_mut().find(|e| e.0 == id) {
        Some(e) => *e = (id, old, new, check),
        None => paths.push((id, old, new, check)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_scenario() -> Scenario {
        // Two static planets far from the sun, one per player.
        let planets = vec![
            Planet(0, 0, 90.0, 90.0, 1.0, 10, 1),
            Planet(1, 1, 10.0, 90.0, 1.0, 10, 1),
        ];
        Scenario {
            num_agents: 2,
            angular_velocity: 0.03,
            initial_planets: planets.clone(),
            planets,
            comet_spawns: vec![],
        }
    }

    fn tiny_state() -> State {
        reset(&tiny_scenario())
    }

    #[test]
    fn reset_starts_at_step_zero_without_fleets() {
        let s = tiny_state();
        assert_eq!((s.step, s.done, s.fleets.len()), (0, false, 0));
        assert_eq!(s.rewards, vec![0, 0]);
    }

    #[test]
    fn launch_takes_ships_then_production_adds() {
        let sc = tiny_scenario();
        let s = tiny_state();
        let out = step(
            &sc,
            &s,
            &[vec![vec![0.0, std::f64::consts::PI, 4.0]], vec![]],
            &Config::default(),
        );
        assert_eq!(out.fleets.len(), 1);
        assert_eq!(out.planets[0].5, 10 - 4 + 1);
        assert_eq!(out.next_fleet_id, 1);
        assert_eq!(out.step, 1);
        assert_eq!(s.step, 0, "input is not modified");
    }

    #[test]
    fn launch_from_enemy_planet_or_too_many_ships_is_ignored() {
        let sc = tiny_scenario();
        let out = step(
            &sc,
            &tiny_state(),
            &[vec![vec![1.0, 0.0, 4.0], vec![0.0, 0.0, 99.0]], vec![]],
            &Config::default(),
        );
        assert!(out.fleets.is_empty());
    }

    #[test]
    fn swept_hit_detects_a_crossing_segment() {
        assert!(swept_pair_hit(
            (0.0, 0.0),
            (10.0, 0.0),
            (5.0, 0.5),
            (5.0, 0.5),
            1.0
        ));
        assert!(!swept_pair_hit(
            (0.0, 0.0),
            (10.0, 0.0),
            (5.0, 5.0),
            (5.0, 5.0),
            1.0
        ));
    }
}
