//! Fixed-size observation features for a policy network (one copy per player's
//! point of view). Mirrored on the JAX side by the speed study's feature code;
//! the layout is the contract:
//!
//! planets `[P_OBS][PLANET_FEATURES]`, slot = planet id:
//!   exists, mine, opponent's, neutral, x/100, y/100, radius/10, ships/100,
//!   production/5, is_comet
//! globals `[GLOBAL_FEATURES]`:
//!   step/500, my fleet ships/1000, opponent fleet ships/1000,
//!   my fleets/100, opponent fleets/100

use crate::rules::State;

pub const P_OBS: usize = 48;
pub const PLANET_FEATURES: usize = 10;
pub const GLOBAL_FEATURES: usize = 5;

/// Writes `player`'s view of `s` into `planets` (P_OBS * PLANET_FEATURES) and
/// `globals` (GLOBAL_FEATURES). Planets with id >= P_OBS are ignored. 2 players.
pub fn observe(s: &State, player: i64, planets: &mut [f32], globals: &mut [f32]) {
    planets.fill(0.0);
    for p in &s.planets {
        let id = p.0 as usize;
        if id >= P_OBS {
            continue;
        }
        let f = &mut planets[id * PLANET_FEATURES..(id + 1) * PLANET_FEATURES];
        f[0] = 1.0;
        f[1] = (p.1 == player) as i32 as f32;
        f[2] = (p.1 >= 0 && p.1 != player) as i32 as f32;
        f[3] = (p.1 < 0) as i32 as f32;
        f[4] = (p.2 / 100.0) as f32;
        f[5] = (p.3 / 100.0) as f32;
        f[6] = (p.4 / 10.0) as f32;
        f[7] = (p.5 as f64 / 100.0) as f32;
        f[8] = (p.6 as f64 / 5.0) as f32;
        f[9] = s.comet_planet_ids.contains(&p.0) as i32 as f32;
    }
    let (mut mine, mut theirs, mut n_mine, mut n_theirs) = (0i64, 0i64, 0i64, 0i64);
    for fl in &s.fleets {
        if fl.1 == player {
            mine += fl.6;
            n_mine += 1;
        } else {
            theirs += fl.6;
            n_theirs += 1;
        }
    }
    globals[0] = (s.step as f64 / 500.0) as f32;
    globals[1] = (mine as f64 / 1000.0) as f32;
    globals[2] = (theirs as f64 / 1000.0) as f32;
    globals[3] = (n_mine as f64 / 100.0) as f32;
    globals[4] = (n_theirs as f64 / 100.0) as f32;
}
