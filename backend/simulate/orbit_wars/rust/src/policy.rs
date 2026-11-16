//! Benchmark load policy, identical to `simulate/orbit_wars/bench_policy.py`.
//!
//! Every decision is integer arithmetic on a 32-bit hash of
//! (key, step, planet id, player), so the Python, JAX and Rust versions pick the
//! same launches; only the launch angle (`atan2`) is floating point.

use crate::rules::{Moves, Planet, State};

/// Chris Wellons' `lowbias32` integer hash.
#[inline]
pub fn mix32(x: u32) -> u32 {
    let mut x = x;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Policy key of a game: one per (batch seed, slot, episode of that slot).
#[inline]
pub fn game_key(seed: u32, slot: u32, episode: u32) -> u32 {
    mix32(mix32(seed.wrapping_add(slot)).wrapping_add(episode))
}

#[inline]
pub fn decision_hash(key: u32, step: u32, planet_id: u32, player: u32) -> u32 {
    let inner = mix32(planet_id.wrapping_mul(2).wrapping_add(player));
    mix32(key.wrapping_add(mix32(step.wrapping_add(inner))))
}

/// Both players' moves. Each owned planet with at least 2 ships launches half
/// of them with probability `threshold / 65536`, aimed at another planet.
pub fn load_moves(state: &State, key: u32, threshold: u32) -> Vec<Moves> {
    let mut planets: Vec<&Planet> = state.planets.iter().collect();
    planets.sort_by_key(|p| p.0);
    let n = planets.len();
    let mut out: Vec<Moves> = vec![Vec::new(); state.rewards.len()];
    for (i, p) in planets.iter().enumerate() {
        if p.1 < 0 || p.5 / 2 <= 0 || n < 2 {
            continue;
        }
        let player = p.1 as u32;
        let h = decision_hash(key, state.step as u32, p.0 as u32, player);
        if (h & 0xffff) >= threshold {
            continue;
        }
        // k-th of the other planets, in ascending id order.
        let k = ((h >> 16) as usize) % (n - 1);
        let t = planets[if k < i { k } else { k + 1 }];
        let angle = (t.3 - p.3).atan2(t.2 - p.2);
        out[player as usize].push(vec![p.0 as f64, angle, (p.5 / 2) as f64]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mix32_known_values() {
        // Same values are asserted in the Python tests.
        assert_eq!(mix32(0), 0);
        assert_eq!(mix32(1), 0x6889_90c0);
        assert_eq!(game_key(7, 3, 2), 0x355c_72a7);
        assert_eq!(game_key(u32::MAX - 1, 5, 0), 0x6785_fa52); // seed + slot wraps
        assert_eq!(decision_hash(123, 45, 6, 1), 0x77dc_29d7);
    }

    #[test]
    fn fewer_than_two_planets_means_no_moves() {
        let planet = Planet(0, 0, 90.0, 90.0, 1.0, 10, 1);
        let sc = crate::rules::Scenario {
            num_agents: 2,
            angular_velocity: 0.03,
            planets: vec![planet.clone()],
            initial_planets: vec![planet],
            comet_spawns: vec![],
        };
        let s = crate::rules::reset(&sc);
        assert_eq!(load_moves(&s, 1, 65536), vec![Vec::<Vec<f64>>::new(); 2]);
    }
}
