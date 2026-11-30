//! N games held in Rust memory, stepped in parallel with rayon, with automatic
//! reset from a scenario pool.
//!
//! Reset order is deterministic (and mirrored by the Python / JAX batches): slot
//! `i` starts on scenario `i % pool`; after each step the finished slots, in
//! ascending slot order, take scenarios `cursor, cursor + 1, ...` (mod pool),
//! where `cursor` starts at `num_games`.

use rayon::prelude::*;

use crate::policy::{game_key, load_moves};
use crate::rules::{reset, step_in_place, Config, Moves, Scenario, State};

/// Running totals since construction (or `reset_stats`), counted after each
/// turn and before finished games are reset.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub turns: u64,     // game-turns played
    pub episodes: u64,  // episodes finished
    pub fleet_sum: u64, // live fleets summed over game-turns
    pub fleet_max: u64, // most live fleets in one game
}

pub struct Batch {
    pub scenarios: Vec<Scenario>,
    initial: Vec<State>,
    pub states: Vec<State>,
    pub scenario_index: Vec<usize>,
    pub episode: Vec<u32>,
    pub cursor: usize,
    pub seed: u32,
    pub cfg: Config,
    /// Step games one by one on the calling thread (no rayon hand-off).
    pub sequential: bool,
    pub totals: Totals,
    /// Most live fleets so far in each slot's current episode.
    pub episode_fleet_max: Vec<u64>,
    /// Peak live fleets of every episode finished since the last drain, in
    /// the order the episodes ended.
    pub finished_fleet_max: Vec<u64>,
}

/// Result of one batch step: per slot whether its episode ended this step, and
/// the final rewards (row-major `[slot][player]`; zero where not done). Ended
/// slots already hold the first state of their next episode.
pub struct StepOut {
    pub done: Vec<bool>,
    pub rewards: Vec<i64>,
}

impl Batch {
    pub fn new(
        scenarios: Vec<Scenario>,
        num_games: usize,
        seed: u32,
        cfg: Config,
    ) -> Result<Self, String> {
        let Some(first) = scenarios.first() else {
            return Err("empty scenario pool".into());
        };
        if num_games == 0 {
            return Err("need >= 1 game".into());
        }
        let na = first.num_agents;
        if scenarios.iter().any(|s| s.num_agents != na) {
            return Err("scenarios differ in num_agents".into());
        }
        let initial: Vec<State> = scenarios.iter().map(reset).collect();
        let scenario_index: Vec<usize> = (0..num_games).map(|i| i % scenarios.len()).collect();
        let states = scenario_index.iter().map(|&k| initial[k].clone()).collect();
        Ok(Batch {
            scenarios,
            initial,
            states,
            scenario_index,
            episode: vec![0; num_games],
            cursor: num_games,
            seed,
            cfg,
            sequential: false,
            totals: Totals::default(),
            episode_fleet_max: vec![0; num_games],
            finished_fleet_max: Vec::new(),
        })
    }

    pub fn num_agents(&self) -> usize {
        self.initial[0].rewards.len()
    }

    /// One turn of every game; `moves(slot, state, key)` gives both players' moves.
    pub fn step_with<F>(&mut self, moves: F) -> StepOut
    where
        F: Fn(usize, &State, u32) -> Vec<Moves> + Sync,
    {
        let (scenarios, cfg, seed) = (&self.scenarios, &self.cfg, self.seed);
        let one = |i: usize, s: &mut State, k: usize, ep: u32| {
            let acts = moves(i, s, game_key(seed, i as u32, ep));
            step_in_place(&scenarios[k], s, &acts, cfg);
        };
        if self.sequential {
            for (i, s) in self.states.iter_mut().enumerate() {
                one(i, s, self.scenario_index[i], self.episode[i]);
            }
        } else {
            self.states
                .par_iter_mut()
                .zip(self.scenario_index.par_iter())
                .zip(self.episode.par_iter())
                .enumerate()
                .for_each(|(i, ((s, &k), &ep))| one(i, s, k, ep));
        }
        let na = self.num_agents();
        let mut out = StepOut {
            done: vec![false; self.states.len()],
            rewards: vec![0; self.states.len() * na],
        };
        self.totals.turns += self.states.len() as u64;
        for i in 0..self.states.len() {
            let fleets = self.states[i].fleets.len() as u64;
            self.totals.fleet_sum += fleets;
            self.totals.fleet_max = self.totals.fleet_max.max(fleets);
            self.episode_fleet_max[i] = self.episode_fleet_max[i].max(fleets);
            if !self.states[i].done {
                continue;
            }
            self.totals.episodes += 1;
            self.finished_fleet_max.push(self.episode_fleet_max[i]);
            self.episode_fleet_max[i] = 0;
            out.done[i] = true;
            out.rewards[i * na..(i + 1) * na].copy_from_slice(&self.states[i].rewards);
            let k = self.cursor % self.scenarios.len();
            self.cursor += 1;
            self.states[i] = self.initial[k].clone();
            self.scenario_index[i] = k;
            self.episode[i] = self.episode[i].wrapping_add(1);
        }
        out
    }

    /// One turn with the benchmark load policy for both players.
    pub fn step_load(&mut self, threshold: u32) -> StepOut {
        self.step_with(|_, s, key| load_moves(s, key, threshold))
    }

    /// One turn with explicit moves: `actions` is row-major
    /// `[slot][player][move][from_id, angle, ships]` with `max_moves` rows per
    /// player; rows with `ships < 1` (or NaN) are padding.
    pub fn step_actions(&mut self, actions: &[f64], max_moves: usize) -> StepOut {
        let na = self.num_agents();
        assert_eq!(actions.len(), self.states.len() * na * max_moves * 3);
        self.step_with(|i, _, _| {
            (0..na)
                .map(|p| {
                    let base = (i * na + p) * max_moves * 3;
                    actions[base..base + max_moves * 3]
                        .chunks_exact(3)
                        .filter(|m| m[2] >= 1.0)
                        .map(|m| m.to_vec())
                        .collect()
                })
                .collect()
        })
    }
}
