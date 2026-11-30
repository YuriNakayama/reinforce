//! Orbit Wars rules in Rust (`rules`), plus Python bindings behind the
//! `python` feature. The bindings exchange the Python reference's dataclasses
//! as JSON; floats round-trip exactly (shortest repr out of Python,
//! `float_roundtrip` parsing in serde_json), so no bit is lost at the boundary.
//! `BatchEnv` is the fast path: games stay in Rust memory, actions come in as
//! NumPy arrays, and steps run on a rayon pool with the GIL released.

pub mod batch;
pub mod obs;
pub mod policy;
pub mod rules;

#[cfg(feature = "python")]
mod python {
    use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray4, PyUntypedArrayMethods};
    use rayon::prelude::*;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use crate::batch::{Batch, StepOut};

    use crate::rules::{reset, step, Config, Moves, Scenario, State};

    fn parse<T: serde::de::DeserializeOwned>(what: &str, json: &str) -> PyResult<T> {
        serde_json::from_str(json).map_err(|e| PyValueError::new_err(format!("bad {what}: {e}")))
    }

    fn dump<T: serde::Serialize>(value: &T) -> PyResult<String> {
        serde_json::to_string(value).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// reset(scenario_json) -> state_json
    #[pyfunction]
    fn reset_json(scenario: &str) -> PyResult<String> {
        let sc: Scenario = parse("scenario", scenario)?;
        dump(&reset(&sc))
    }

    /// step(scenario_json, state_json, actions_json) -> next_state_json
    #[pyfunction]
    #[pyo3(signature = (scenario, state, actions, episode_steps = 500, ship_speed = 6.0))]
    fn step_json(
        scenario: &str,
        state: &str,
        actions: &str,
        episode_steps: i64,
        ship_speed: f64,
    ) -> PyResult<String> {
        let sc: Scenario = parse("scenario", scenario)?;
        let st: State = parse("state", state)?;
        let ac: Vec<Moves> = parse("actions", actions)?;
        dump(&step(
            &sc,
            &st,
            &ac,
            &Config {
                episode_steps,
                ship_speed,
            },
        ))
    }

    /// Many independent transitions of one scenario:
    /// step_many_json(scenario_json, [state...]_json, [actions...]_json) -> [state...]_json
    #[pyfunction]
    #[pyo3(signature = (scenario, states, actions, episode_steps = 500, ship_speed = 6.0))]
    fn step_many_json(
        scenario: &str,
        states: &str,
        actions: &str,
        episode_steps: i64,
        ship_speed: f64,
    ) -> PyResult<String> {
        let sc: Scenario = parse("scenario", scenario)?;
        let sts: Vec<State> = parse("states", states)?;
        let acs: Vec<Vec<Moves>> = parse("actions", actions)?;
        if sts.len() != acs.len() {
            return Err(PyValueError::new_err("states and actions differ in length"));
        }
        let cfg = Config {
            episode_steps,
            ship_speed,
        };
        let out: Vec<State> = sts
            .iter()
            .zip(&acs)
            .map(|(s, a)| step(&sc, s, a, &cfg))
            .collect();
        dump(&out)
    }

    fn run_on<R: Send>(
        pool: &rayon::ThreadPool,
        sequential: bool,
        f: impl FnOnce() -> R + Send,
    ) -> R {
        if sequential {
            f()
        } else {
            pool.install(f)
        }
    }

    /// "release" or "debug": how the extension was compiled.
    #[pyfunction]
    fn build_profile() -> &'static str {
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    }

    type StepResult<'py> = (Bound<'py, PyArray1<bool>>, Bound<'py, PyArray2<i64>>);

    /// N games in Rust memory with automatic reset from a scenario pool.
    #[pyclass]
    struct BatchEnv {
        batch: Batch,
        pool: rayon::ThreadPool,
    }

    impl BatchEnv {
        fn wrap<'py>(&self, py: Python<'py>, out: StepOut) -> PyResult<StepResult<'py>> {
            let na = self.batch.num_agents();
            let n = out.done.len();
            let rewards = numpy::ndarray::Array2::from_shape_vec((n, na), out.rewards)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((out.done.into_pyarray(py), rewards.into_pyarray(py)))
        }
    }

    #[pymethods]
    impl BatchEnv {
        /// BatchEnv(scenarios_json, num_games, seed, threads=0, ...); threads=0: all cores.
        #[new]
        #[pyo3(signature = (scenarios, num_games, seed, threads = 0, episode_steps = 500, ship_speed = 6.0))]
        fn new(
            scenarios: &str,
            num_games: usize,
            seed: u32,
            threads: usize,
            episode_steps: i64,
            ship_speed: f64,
        ) -> PyResult<Self> {
            let pool: Vec<Scenario> = parse("scenarios", scenarios)?;
            let cfg = Config {
                episode_steps,
                ship_speed,
            };
            let tp = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let mut batch =
                Batch::new(pool, num_games, seed, cfg).map_err(PyValueError::new_err)?;
            // One thread: step on the calling thread, skipping the rayon hand-off.
            batch.sequential = tp.current_num_threads() == 1;
            Ok(BatchEnv { batch, pool: tp })
        }

        /// Step with the benchmark load policy -> (done[N], rewards[N, players]).
        fn step_load<'py>(&mut self, py: Python<'py>, threshold: u32) -> PyResult<StepResult<'py>> {
            let (batch, pool) = (&mut self.batch, &self.pool);
            let out = py.detach(|| run_on(pool, batch.sequential, || batch.step_load(threshold)));
            self.wrap(py, out)
        }

        /// Step with actions[N, players, moves, 3] (from_id, angle, ships); ships < 1 = padding.
        fn step<'py>(
            &mut self,
            py: Python<'py>,
            actions: PyReadonlyArray4<'py, f64>,
        ) -> PyResult<StepResult<'py>> {
            let shape = actions.shape().to_vec();
            if shape[0] != self.batch.states.len()
                || shape[1] != self.batch.num_agents()
                || shape[3] != 3
            {
                return Err(PyValueError::new_err(format!(
                    "actions must be (num_games, players, moves, 3), got {shape:?}"
                )));
            }
            if !actions.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "actions must be C-contiguous (np.ascontiguousarray)",
                ));
            }
            // Copied while holding the GIL, so no Python thread can write it mid-step.
            let flat = actions.as_slice()?.to_vec();
            let (batch, pool) = (&mut self.batch, &self.pool);
            let out = py.detach(|| {
                run_on(pool, batch.sequential, || {
                    batch.step_actions(&flat, shape[2])
                })
            });
            self.wrap(py, out)
        }

        #[getter]
        fn num_games(&self) -> usize {
            self.batch.states.len()
        }

        #[getter]
        fn num_threads(&self) -> usize {
            self.pool.current_num_threads()
        }

        /// Scenario pool index each slot is playing.
        #[getter]
        fn scenario_index(&self) -> Vec<usize> {
            self.batch.scenario_index.clone()
        }

        /// Episodes each slot has finished.
        #[getter]
        fn episode(&self) -> Vec<u32> {
            self.batch.episode.clone()
        }

        /// Totals since construction or `reset_stats()`: turns, episodes,
        /// fleet_sum, fleet_max (fleets counted before finished games reset).
        fn stats(&self) -> (u64, u64, u64, u64) {
            let t = &self.batch.totals;
            (t.turns, t.episodes, t.fleet_sum, t.fleet_max)
        }

        fn reset_stats(&mut self) {
            self.batch.totals = Default::default();
        }

        /// Peak live fleets of each episode finished since the last call (counted
        /// after every turn, before the reset), then forget them.
        fn take_episode_fleet_max<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
            std::mem::take(&mut self.batch.finished_fleet_max).into_pyarray(py)
        }

        /// Both players' observations -> (planets[N, 2, P_OBS, PLANET_FEATURES],
        /// globals[N, 2, GLOBAL_FEATURES]) float32 (layout in `obs.rs`).
        #[allow(clippy::type_complexity)]
        fn observe<'py>(
            &self,
            py: Python<'py>,
        ) -> PyResult<(Bound<'py, PyArray4<f32>>, Bound<'py, PyArray3<f32>>)> {
            use crate::obs::{observe, GLOBAL_FEATURES as G, PLANET_FEATURES as F, P_OBS as P};
            let n = self.batch.states.len();
            let mut planets = vec![0f32; n * 2 * P * F];
            let mut globals = vec![0f32; n * 2 * G];
            let (states, pool) = (&self.batch.states, &self.pool);
            py.detach(|| {
                pool.install(|| {
                    planets
                        .par_chunks_mut(2 * P * F)
                        .zip(globals.par_chunks_mut(2 * G))
                        .zip(states.par_iter())
                        .for_each(|((pl, gl), s)| {
                            for player in 0..2 {
                                observe(
                                    s,
                                    player as i64,
                                    &mut pl[player * P * F..(player + 1) * P * F],
                                    &mut gl[player * G..(player + 1) * G],
                                );
                            }
                        })
                })
            });
            let pl = numpy::ndarray::Array4::from_shape_vec((n, 2, P, F), planets)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let gl = numpy::ndarray::Array3::from_shape_vec((n, 2, G), globals)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((pl.into_pyarray(py), gl.into_pyarray(py)))
        }

        /// Live fleets per slot.
        fn fleet_counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
            let v: Vec<i64> = self
                .batch
                .states
                .iter()
                .map(|s| s.fleets.len() as i64)
                .collect();
            v.into_pyarray(py)
        }

        /// One slot's state as reference-State JSON.
        fn state_json(&self, slot: usize) -> PyResult<String> {
            let s = self
                .batch
                .states
                .get(slot)
                .ok_or_else(|| PyValueError::new_err("slot out of range"))?;
            dump(s)
        }
    }

    #[pymodule]
    fn orbit_wars_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<BatchEnv>()?;
        m.add_function(wrap_pyfunction!(build_profile, m)?)?;
        m.add_function(wrap_pyfunction!(reset_json, m)?)?;
        m.add_function(wrap_pyfunction!(step_json, m)?)?;
        m.add_function(wrap_pyfunction!(step_many_json, m)?)?;
        Ok(())
    }
}
