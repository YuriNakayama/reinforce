//! Orbit Wars rules in Rust (`rules`), plus Python bindings behind the
//! `python` feature. The bindings exchange the Python reference's dataclasses
//! as JSON; floats round-trip exactly (shortest repr out of Python,
//! `float_roundtrip` parsing in serde_json), so no bit is lost at the boundary.

pub mod rules;

#[cfg(feature = "python")]
mod python {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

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

    #[pymodule]
    fn orbit_wars_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(reset_json, m)?)?;
        m.add_function(wrap_pyfunction!(step_json, m)?)?;
        m.add_function(wrap_pyfunction!(step_many_json, m)?)?;
        Ok(())
    }
}
