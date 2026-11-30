from __future__ import annotations

from pathlib import Path

from gpu.runpod.config.cases import (
    DEFAULT_CASE,
    case_competition,
    case_config_path,
    case_dir,
    case_family,
    case_subdir,
    runs_root_for,
)


def test_registered_case_resolves_competition_family_and_subdir() -> None:
    case = "gymnasium_reinforce_case1_smoke"

    assert DEFAULT_CASE == case
    assert case_competition(case) == "gymnasium"
    assert case_family(case) == "reinforce"
    assert case_subdir(case) == "case1"
    assert case_dir(case) == Path("gymnasium/reinforce/case1")


def test_paths_follow_competition_family_case_layout() -> None:
    case = "gymnasium_reinforce_case1_smoke"

    assert runs_root_for(case) == Path(
        "data/output/models/gymnasium/reinforce/case1/runs"
    )
    assert case_config_path(case) == Path(
        "backend/pipeline/gymnasium/reinforce/case1/config.yaml"
    )


def test_unregistered_key_keeps_underscores_in_competition() -> None:
    case = "orbit_wars_reinforce_case2_long"

    assert case_competition(case) == "orbit_wars"
    assert case_family(case) == "reinforce"
    assert case_subdir(case) == "case2"
    assert runs_root_for(case) == Path(
        "data/output/models/orbit_wars/reinforce/case2/runs"
    )


def test_preflight_skips_a_study_case_without_train_module(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A study case has no train.py: the smoke gate must not run `import `."""
    import subprocess

    import pytest

    pytest.importorskip("runpod")  # the CLI imports the RunPod SDK
    from gpu.runpod.cli import app

    def fail(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("preflight should not spawn a process")

    monkeypatch.setattr(subprocess, "run", fail)
    app._run_preflight_smoke("orbit_wars_simulator_case1")
