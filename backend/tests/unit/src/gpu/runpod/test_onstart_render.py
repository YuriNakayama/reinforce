"""The rendered onstart scripts use data/output/models/<competition>/<family>/.

The persistence block is also executed for real against a temporary directory
(standing in for the /persist network volume), since it creates the symlink
that broke when the family was a multi-level path.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from gpu.runpod.runpod import instance as runpod_instance
from gpu.vast import instance as vast_instance

GPU_ROOT = Path(runpod_instance.__file__).resolve().parents[2]
RUNPOD_TEMPLATE = GPU_ROOT / "runpod" / "execution" / "onstart.sh.tmpl"
VAST_TEMPLATE = GPU_ROOT / "vast" / "onstart.sh.tmpl"

COMMON = {
    "commit_sha": "0123456789abcdef0123456789abcdef01234567",
    "run_id": "20261011-120000",
    "branch": "main",
    "repo_url": "https://github.com/example/reinforce.git",
    "case": "gymnasium_reinforce_case1_smoke",
    "case_competition": "gymnasium",
    "case_family": "reinforce",
    "case_subdir": "case1",
    "train_module": "pipeline.gymnasium.reinforce.case1.train",
    "config_arg": "--smoke",
}
RUN_DIR = "data/output/models/gymnasium/reinforce/case1/runs/20261011-120000"


def _render_runpod(**overrides: str) -> str:
    return runpod_instance.render_onstart(RUNPOD_TEMPLATE, **{**COMMON, **overrides})


def _render_vast(**overrides: str) -> str:
    return vast_instance.render_onstart(VAST_TEMPLATE, **{**COMMON, **overrides})


@pytest.mark.parametrize("render", [_render_runpod, _render_vast])
def test_rendered_script_uses_competition_family_layout(render) -> None:  # type: ignore[no-untyped-def]
    text = render()

    assert RUN_DIR in text
    assert "<CASE_" not in text
    assert "data/output/models/reinforce/" not in text


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("render", [_render_runpod, _render_vast])
def test_rendered_script_is_valid_bash(render, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    script = tmp_path / "onstart.sh"
    script.write_text(render())

    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("bad", ["gymnasium/reinforce", "Reinforce", "", "a b"])
def test_family_must_be_a_single_path_component(bad: str) -> None:
    with pytest.raises(runpod_instance.TemplateError):
        _render_runpod(case_family=bad)
    with pytest.raises(vast_instance.TemplateError):
        _render_vast(case_competition=bad)


def _persist_block(text: str) -> str:
    """The data/output/models persistence block of the rendered RunPod script."""
    match = re.search(
        r'  mkdir -p "data/output/models/gymnasium" .*?\n  fi\n', text, re.DOTALL
    )
    assert match, "persistence block not found"
    return match.group(0)


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("existing", [False, True])
def test_persist_block_links_models_dir_into_volume(
    tmp_path: Path, existing: bool
) -> None:
    repo, volume = tmp_path / "repo", tmp_path / "persist"
    repo.mkdir()
    volume.mkdir()
    models = repo / "data/output/models/gymnasium/reinforce"
    if existing:  # a run dir from an earlier pod life on ephemeral disk
        (models / "case1/runs/old").mkdir(parents=True)
        (models / "case1/runs/old/metrics.json").write_text("[]")
    block = _persist_block(_render_runpod()).replace("/persist/", f"{volume}/")

    for _ in range(2):  # idempotent: a restarted pod runs it again
        subprocess.run(["bash", "-euc", block], cwd=repo, check=True)

    target = volume / "data-output-models-gymnasium-reinforce"
    assert models.is_symlink()
    assert models.resolve() == target.resolve()
    if existing:
        assert (target / "case1/runs/old/metrics.json").read_text() == "[]"
