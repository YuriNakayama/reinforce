"""Training case registry and path helpers for GPU pod launches.

This is the single registry shared by every GPU provider CLI (RunPod, Vast.ai,
Kaggle Notebook). Each entry names one trainable case and tells the pod how to
run it: which module to invoke, which extra CLI args to pass, which optional
uv dependency groups it needs, and where the adopted best weights are copied
back to. Registry keys do not have to equal the on-disk directory — see
:func:`case_subdir` for how variants of a case share one output tree.

Add an entry here when a case becomes worth training on a GPU. ``case1`` of
every ``<competition>/<family>`` is a CPU smoke baseline and is registered only
so the pod path has a cheap end-to-end target.

Cases live at ``backend/pipeline/<competition>/<family>/case<N>/`` and write to
``data/output/models/<competition>/<family>/case<N>/runs/``. ``competition`` is
the Kaggle competition's Python name (``orbit_wars``) or ``gymnasium``;
``family`` is the method group (``reinforce`` / ``rulebase`` / ``search`` /
``imitation`` / ``evolution``). Both are single path components (no ``/``).
"""

from __future__ import annotations

import re
from pathlib import Path

import typer

#: Registry of GPU-trainable cases.
#:
#: Keys:
#:   competition       - pipeline competition directory ("gymnasium", "orbit_wars", ...)
#:   family            - method-group directory ("reinforce", "rulebase", ...)
#:   train_module      - python -m target, run from backend/
#:   config_arg        - extra args appended to the train invocation
#:                       ('' / '--smoke' / '--config <path relative to backend/>')
#:   preprocess_cmd    - python -m target run once before training; empty means
#:                       nothing to preprocess (RL cases generate their own data
#:                       by interacting with the environment)
#:   uv_groups         - extra uv dependency groups for the pod, space separated
#:                       (e.g. "nn" for torch). The `cuda` group (JAX CUDA 12
#:                       plugin) is always installed on GPU pods.
#:   canonical_weights - repo path the adopted best weights are copied to by
#:                       `promote`
CASE_DEFAULTS: dict[str, dict[str, str]] = {
    # gymnasium/reinforce/case1 is the plumbing smoke test (PPO on CartPole, a
    # few updates). It runs in seconds on a laptop CPU; registered so
    # `dev/runpod train --case gymnasium_reinforce_case1_smoke` can prove the pod
    # path without a real GPU workload.
    "gymnasium_reinforce_case1_smoke": {
        "competition": "gymnasium",
        "family": "reinforce",
        "train_module": "pipeline.gymnasium.reinforce.case1.train",
        "config_arg": "--smoke",
        "preprocess_cmd": "",
        "uv_groups": "",
        "canonical_weights": (
            "backend/pipeline/gymnasium/reinforce/case1/weights/best.eqx"
        ),
    },
    # orbit_wars/simulator/case1 is a study case (script/report/output, no
    # train.py): only `dev/runpod dev --no-s3` pods, where the speed-study
    # scripts are run over SSH. The Rust extension needs cargo, so it is built
    # on the pod by hand rather than through uv_groups.
    "orbit_wars_simulator_case1": {
        "competition": "orbit_wars",
        "family": "simulator",
        "train_module": "",
        "config_arg": "",
        "preprocess_cmd": "",
        "uv_groups": "",
        "canonical_weights": "",
    },
}

DEFAULT_CASE = "gymnasium_reinforce_case1_smoke"

_CONFIG_FLAG = re.compile(r"--config\s+(\S+)")


def case_subdir(case: str) -> str:
    """Map a registry key to its on-disk case subdirectory.

    Keys are ``<competition>_<family>_case<N>[_<variant>]``; the prefix and
    any variant suffix are stripped so all variants of one case share a single
    output tree (``data/output/models/<competition>/<family>/case<N>/runs/``).
    """
    parts = case.split("_")
    for part in parts:
        if part.startswith("case") and part[4:].isdigit():
            return part
    return case


def _key_prefix(case: str) -> list[str]:
    """Parts of an unregistered key before its ``case<N>`` part."""
    parts = case.split("_")
    for i, part in enumerate(parts):
        if part.startswith("case") and part[4:].isdigit():
            return parts[:i]
    return parts


def case_competition(case: str) -> str:
    """Return the competition directory for a registry key.

    Unregistered keys are parsed as ``<competition>_<family>_case<N>``; the
    competition may itself contain underscores (``orbit_wars``), so everything
    before the last prefix part is the competition.
    """
    if case in CASE_DEFAULTS:
        return CASE_DEFAULTS[case]["competition"]
    return "_".join(_key_prefix(case)[:-1])


def case_family(case: str) -> str:
    """Return the method-group (family) directory for a registry key."""
    if case in CASE_DEFAULTS:
        return CASE_DEFAULTS[case]["family"]
    prefix = _key_prefix(case)
    return prefix[-1] if prefix else ""


def case_dir(case: str) -> Path:
    """``<competition>/<family>/case<N>`` for a registry key."""
    return Path(case_competition(case)) / case_family(case) / case_subdir(case)


def runs_root_for(case: str) -> Path:
    return Path("data/output/models") / case_dir(case) / "runs"


def case_defaults(case: str) -> dict[str, str]:
    if case not in CASE_DEFAULTS:
        raise typer.BadParameter(
            f"unknown case={case!r}; supported: {sorted(CASE_DEFAULTS)}"
        )
    return CASE_DEFAULTS[case]


def case_config_path(case: str) -> Path:
    """Repo-relative path of the config file a case trains with.

    An explicit ``--config <path>`` in ``config_arg`` wins (that path is
    relative to ``backend/``); otherwise the case directory's
    ``config.yaml`` is used (run-dir contract, .claude/rules/backend/
    pipeline.md). The file is not required to exist.
    """
    config_arg = CASE_DEFAULTS.get(case, {}).get("config_arg", "")
    match = _CONFIG_FLAG.search(config_arg)
    if match:
        return Path("backend") / match.group(1)
    return Path("backend/pipeline") / case_dir(case) / "config.yaml"


def find_best_weights(run_dir: Path, prefer_suffix: str = "") -> Path | None:
    """Return the ``best.*`` file of a run directory, or None.

    The run-dir contract allows any framework-specific suffix (``best.eqx``,
    ``best.pt``, ...). When several exist, the one matching ``prefer_suffix``
    (typically the canonical weights' suffix) wins, then the first by name.
    """
    candidates = sorted(p for p in run_dir.glob("best.*") if p.is_file())
    if not candidates:
        return None
    for path in candidates:
        if prefer_suffix and path.suffix == prefer_suffix:
            return path
    return candidates[0]


__all__ = [
    "CASE_DEFAULTS",
    "DEFAULT_CASE",
    "case_config_path",
    "case_defaults",
    "case_competition",
    "case_dir",
    "case_family",
    "case_subdir",
    "find_best_weights",
    "runs_root_for",
]
