from __future__ import annotations

import sys
from pathlib import Path

from pipeline.orbit_wars.simulator.case1.script.step_01_jax_float32 import run


def test_commands_cover_each_condition_with_its_own_output(tmp_path: Path) -> None:
    cmds = run.commands(tmp_path, "0:100")

    assert [c[c.index("--impl") + 1 : c.index("--impl") + 4 : 2] for c in cmds] == [
        ["jax", "f64"],
        ["jax", "f32"],
        ["rust", "f64"],
    ]
    parity = [sys.executable, "-m", "simulate.orbit_wars.parity"]
    assert all(c[:3] == parity for c in cmds)
    assert [Path(c[-1]).name for c in cmds] == [
        "jax_f64_seeds0-99.json",
        "jax_f32_seeds0-99.json",
        "rust_f64_seeds0-99.json",
    ]
    assert all(Path(c[-1]).parent == tmp_path for c in cmds)


def test_default_output_is_the_case_output_folder() -> None:
    assert run.OUT_DIR.parts[-4:] == ("simulator", "case1", "output", run.STEP)
