"""End-to-end contract test for the P7+O6 lesson trajectory."""

from __future__ import annotations

import json
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from linker_sim_viser.config import load_robot_config
from linker_sim_viser.episode import load_episode


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts/generate_p7_o6_episode.py"
SPEC = importlib.util.spec_from_file_location("generate_p7_o6_episode", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)
JOINT_NAMES = GENERATOR.JOINT_NAMES
generate_episode = GENERATOR.generate_episode
MJCF = (
    REPO_ROOT
    / "packages/linker-robot-assets/src/linker_robot_assets/assets/workstations"
    / "p7_i1_o6_bimanual/workstation.xml"
)
ROBOT_CONFIG = REPO_ROOT / "configs/robots/p7_i1_o6_bimanual.yaml"


def test_generated_episode_loads_in_viser(tmp_path: Path) -> None:
    output = tmp_path / "episode"
    summary = generate_episode(
        mjcf_path=MJCF,
        output_dir=output,
        fps=5.0,
        substeps=100,
        force=False,
    )

    robot = load_robot_config(ROBOT_CONFIG)
    episode = load_episode(output, robot)
    metadata = json.loads((output / "metadata.json").read_text())
    with np.load(output / "telemetry.npz") as telemetry:
        assert telemetry["qpos"].shape == (56, 26)
        assert telemetry["qpos_target"].shape == (56, 26)
        assert telemetry["qvel"].shape == (56, 26)
        assert telemetry["ee_left"].shape == (56, 3)
        assert telemetry["ee_right"].shape == (56, 3)
        assert telemetry["object_pose"].shape == (56, 7)
        assert np.all(np.isfinite(telemetry["qpos"]))
        assert np.all(np.isfinite(telemetry["object_pose"]))
        np.testing.assert_allclose(np.diff(telemetry["sim_time"]), 0.2, atol=1e-10)

    assert summary["frames"] == 56
    assert episode.n_frames == 56
    assert episode.dt == pytest.approx(0.2)
    assert tuple(episode.joint_positions) == JOINT_NAMES
    assert metadata["qpos_order"] == list(JOINT_NAMES)
    assert metadata["qpos_units"] == "radian"
    assert metadata["object"]["pose_key"] == "object_pose"
    assert all(stream.decoder is None for stream in robot.streams)


def test_generator_refuses_accidental_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "episode"
    output.mkdir()
    (output / "metadata.json").write_text("{}")

    with pytest.raises(FileExistsError, match="--force"):
        generate_episode(
            mjcf_path=MJCF,
            output_dir=output,
            fps=5.0,
            substeps=100,
            force=False,
        )
