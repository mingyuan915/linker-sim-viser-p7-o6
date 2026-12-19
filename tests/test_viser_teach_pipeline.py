"""End-to-end tests for Viser drag-to-teach -> IK interpolation -> MuJoCo episode."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import viser

pytest.importorskip("mujoco")

from linker_sim_viser.config import load_robot_config
from linker_sim_viser.episode import load_episode

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load_script_module(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TEACH_MOD = _load_script_module("teach_p7_o6_viser")
PIPE_MOD = _load_script_module("waypoints_to_episode")
ROBOT_CONFIG = REPO_ROOT / "configs/robots/p7_i1_o6_bimanual.yaml"


def test_drag_gizmos_record_waypoints_and_simulate_episode(tmp_path: Path) -> None:
    server = viser.ViserServer(port=0, verbose=False)
    wp_path = tmp_path / "student_waypoints.json"
    ep_dir = tmp_path / "episode_student"
    try:
        session = TEACH_MOD.DragTeachSession(
            server,
            waypoints_out=wp_path,
            episode_out=ep_dir,
        )

        # 1. Start at pregrasp preset and record waypoint #1.
        session._queue("load_pregrasp")
        session.step()
        session._label_txt.value = "pregrasp"
        session._hold_slider.value = 0.2
        wp1 = session.record_current_waypoint()

        # 2. Drag both 3D gizmos upward by 8 cm (simulating a student mouse drag).
        l_pos = np.array(session._left_gizmo.position, dtype=np.float64, copy=True)
        r_pos = np.array(session._right_gizmo.position, dtype=np.float64, copy=True)
        session._left_gizmo.position = tuple((l_pos + np.array([0.0, 0.0, 0.08])).tolist())
        session._right_gizmo.position = tuple((r_pos + np.array([0.0, 0.0, 0.08])).tolist())
        session._gizmo_dirty = True
        session.step()

        # Check that real-time IK followed the dragged gizmos closely.
        new_l, _, new_r, _ = session._current_hand_targets()
        assert np.linalg.norm(new_l - (l_pos + np.array([0.0, 0.0, 0.08]))) < 3e-3
        assert np.linalg.norm(new_r - (r_pos + np.array([0.0, 0.0, 0.08]))) < 3e-3

        # Record waypoint #2 and save waypoints JSON.
        session._label_txt.value = "lift_test"
        session._dur_slider.value = 1.0
        session._hold_slider.value = 0.2
        wp2 = session.record_current_waypoint()
        assert wp1["label"] == "pregrasp"
        assert wp2["label"] == "lift_test"

        saved = session.save_waypoints(wp_path)
        assert saved.is_file()
    finally:
        server.stop()

    # 3. Run Cartesian IK interpolation + MuJoCo physics simulation from JSON.
    waypoints = PIPE_MOD.load_waypoints_file(wp_path)
    summary = PIPE_MOD.generate_episode_from_waypoints(
        waypoints,
        ep_dir,
        fps=10.0,
        substeps=20,
        force=True,
        waypoints_source=wp_path,
    )
    assert summary["frames"] > 10
    assert (ep_dir / "telemetry.npz").is_file()
    assert (ep_dir / "metadata.json").is_file()

    # 4. Verify the generated episode loads cleanly into Viser's replay loader.
    robot = load_robot_config(ROBOT_CONFIG)
    episode = load_episode(ep_dir, robot)
    assert episode.n_frames == summary["frames"]
    assert episode.object_pose is not None
    assert episode.hand_object_contacts is not None
    assert episode.hand_normal_force is not None
    assert len(episode.keyframes) >= 4
