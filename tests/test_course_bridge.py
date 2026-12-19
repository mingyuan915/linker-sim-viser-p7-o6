"""Tests for the MuJoCo → Viser course bridge (scene, object, HUD, keyframes)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import viser

from linker_sim_viser.config import load_robot_config
from linker_sim_viser.episode import load_episode
from linker_sim_viser.timeline import PlaybackGUI, TelemetryHUD
from linker_sim_viser.trails import keypose_events_from_keyframes
from linker_sim_viser.viewer import CourseScene

REPO_ROOT = Path(__file__).resolve().parents[1]
PHYSICS_EPISODE = REPO_ROOT / "data" / "episode_p7_o6_physics_grasp"
ROBOT_CONFIG = REPO_ROOT / "configs" / "robots" / "p7_i1_o6_bimanual.yaml"

if not (PHYSICS_EPISODE / "telemetry.npz").is_file():
    pytest.skip(
        f"physics grasp episode missing at {PHYSICS_EPISODE}",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def episode():
    robot = load_robot_config(ROBOT_CONFIG)
    return load_episode(PHYSICS_EPISODE, robot)


def test_episode_loads_optional_evidence(episode):
    assert episode.n_frames == 1141
    assert episode.has_evidence
    assert episode.object_pose is not None and episode.object_pose.shape == (1141, 7)
    assert episode.hand_object_contacts is not None and episode.hand_object_contacts.shape == (1141, 2)
    assert episode.hand_normal_force is not None and episode.hand_normal_force.shape == (1141, 2)
    assert episode.qpos_target is not None and episode.qpos_target.shape == (1141, 26)
    assert episode.stage_at(0) == "zero"
    assert episode.stage_at(390).startswith("pregrasp")
    assert episode.stage_at(540).startswith("close")
    assert episode.stage_at(660).startswith("lift")
    assert episode.stage_at(810) == "release"


def test_keypose_events_from_keyframes(episode):
    events = keypose_events_from_keyframes(episode.keyframes)
    kinds = [ev["kind"] for ev in events if ev["side"] == "left"]
    assert kinds == ["pregrasp", "close", "grasp_hold", "lift", "release"]
    assert len(events) == 10  # 5 milestones x 2 sides


def test_course_scene_and_hud_update_on_viser_server(episode):
    server = viser.ViserServer(port=0, verbose=False)
    try:
        scene = CourseScene(server, episode.object_pose)
        gui = PlaybackGUI(server, n_frames=episode.n_frames, dt=episode.dt)
        hud = TelemetryHUD(server, episode, on_jump=gui.seek)

        # Jump to lift_hold (frame 690) and verify scene + HUD track it.
        gui.seek(690)
        assert gui.frame == 690
        scene.update(gui.frame)
        hud.update(gui.frame)

        np.testing.assert_allclose(scene._box.position, episode.object_pose[690, :3], atol=1e-6)
        np.testing.assert_allclose(scene._box.wxyz, episode.object_pose[690, 3:7], atol=1e-6)
        assert hud._stage_txt is not None and "lift" in hud._stage_txt.value
        assert hud._contacts_txt is not None and "BILATERAL" in hud._contacts_txt.value
        assert hud._obj_z_txt is not None and "+0.14" in hud._obj_z_txt.value
    finally:
        server.stop()
