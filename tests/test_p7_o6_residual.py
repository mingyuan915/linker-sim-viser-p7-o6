"""Contract checks for the challenge's paired, one-decision grasp experiment."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
from linker_sim_viser.config import load_robot_config
from linker_sim_viser.episode import load_episode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p7_o6_residual_env import FPS, MAX_SHIFT, RANGE, GraspEnv, N, score
from run_p7_o6_rl import policy


def test_hold_requires_height_and_contact_for_entire_half_second():
    z = np.zeros(N)
    z[-16:] = 0.11
    contacts = np.ones((N, 2))
    assert score(z, contacts, 0)["success"]
    contacts[-16, 1] = 0
    assert not score(z, contacts, 0)["success"]
    contacts[-16, 1] = 1
    z[-2] = 0.099
    assert not score(z, contacts, 0)["success"]


def test_seeded_reset_and_bounded_residual():
    sim = GraspEnv()
    for seed in range(40):
        obs = sim.reset(seed)
        assert (np.abs(obs) <= RANGE).all()
        assert not any(sim.box in c.geom and c.dist < 0 for c in sim.data.contact)
    np.testing.assert_array_equal(obs, sim.reset(39))
    np.testing.assert_array_equal(sim.commands([0, 0]), sim.ref)
    action = policy([100, -100], np.ones(2))
    np.testing.assert_array_equal(action, [MAX_SHIFT, -MAX_SHIFT])
    initial = sim.data.qpos.copy()
    commands = sim.commands(action)
    np.testing.assert_array_equal(sim.data.qpos, initial)
    np.testing.assert_array_equal(commands[0], sim.ref[0])
    np.testing.assert_array_equal(commands[:, 14:], sim.ref[:, 14:])
    assert np.max(np.abs(commands[:, :14] - sim.ref[:, :14])) <= 0.55 + 1e-12
    with pytest.raises(ValueError):
        sim.commands([float("nan"), 0.0])


def test_replay_pair_in_existing_loader():
    results = ROOT / "task3/results"
    if not (results / "summary.json").exists():
        pytest.skip("Paired evaluation not generated")
    robot = load_robot_config(ROOT / "configs/robots/p7_i1_o6_bimanual.yaml")
    seed = json.loads((results / "summary.json").read_text())["demo_seed"]
    prior, rl = [load_episode(results / name, robot) for name in ("prior", "rl")]
    np.testing.assert_array_equal(prior.object_pose[0], rl.object_pose[0])
    np.testing.assert_array_equal(prior.qpos_raw[0], rl.qpos_raw[0])
    for ep, expected in ((prior, False), (rl, True)):
        assert ep.n_frames == N and ep.dt == pytest.approx(1 / FPS)
        assert ep.metadata["seed"] == seed and ep.has_evidence
        metrics = score(ep.object_pose[:, 2], ep.hand_object_contacts, 0)
        assert metrics["success"] == expected
        assert ep.stage_at(N - 1).startswith("lift")


def test_force_feedback_is_causal_bounded_and_independent():
    from p7_o6_force import FORCE_HZ, GripForce

    ctrl = GripForce(4.0)
    ctrl.update([0.0, 7.0])
    assert not ctrl.active and not ctrl.delta.any()
    ctrl.update([4.0, 4.0])
    assert ctrl.active and not ctrl.delta.any()
    for _ in range(2 * FORCE_HZ):
        old = ctrl.delta.copy()
        ctrl.update([0.0, 10.0])
        assert np.max(np.abs(ctrl.delta - old)) <= ctrl.max_rate / FORCE_HZ + 1e-12
    np.testing.assert_allclose(ctrl.delta, [ctrl.max_angle, -ctrl.max_angle])
    for _ in range(3 * FORCE_HZ):
        ctrl.update([10.0, 0.0])
    assert ctrl.delta[0] < 0 < ctrl.delta[1]
    with pytest.raises(ValueError):
        ctrl.update([np.nan, 1.0])


def test_force_rollout_changes_only_flexion_targets_and_resets(tmp_path):
    from p7_o6_force import DEFAULT_FORCE_N, FLEXION

    sim = GraspEnv()
    obs = sim.reset(10)
    result, log = sim.step(obs, record=True, force_target_n=DEFAULT_FORCE_N)
    cmd = log["qpos_target"]
    ref = sim.commands(obs)
    np.testing.assert_array_equal(cmd[: 9 * FPS + 1], ref[: 9 * FPS + 1])
    fixed = np.setdiff1d(np.arange(26), FLEXION)
    np.testing.assert_array_equal(cmd[:, fixed], ref[:, fixed])
    trim = log["grip_delta_rad"]
    assert np.max(np.abs(trim)) > 0.001
    np.testing.assert_allclose(
        (cmd - ref)[:, FLEXION], np.repeat(trim[:, :, None], 5, axis=2), atol=1e-12
    )
    assert result["success"]
    sim.save(tmp_path, result, log)
    robot = load_robot_config(ROOT / "configs/robots/p7_i1_o6_bimanual.yaml")
    replay = load_episode(tmp_path, robot)
    assert replay.metadata["force_control"]["target_per_hand_n"] == DEFAULT_FORCE_N
    np.testing.assert_allclose(replay.hand_normal_force, log["hand_normal_force"])
    assert not log["grip_active"][: 9 * FPS + 1].any()
    assert log["grip_active"][-1]
    sim.reset(10)
    assert sim.grip is None


def test_closed_loop_reduces_force_in_paired_grasp():
    sim = GraspEnv()
    action = np.array([0.035, -0.0146])
    sim.reset(10)
    before, a = sim.step(action, record=True)
    sim.reset(10)
    after, b = sim.step(action, record=True, force_target_n=5.0)
    assert before["success"] and after["success"]
    np.testing.assert_array_equal(
        a["mj_qpos"][: 9 * FPS + 1], b["mj_qpos"][: 9 * FPS + 1]
    )
    assert after["peak_force_n"] < before["peak_force_n"]
    assert after["mean_imbalance_n"] < before["mean_imbalance_n"]
    assert abs(after["mean_lift_force_n"] - 5) < abs(before["mean_lift_force_n"] - 5)
