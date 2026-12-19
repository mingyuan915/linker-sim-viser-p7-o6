"""Generate a physical P7+O6 grasp-and-lift episode in MuJoCo.

The box free joint is never assigned after model initialization. The robot is
torque controlled; contact forces and friction must support the box during the
lift. Saved static pregrasp/grasp poses provide the robot targets only.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

from generate_p7_o6_episode import (
    DEFAULT_MJCF,
    JOINT_NAMES,
    LEFT_ARM,
    RIGHT_ARM,
    REPO_ROOT,
    _load_course_model,
    _model_map,
    _name_id,
    _set_mimic_initial_state,
)
from view_p7_o6_keypose import _solve_hand_pose


DEFAULT_PREGRASP = REPO_ROOT / "data/keyposes/p7_o6_pregrasp.json"
DEFAULT_GRASP = REPO_ROOT / "data/keyposes/p7_o6_grasp.json"
DEFAULT_OUTPUT = REPO_ROOT / "data/episode_p7_o6_physics_grasp"
LEFT_HAND_BODY = "hand_left_lh_hand_base_link"
RIGHT_HAND_BODY = "hand_right_rh_hand_base_link"
ELBOW_BRANCH_EPSILON = 1e-3


def _load_robot_pose(path: Path) -> np.ndarray:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        names = document["joint_names"]
        values = np.asarray(document["qpos"], dtype=np.float64)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"cannot load keypose {path}: {exc}") from exc
    if names != list(JOINT_NAMES):
        raise ValueError(f"joint_names in {path} do not match P7+O6")
    if values.shape != (len(JOINT_NAMES),) or not np.all(np.isfinite(values)):
        raise ValueError(f"qpos in {path} must contain 26 finite values")
    return values


def _minimum_jerk(alpha: float) -> float:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return 10.0 * alpha**3 - 15.0 * alpha**4 + 6.0 * alpha**5


def _target_at(
    time_s: float, keyframes: tuple[tuple[float, str, np.ndarray], ...]
) -> np.ndarray:
    if time_s <= keyframes[0][0]:
        return keyframes[0][2].copy()
    if time_s >= keyframes[-1][0]:
        return keyframes[-1][2].copy()
    for (time0, _label0, pose0), (time1, _label1, pose1) in zip(
        keyframes, keyframes[1:]
    ):
        if time_s <= time1:
            blend = _minimum_jerk((time_s - time0) / (time1 - time0))
            return pose0 + blend * (pose1 - pose0)
    raise AssertionError("unreachable trajectory time")


def _solve_course_hand_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    joint_names: tuple[str, ...],
    target_xyz: np.ndarray,
    target_rotation: np.ndarray,
    reference_qpos: np.ndarray,
) -> tuple[float, float]:
    """Solve IK while keeping each elbow on its authored bending branch."""
    elbow_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_names[3])
    original_range = model.jnt_range[elbow_id].copy()
    if joint_names == LEFT_ARM:
        model.jnt_range[elbow_id, 0] = max(
            float(original_range[0]), ELBOW_BRANCH_EPSILON
        )
    elif joint_names == RIGHT_ARM:
        model.jnt_range[elbow_id, 1] = min(
            float(original_range[1]), -ELBOW_BRANCH_EPSILON
        )
    else:
        raise ValueError(f"unsupported course arm: {joint_names}")

    try:
        return _solve_hand_pose(
            model,
            data,
            body_name,
            joint_names,
            target_xyz,
            target_rotation,
            reference_qpos=reference_qpos,
            posture_weight=0.08,
        )
    finally:
        model.jnt_range[elbow_id] = original_range


def _build_cartesian_offset_pose(
    model: mujoco.MjModel,
    qpos_adr: np.ndarray,
    start_pose: np.ndarray,
    left_offset_xyz: np.ndarray,
    label: str,
    right_offset_xyz: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Offset both hands in Cartesian space while preserving orientation."""
    if right_offset_xyz is None:
        right_offset_xyz = left_offset_xyz
    data = mujoco.MjData(model)
    data.qpos[qpos_adr] = start_pose
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)

    left_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, LEFT_HAND_BODY)
    right_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, RIGHT_HAND_BODY)
    left_position = data.xpos[left_id].copy()
    right_position = data.xpos[right_id].copy()
    left_position += left_offset_xyz
    right_position += right_offset_xyz
    left_rotation = data.xmat[left_id].reshape(3, 3).copy()
    right_rotation = data.xmat[right_id].reshape(3, 3).copy()

    left_error = _solve_course_hand_pose(
        model,
        data,
        LEFT_HAND_BODY,
        LEFT_ARM,
        left_position,
        left_rotation,
        start_pose[: len(LEFT_ARM)],
    )
    right_error = _solve_course_hand_pose(
        model,
        data,
        RIGHT_HAND_BODY,
        RIGHT_ARM,
        right_position,
        right_rotation,
        start_pose[len(LEFT_ARM) : len(LEFT_ARM) + len(RIGHT_ARM)],
    )
    offset_pose = data.qpos[qpos_adr].copy()
    offset_pose[14:] = start_pose[14:]
    errors = {
        "left_position_m": float(left_error[0]),
        "left_orientation_rad": float(left_error[1]),
        "right_position_m": float(right_error[0]),
        "right_orientation_rad": float(right_error[1]),
    }
    if max(left_error[0], right_error[0]) > 0.01:
        raise RuntimeError(f"{label} IK position error is too large: {errors}")
    return offset_pose, errors


def _rotation_blend(
    start_rotation: np.ndarray, end_rotation: np.ndarray, alpha: float
) -> np.ndarray:
    """Interpolate two rotation matrices and project the result onto SO(3)."""
    mixed = (1.0 - alpha) * start_rotation + alpha * end_rotation
    u, _singular_values, vt = np.linalg.svd(mixed)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    return rotation


def _hand_frames(
    model: mujoco.MjModel, qpos_adr: np.ndarray, pose: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = mujoco.MjData(model)
    data.qpos[qpos_adr] = pose
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)
    left_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, LEFT_HAND_BODY)
    right_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, RIGHT_HAND_BODY)
    return (
        data.xpos[left_id].copy(),
        data.xmat[left_id].reshape(3, 3).copy(),
        data.xpos[right_id].copy(),
        data.xmat[right_id].reshape(3, 3).copy(),
    )


def _build_cartesian_path(
    model: mujoco.MjModel,
    qpos_adr: np.ndarray,
    start_pose: np.ndarray,
    end_pose: np.ndarray,
    finger_pose: np.ndarray,
    steps: int,
    label: str,
) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    """Build synchronized hand waypoints between two robot poses."""
    if steps < 1:
        raise ValueError("Cartesian path must contain at least one step")

    start_left_pos, start_left_rot, start_right_pos, start_right_rot = _hand_frames(
        model, qpos_adr, start_pose
    )
    end_left_pos, end_left_rot, end_right_pos, end_right_rot = _hand_frames(
        model, qpos_adr, end_pose
    )
    seed_pose = start_pose.copy()
    waypoints: list[np.ndarray] = []
    errors: list[dict[str, float]] = []

    for step in range(1, steps + 1):
        alpha = step / steps
        if step == steps:
            waypoint = end_pose.copy()
            waypoint[14:] = finger_pose[14:]
            waypoint_errors = {
                "alpha": alpha,
                "left_position_m": 0.0,
                "left_orientation_rad": 0.0,
                "right_position_m": 0.0,
                "right_orientation_rad": 0.0,
            }
        else:
            data = mujoco.MjData(model)
            data.qpos[qpos_adr] = seed_pose
            _set_mimic_initial_state(model, data)
            mujoco.mj_forward(model, data)
            left_reference = (
                (1.0 - alpha) * start_pose[: len(LEFT_ARM)]
                + alpha * end_pose[: len(LEFT_ARM)]
            )
            right_slice = slice(len(LEFT_ARM), len(LEFT_ARM) + len(RIGHT_ARM))
            right_reference = (
                (1.0 - alpha) * start_pose[right_slice]
                + alpha * end_pose[right_slice]
            )
            left_error = _solve_course_hand_pose(
                model,
                data,
                LEFT_HAND_BODY,
                LEFT_ARM,
                (1.0 - alpha) * start_left_pos + alpha * end_left_pos,
                _rotation_blend(start_left_rot, end_left_rot, alpha),
                left_reference,
            )
            right_error = _solve_course_hand_pose(
                model,
                data,
                RIGHT_HAND_BODY,
                RIGHT_ARM,
                (1.0 - alpha) * start_right_pos + alpha * end_right_pos,
                _rotation_blend(start_right_rot, end_right_rot, alpha),
                right_reference,
            )
            waypoint = data.qpos[qpos_adr].copy()
            waypoint[14:] = finger_pose[14:]
            waypoint_errors = {
                "alpha": alpha,
                "left_position_m": float(left_error[0]),
                "left_orientation_rad": float(left_error[1]),
                "right_position_m": float(right_error[0]),
                "right_orientation_rad": float(right_error[1]),
            }
            if max(left_error[0], right_error[0]) > 0.01:
                raise RuntimeError(
                    f"{label} waypoint {step}/{steps} IK position error is too "
                    f"large: {waypoint_errors}"
                )

        waypoints.append(waypoint)
        errors.append(waypoint_errors)
        seed_pose = waypoint

    return waypoints, errors


def _timed_waypoints(
    start_time: float,
    end_time: float,
    label: str,
    poses: list[np.ndarray],
) -> list[tuple[float, str, np.ndarray]]:
    duration = end_time - start_time
    return [
        (start_time + duration * index / len(poses), f"{label}_{index:02d}", pose)
        for index, pose in enumerate(poses, start=1)
    ]


def _hand_geom_ids(model: mujoco.MjModel, side: str) -> set[int]:
    prefix = f"hand_{side}_"
    geom_ids: set[int] = set()
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if body_name is not None and body_name.startswith(prefix):
            if int(model.geom_contype[geom_id]) != 0:
                geom_ids.add(geom_id)
    if not geom_ids:
        raise ValueError(f"no collision geoms found for {side} hand")
    return geom_ids


def _object_hand_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_geom_id: int,
    left_geom_ids: set[int],
    right_geom_ids: set[int],
) -> tuple[int, int, float, float]:
    left_count = 0
    right_count = 0
    left_normal_force = 0.0
    right_normal_force = 0.0
    contact_force = np.zeros(6, dtype=np.float64)
    for index in range(data.ncon):
        contact = data.contact[index]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 == object_geom_id:
            hand_geom = geom2
        elif geom2 == object_geom_id:
            hand_geom = geom1
        else:
            continue

        if hand_geom in left_geom_ids:
            side = "left"
        elif hand_geom in right_geom_ids:
            side = "right"
        else:
            continue
        mujoco.mj_contactForce(model, data, index, contact_force)
        normal_force = abs(float(contact_force[0]))
        if side == "left":
            left_count += 1
            left_normal_force += normal_force
        else:
            right_count += 1
            right_normal_force += normal_force
    return left_count, right_count, left_normal_force, right_normal_force


def generate_physics_grasp(
    mjcf_path: Path,
    pregrasp_path: Path,
    grasp_path: Path,
    output_dir: Path,
    fps: float,
    substeps: int,
    lift_height: float,
    squeeze_overdrive: float,
    finger_friction: float,
    impratio: float,
    noslip_iterations: int,
    force: bool,
    show_viewer: bool,
) -> dict[str, object]:
    if fps <= 0.0 or substeps < 1:
        raise ValueError("fps must be positive and substeps must be at least 1")
    if lift_height <= 0.0 or squeeze_overdrive < 0.0 or finger_friction <= 0.0:
        raise ValueError("lift height and friction must be positive; overdrive non-negative")
    if impratio < 1.0 or noslip_iterations < 0:
        raise ValueError("impratio must be at least 1 and noslip iterations non-negative")
    for path in (mjcf_path, pregrasp_path, grasp_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    telemetry_path = output_dir / "telemetry.npz"
    metadata_path = output_dir / "metadata.json"
    if not force and (telemetry_path.exists() or metadata_path.exists()):
        raise FileExistsError(f"refusing to overwrite {output_dir}; pass --force")

    pregrasp_pose = _load_robot_pose(pregrasp_path)
    grasp_pose = _load_robot_pose(grasp_path)
    model = _load_course_model(mjcf_path.resolve(), add_grip_pads=True)
    qpos_adr, dof_adr, actuator_adr = _model_map(model)

    # MuJoCo contacts are deliberately soft. Elliptic cones plus harder
    # tangential constraints reduce gravity-driven creep without inventing an
    # unrealistically large Coulomb coefficient. A small NoSlip pass removes
    # the remaining low-speed drift in the teaching grasp.
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.iterations = max(int(model.opt.iterations), 100)
    model.opt.impratio = impratio
    model.opt.noslip_iterations = noslip_iterations
    data = mujoco.MjData(model)

    joint_ids = np.asarray(
        [_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
    )
    joint_lo = model.jnt_range[joint_ids, 0]
    joint_hi = model.jnt_range[joint_ids, 1]
    for label, pose in (("pregrasp", pregrasp_pose), ("grasp", grasp_pose)):
        if np.any(pose < joint_lo) or np.any(pose > joint_hi):
            raise ValueError(f"{label} keypose exceeds a MuJoCo joint limit")

    left_geom_ids = _hand_geom_ids(model, "left")
    right_geom_ids = _hand_geom_ids(model, "right")
    for geom_id in left_geom_ids | right_geom_ids:
        model.geom_friction[geom_id, 0] = finger_friction

    zero_pose = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    zero_lift_pose, zero_lift_ik_errors = _build_cartesian_offset_pose(
        model,
        qpos_adr,
        zero_pose,
        np.array([0.0, 0.0, 0.22]),
        "zero-lift transfer",
    )
    side_clearance_pose, side_clearance_ik_errors = _build_cartesian_offset_pose(
        model,
        qpos_adr,
        pregrasp_pose,
        np.array([0.0, 0.07, 0.0]),
        "side-clearance transfer",
        np.array([0.0, -0.07, 0.0]),
    )
    transfer_pose, transfer_ik_errors = _build_cartesian_offset_pose(
        model,
        qpos_adr,
        side_clearance_pose,
        np.array([0.0, 0.0, 0.18]),
        "above-table transfer",
    )
    lift_pose, lift_ik_errors = _build_cartesian_offset_pose(
        model,
        qpos_adr,
        grasp_pose,
        np.array([0.0, 0.0, lift_height]),
        "object lift",
    )
    squeezed_pose = grasp_pose.copy()
    flexion_indices = np.asarray(
        [15, 16, 17, 18, 19, 21, 22, 23, 24, 25], dtype=np.int32
    )
    squeezed_pose[flexion_indices] = np.minimum(
        squeezed_pose[flexion_indices] + squeeze_overdrive,
        joint_hi[flexion_indices] - 1e-4,
    )
    lift_pose[14:] = squeezed_pose[14:]

    approach_pose = grasp_pose.copy()
    approach_pose[14:] = pregrasp_pose[14:]
    side_inward_path, side_inward_ik_errors = _build_cartesian_path(
        model,
        qpos_adr,
        side_clearance_pose,
        pregrasp_pose,
        pregrasp_pose,
        steps=6,
        label="side-inward approach",
    )
    grasp_approach_path, grasp_approach_ik_errors = _build_cartesian_path(
        model,
        qpos_adr,
        pregrasp_pose,
        approach_pose,
        pregrasp_pose,
        steps=6,
        label="open-hand grasp approach",
    )
    lift_path, lift_path_ik_errors = _build_cartesian_path(
        model,
        qpos_adr,
        squeezed_pose,
        lift_pose,
        squeezed_pose,
        steps=8,
        label="object lift",
    )
    lower_pose = squeezed_pose.copy()
    release_pose = grasp_pose.copy()
    release_pose[14:] = pregrasp_pose[14:]
    grasp_approach_return = [
        pose.copy() for pose in reversed(grasp_approach_path[:-1])
    ] + [pregrasp_pose.copy()]
    side_outward_path = [
        pose.copy() for pose in reversed(side_inward_path[:-1])
    ] + [side_clearance_pose.copy()]
    lower_path = [pose.copy() for pose in reversed(lift_path[:-1])] + [
        lower_pose.copy()
    ]

    grasp_gate_time = 20.0
    lift_end_time = 22.0
    lift_hold_end_time = 23.0
    keyframes_list: list[tuple[float, str, np.ndarray]] = [
        (0.0, "zero", zero_pose),
        (1.0, "zero_hold", zero_pose),
        (3.0, "zero_lift", zero_lift_pose),
        (4.0, "zero_lift_hold", zero_lift_pose),
        (6.0, "above_table_outside", transfer_pose),
        (7.0, "above_table_outside_hold", transfer_pose),
        (9.0, "side_clearance", side_clearance_pose),
        (10.0, "side_clearance_hold", side_clearance_pose),
    ]
    keyframes_list.extend(
        _timed_waypoints(10.0, 12.0, "side_inward", side_inward_path)
    )
    keyframes_list.append((13.0, "pregrasp_hold", pregrasp_pose))
    keyframes_list.extend(
        _timed_waypoints(13.0, 15.0, "grasp_approach", grasp_approach_path)
    )
    keyframes_list.extend(
        [
            (16.0, "approach_hold", approach_pose),
            (18.0, "close_and_squeeze", squeezed_pose),
            (grasp_gate_time, "grasp_hold", squeezed_pose),
        ]
    )
    keyframes_list.extend(
        _timed_waypoints(grasp_gate_time, lift_end_time, "lift", lift_path)
    )
    keyframes_list.append((lift_hold_end_time, "lift_hold", lift_pose))
    keyframes_list.extend(
        _timed_waypoints(lift_hold_end_time, 25.0, "lower", lower_path)
    )
    keyframes_list.extend(
        [
            (26.0, "lower_hold", lower_pose),
            (27.0, "release", release_pose),
        ]
    )
    keyframes_list.extend(
        _timed_waypoints(27.0, 28.5, "grasp_retreat", grasp_approach_return)
    )
    keyframes_list.append((29.0, "pregrasp_return_hold", pregrasp_pose))
    keyframes_list.extend(
        _timed_waypoints(29.0, 31.0, "side_outward", side_outward_path)
    )
    keyframes_list.extend(
        [
            (33.0, "above_table_outside_return", transfer_pose),
            (35.0, "zero_lift_return", zero_lift_pose),
            (37.0, "return_zero", zero_pose),
            (38.0, "done", zero_pose),
        ]
    )
    keyframes = tuple(keyframes_list)

    record_dt = 1.0 / fps
    model.opt.timestep = record_dt / substeps
    frame_count = int(round(keyframes[-1][0] * fps)) + 1
    data.qpos[qpos_adr] = zero_pose
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)

    arm_count = len(LEFT_ARM) + len(RIGHT_ARM)
    kp = np.concatenate(
        (np.full(arm_count, 220.0), np.full(len(JOINT_NAMES) - arm_count, 14.0))
    )
    kd = np.concatenate(
        (np.full(arm_count, 18.0), np.full(len(JOINT_NAMES) - arm_count, 0.9))
    )
    torque_limit = np.concatenate(
        (np.full(arm_count, 80.0), np.full(len(JOINT_NAMES) - arm_count, 2.5))
    )
    ctrl_lo = np.maximum(model.actuator_ctrlrange[actuator_adr, 0], -torque_limit)
    ctrl_hi = np.minimum(model.actuator_ctrlrange[actuator_adr, 1], torque_limit)

    object_joint_id = _name_id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "course_object_freejoint"
    )
    object_qpos_adr = int(model.jnt_qposadr[object_joint_id])
    object_dof_adr = int(model.jnt_dofadr[object_joint_id])
    object_geom_id = _name_id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "course_object_geom"
    )

    qpos = np.empty((frame_count, len(JOINT_NAMES)), dtype=np.float32)
    qvel = np.empty_like(qpos)
    qpos_target = np.empty_like(qpos)
    sim_time = np.empty(frame_count, dtype=np.float64)
    object_pose = np.empty((frame_count, 7), dtype=np.float32)
    object_velocity = np.empty((frame_count, 6), dtype=np.float32)
    hand_object_contacts = np.empty((frame_count, 2), dtype=np.int32)
    hand_normal_force = np.empty((frame_count, 2), dtype=np.float32)
    grasp_gate_frame = int(round(grasp_gate_time * fps))
    grasp_contact_window_frames = max(1, int(round(0.5 * fps)))
    prelift_bilateral_contact_fraction = 0.0

    def capture(frame: int) -> None:
        left_count, right_count, left_force, right_force = _object_hand_contact(
            model,
            data,
            object_geom_id,
            left_geom_ids,
            right_geom_ids,
        )
        qpos[frame] = data.qpos[qpos_adr]
        qvel[frame] = data.qvel[dof_adr]
        qpos_target[frame] = _target_at(data.time, keyframes)
        sim_time[frame] = data.time
        object_pose[frame] = data.qpos[object_qpos_adr : object_qpos_adr + 7]
        object_velocity[frame] = data.qvel[object_dof_adr : object_dof_adr + 6]
        hand_object_contacts[frame] = (left_count, right_count)
        hand_normal_force[frame] = (left_force, right_force)

    viewer_context = nullcontext(None)
    if show_viewer:
        try:
            from mujoco import viewer as mujoco_viewer

            viewer_context = mujoco_viewer.launch_passive(model, data)
        except Exception as exc:
            raise RuntimeError(
                "failed to open MuJoCo viewer; omit --viewer for headless generation"
            ) from exc

    with viewer_context as viewer:
        capture(0)
        wall_start = time.perf_counter()
        for frame in range(1, frame_count):
            for _ in range(substeps):
                target = _target_at(data.time, keyframes)
                torque = kp * (target - data.qpos[qpos_adr])
                torque -= kd * data.qvel[dof_adr]
                torque += data.qfrc_bias[dof_adr]
                data.ctrl[actuator_adr] = np.clip(torque, ctrl_lo, ctrl_hi)
                mujoco.mj_step(model, data)
            capture(frame)

            if frame == grasp_gate_frame:
                contact_start = max(0, frame - grasp_contact_window_frames + 1)
                recent_contacts = hand_object_contacts[contact_start : frame + 1]
                prelift_bilateral_contact_fraction = float(
                    np.mean(
                        (recent_contacts[:, 0] > 0)
                        & (recent_contacts[:, 1] > 0)
                    )
                )
                if prelift_bilateral_contact_fraction < 0.5:
                    raise RuntimeError(
                        "lift blocked: bilateral object contact was not stable "
                        "during the final 0.5 s grasp hold "
                        f"(fraction={prelift_bilateral_contact_fraction:.2f}, "
                        f"contacts={hand_object_contacts[frame].tolist()}, "
                        f"normal_force_N={hand_normal_force[frame].tolist()})"
                    )

            if viewer is not None and viewer.is_running():
                viewer.sync()
                deadline = wall_start + frame * record_dt
                time.sleep(max(0.0, deadline - time.perf_counter()))

    arrays = (
        qpos,
        qvel,
        qpos_target,
        sim_time,
        object_pose,
        object_velocity,
        hand_normal_force,
    )
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise RuntimeError("simulation produced NaN or infinite values")

    keyframe_times = {label: frame_time for frame_time, label, _pose in keyframes}
    settle_frame = int(round(keyframe_times["zero_hold"] * fps))
    lift_start = int(round(grasp_gate_time * fps))
    lift_end = int(round(lift_hold_end_time * fps)) + 1
    resting_height = float(object_pose[settle_frame, 2])
    lifted_height = float(np.max(object_pose[lift_start:lift_end, 2]))
    height_gain = lifted_height - resting_height
    lift_contacts = hand_object_contacts[lift_start:lift_end]
    both_hands_contact_fraction = float(
        np.mean((lift_contacts[:, 0] > 0) & (lift_contacts[:, 1] > 0))
    )
    grasp_success = bool(
        height_gain >= 0.75 * lift_height and both_hands_contact_fraction >= 0.5
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        telemetry_path,
        qpos=qpos,
        qvel=qvel,
        qpos_target=qpos_target,
        sim_time=sim_time,
        object_pose=object_pose,
        object_velocity=object_velocity,
        hand_object_contacts=hand_object_contacts,
        hand_normal_force=hand_normal_force,
    )
    metadata = {
        "schema_version": 1,
        "episode": output_dir.name,
        "source": "mujoco_contact_grasp",
        "robot": "p7_i1_o6_bimanual",
        "qpos_units": "radian",
        "qpos_order": list(JOINT_NAMES),
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": float(keyframes[-1][0]),
        "mujoco_timestep": float(model.opt.timestep),
        "substeps_per_frame": substeps,
        "keyframes": [
            {"time_s": frame_time, "label": label}
            for frame_time, label, _pose in keyframes
        ],
        "keypose_sources": {
            "pregrasp": str(pregrasp_path.resolve()),
            "grasp": str(grasp_path.resolve()),
        },
        "physics": {
            "box_mass_kg": 0.25,
            "finger_slide_friction": finger_friction,
            "finger_squeeze_overdrive_rad": squeeze_overdrive,
            "contact_solver": "Newton",
            "friction_cone": "elliptic",
            "friction_to_normal_impratio": impratio,
            "noslip_iterations": noslip_iterations,
            "box_pose_is_never_kinematically_assigned": True,
            "robot_starts_and_ends_at_zero": True,
        },
        "lift": {
            "commanded_height_m": lift_height,
            "measured_height_gain_m": height_gain,
            "prelift_bilateral_contact_fraction": (
                prelift_bilateral_contact_fraction
            ),
            "both_hands_contact_fraction": both_hands_contact_fraction,
            "success": grasp_success,
            "ik_errors": lift_ik_errors,
            "cartesian_path_ik_errors": lift_path_ik_errors,
        },
        "collision_free_transfer": {
            "zero_lift_offset_xyz_m": [0.0, 0.0, 0.22],
            "left_side_clearance_offset_from_pregrasp_xyz_m": [0.0, 0.07, 0.0],
            "right_side_clearance_offset_from_pregrasp_xyz_m": [0.0, -0.07, 0.0],
            "above_table_offset_from_side_clearance_xyz_m": [0.0, 0.0, 0.18],
            "zero_lift_ik_errors": zero_lift_ik_errors,
            "side_clearance_ik_errors": side_clearance_ik_errors,
            "above_table_ik_errors": transfer_ik_errors,
            "side_inward_path_ik_errors": side_inward_ik_errors,
            "grasp_approach_path_ik_errors": grasp_approach_ik_errors,
        },
        "telemetry": {
            "object_pose": "xyz_wxyz",
            "object_velocity": "linear_xyz_angular_xyz",
            "hand_object_contacts": "left_count_right_count",
            "hand_normal_force": "left_N_right_N",
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        "frames": frame_count,
        "duration_s": float(keyframes[-1][0]),
        "grasp_success": grasp_success,
        "object_height_gain_m": height_gain,
        "both_hands_contact_fraction": both_hands_contact_fraction,
        "prelift_bilateral_contact_fraction": (
            prelift_bilateral_contact_fraction
        ),
        "peak_left_normal_force_N": float(hand_normal_force[:, 0].max()),
        "peak_right_normal_force_N": float(hand_normal_force[:, 1].max()),
        "telemetry": str(telemetry_path),
        "metadata": str(metadata_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a contact-and-friction P7+O6 grasp episode."
    )
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--pregrasp", type=Path, default=DEFAULT_PREGRASP)
    parser.add_argument("--grasp", type=Path, default=DEFAULT_GRASP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--substeps", type=int, default=20)
    parser.add_argument("--lift-height", type=float, default=0.15)
    parser.add_argument("--squeeze-overdrive", type=float, default=0.12)
    parser.add_argument("--finger-friction", type=float, default=1.5)
    parser.add_argument("--impratio", type=float, default=10.0)
    parser.add_argument("--noslip-iterations", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    try:
        summary = generate_physics_grasp(
            mjcf_path=args.mjcf,
            pregrasp_path=args.pregrasp,
            grasp_path=args.grasp,
            output_dir=args.output,
            fps=args.fps,
            substeps=args.substeps,
            lift_height=args.lift_height,
            squeeze_overdrive=args.squeeze_overdrive,
            finger_friction=args.finger_friction,
            impratio=args.impratio,
            noslip_iterations=args.noslip_iterations,
            force=args.force,
            show_viewer=args.viewer,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print("[mujoco] physical P7+O6 grasp episode generated")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    if args.viewer:
        print("[mujoco] native viewer closed", flush=True)
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
