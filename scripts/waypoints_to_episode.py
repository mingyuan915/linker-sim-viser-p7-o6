"""Generate a MuJoCo physics episode from recorded end-effector waypoints.

Students (or instructors) record a sparse list of bimanual waypoints in
``teach_p7_o6_viser.py`` (each storing left/right 6D hand poses, finger state,
and timing). This script:

1. Connects consecutive waypoints with synchronized Cartesian interpolation
   (linear position + SO(3) rotation blend) and sequential damped least-squares
   IK (seeded from the previous step with elbow-branch protection), or direct
   joint-space interpolation when requested.
2. Executes the resulting smooth minimum-jerk reference trajectory inside the
   torque-controlled MuJoCo course scene (table + free box + grip pads).
3. Writes a standard Viser-compatible episode (`telemetry.npz` + `metadata.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_p7_o6_episode import (
    DEFAULT_MJCF,
    JOINT_NAMES,
    LEFT_ARM,
    REPO_ROOT,
    RIGHT_ARM,
    _load_course_model,
    _model_map,
    _name_id,
    _set_mimic_initial_state,
)
from generate_p7_o6_physics_grasp import (
    LEFT_HAND_BODY,
    RIGHT_HAND_BODY,
    _hand_geom_ids,
    _object_hand_contact,
    _rotation_blend,
    _solve_course_hand_pose,
    _target_at,
    _timed_waypoints,
)

FLEXION_INDICES = np.asarray(
    [15, 16, 17, 18, 19, 21, 22, 23, 24, 25], dtype=np.int32
)


def _quat_to_mat(wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        raise ValueError(f"invalid zero quaternion: {wxyz}")
    q = q / norm
    mat = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def _pose_fk(
    model: mujoco.MjModel, qpos_adr: np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = mujoco.MjData(model)
    data.qpos[qpos_adr] = q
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


def _apply_squeeze(
    pose: np.ndarray,
    squeeze: bool,
    squeeze_overdrive: float,
    joint_hi: np.ndarray,
) -> np.ndarray:
    out = pose.copy()
    if squeeze and squeeze_overdrive > 0.0:
        out[FLEXION_INDICES] = np.minimum(
            out[FLEXION_INDICES] + squeeze_overdrive,
            joint_hi[FLEXION_INDICES] - 1e-4,
        )
    return out


def _solve_target_pose(
    model: mujoco.MjModel,
    qpos_adr: np.ndarray,
    left_pos: np.ndarray,
    left_rot: np.ndarray,
    right_pos: np.ndarray,
    right_rot: np.ndarray,
    seed_pose: np.ndarray,
    finger_qpos: np.ndarray,
    reference_pose: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    data = mujoco.MjData(model)
    data.qpos[qpos_adr] = seed_pose
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)

    left_err = _solve_course_hand_pose(
        model,
        data,
        LEFT_HAND_BODY,
        LEFT_ARM,
        left_pos,
        left_rot,
        reference_pose[: len(LEFT_ARM)],
    )
    right_err = _solve_course_hand_pose(
        model,
        data,
        RIGHT_HAND_BODY,
        RIGHT_ARM,
        right_pos,
        right_rot,
        reference_pose[len(LEFT_ARM) : len(LEFT_ARM) + len(RIGHT_ARM)],
    )
    solved = data.qpos[qpos_adr].copy()
    solved[14:] = finger_qpos
    return solved, {
        "left_position_m": float(left_err[0]),
        "left_orientation_rad": float(left_err[1]),
        "right_position_m": float(right_err[0]),
        "right_orientation_rad": float(right_err[1]),
    }


def _interpolate_cartesian_segment(
    model: mujoco.MjModel,
    qpos_adr: np.ndarray,
    start_pose: np.ndarray,
    end_pose: np.ndarray,
    start_frames: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    end_frames: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    steps: int,
    label: str,
    max_ik_error_m: float = 0.025,
) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    """Interpolate both hand targets in Cartesian space and solve sequential IK."""
    l_pos0, l_rot0, r_pos0, r_rot0 = start_frames
    l_pos1, l_rot1, r_pos1, r_rot1 = end_frames

    seed = start_pose.copy()
    poses: list[np.ndarray] = []
    errors: list[dict[str, float]] = []

    for step in range(1, steps + 1):
        alpha = step / steps
        fingers = (1.0 - alpha) * start_pose[14:] + alpha * end_pose[14:]
        if step == steps:
            pose = end_pose.copy()
            err = {
                "alpha": alpha,
                "left_position_m": 0.0,
                "left_orientation_rad": 0.0,
                "right_position_m": 0.0,
                "right_orientation_rad": 0.0,
            }
        else:
            l_pos = (1.0 - alpha) * l_pos0 + alpha * l_pos1
            r_pos = (1.0 - alpha) * r_pos0 + alpha * r_pos1
            l_rot = _rotation_blend(l_rot0, l_rot1, alpha)
            r_rot = _rotation_blend(r_rot0, r_rot1, alpha)
            ref = (1.0 - alpha) * start_pose + alpha * end_pose
            pose, ik_err = _solve_target_pose(
                model,
                qpos_adr,
                l_pos,
                l_rot,
                r_pos,
                r_rot,
                seed_pose=seed,
                finger_qpos=fingers,
                reference_pose=ref,
            )
            err = {"alpha": alpha, **ik_err}
            if max(ik_err["left_position_m"], ik_err["right_position_m"]) > max_ik_error_m:
                raise RuntimeError(
                    f"segment {label!r} step {step}/{steps} IK error too large: {ik_err}"
                )
        poses.append(pose)
        errors.append(err)
        seed = pose

    return poses, errors


def load_waypoints_file(path: Path) -> list[dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    waypoints = doc.get("waypoints")
    if not isinstance(waypoints, list) or len(waypoints) < 2:
        raise ValueError(
            f"{path} must contain a 'waypoints' list with at least 2 waypoints"
        )
    return waypoints


def build_keyframes_from_waypoints(
    model: mujoco.MjModel,
    qpos_adr: np.ndarray,
    waypoints: list[dict[str, Any]],
    *,
    squeeze_overdrive: float = 0.12,
    default_steps: int = 8,
    max_ik_error_m: float = 0.025,
) -> tuple[tuple[tuple[float, str, np.ndarray], ...], list[dict[str, Any]]]:
    """Expand sparse user waypoints into timed keyframes using Cartesian IK."""
    joint_ids = np.asarray(
        [_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
    )
    joint_lo = model.jnt_range[joint_ids, 0]
    joint_hi = model.jnt_range[joint_ids, 1]

    resolved_poses: list[np.ndarray] = []
    resolved_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    segment_reports: list[dict[str, Any]] = []

    prev_pose = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    for idx, wp in enumerate(waypoints):
        raw_q = wp.get("qpos")
        has_targets = "left_target" in wp and "right_target" in wp
        squeeze = bool(wp.get("squeeze", False))

        if raw_q is not None:
            q = np.asarray(raw_q, dtype=np.float64)
            if q.shape != (len(JOINT_NAMES),):
                raise ValueError(f"waypoint #{idx} qpos must have 26 entries")
            q = np.clip(q, joint_lo + 1e-4, joint_hi - 1e-4)
            fk_frames = _pose_fk(model, qpos_adr, q)

            # If the user manually edited left_target / right_target in JSON,
            # re-solve IK so the joint pose honors the edited 6D targets.
            if has_targets:
                l_pos = np.asarray(wp["left_target"]["position"], dtype=np.float64)
                l_rot = _quat_to_mat(wp["left_target"]["quaternion_wxyz"])
                r_pos = np.asarray(wp["right_target"]["position"], dtype=np.float64)
                r_rot = _quat_to_mat(wp["right_target"]["quaternion_wxyz"])
                pos_diff = max(
                    float(np.linalg.norm(l_pos - fk_frames[0])),
                    float(np.linalg.norm(r_pos - fk_frames[2])),
                )
                if pos_diff > 2e-3:
                    q, _err = _solve_target_pose(
                        model,
                        qpos_adr,
                        l_pos,
                        l_rot,
                        r_pos,
                        r_rot,
                        seed_pose=q if idx == 0 else prev_pose,
                        finger_qpos=q[14:],
                        reference_pose=q,
                    )
                    fk_frames = _pose_fk(model, qpos_adr, q)
        elif has_targets:
            l_pos = np.asarray(wp["left_target"]["position"], dtype=np.float64)
            l_rot = _quat_to_mat(wp["left_target"]["quaternion_wxyz"])
            r_pos = np.asarray(wp["right_target"]["position"], dtype=np.float64)
            r_rot = _quat_to_mat(wp["right_target"]["quaternion_wxyz"])
            fingers = np.asarray(
                wp.get("fingers", prev_pose[14:]), dtype=np.float64
            )
            q, _err = _solve_target_pose(
                model,
                qpos_adr,
                l_pos,
                l_rot,
                r_pos,
                r_rot,
                seed_pose=prev_pose,
                finger_qpos=fingers,
                reference_pose=prev_pose,
            )
            fk_frames = _pose_fk(model, qpos_adr, q)
        else:
            raise ValueError(
                f"waypoint #{idx} must specify 'qpos' or 'left_target'+'right_target'"
            )

        q = _apply_squeeze(q, squeeze, squeeze_overdrive, joint_hi)
        resolved_poses.append(q)
        resolved_frames.append(fk_frames)
        prev_pose = q

    keyframes: list[tuple[float, str, np.ndarray]] = []
    current_t = 0.0
    label0 = str(waypoints[0].get("label", "wp_00"))
    keyframes.append((0.0, label0, resolved_poses[0]))
    hold0 = float(waypoints[0].get("hold_s", 0.5))
    if hold0 > 0.0:
        current_t += hold0
        keyframes.append((current_t, f"{label0}_hold", resolved_poses[0]))

    for idx in range(1, len(waypoints)):
        wp = waypoints[idx]
        label = str(wp.get("label", f"wp_{idx:02d}"))
        duration = max(0.2, float(wp.get("duration_s", 2.0)))
        hold_s = max(0.0, float(wp.get("hold_s", 0.0)))
        interp_mode = str(wp.get("interpolate", "cartesian")).lower()
        steps = max(1, int(wp.get("steps", default_steps)))

        start_pose = resolved_poses[idx - 1]
        end_pose = resolved_poses[idx]
        start_fr = resolved_frames[idx - 1]
        end_fr = resolved_frames[idx]

        # Skip Cartesian IK when hands barely moved (e.g., pure finger close/open).
        hand_move = max(
            float(np.linalg.norm(end_fr[0] - start_fr[0])),
            float(np.linalg.norm(end_fr[2] - start_fr[2])),
        )
        t_start = current_t
        t_end = current_t + duration

        if interp_mode == "cartesian" and hand_move > 5e-3 and steps > 1:
            sub_poses, sub_errors = _interpolate_cartesian_segment(
                model,
                qpos_adr,
                start_pose,
                end_pose,
                start_fr,
                end_fr,
                steps=steps,
                label=label,
                max_ik_error_m=max_ik_error_m,
            )
            keyframes.extend(_timed_waypoints(t_start, t_end, label, sub_poses))
            max_pos_err = max(
                max(e["left_position_m"], e["right_position_m"]) for e in sub_errors
            )
            segment_reports.append(
                {
                    "segment": f"{waypoints[idx - 1].get('label', idx - 1)}->{label}",
                    "mode": "cartesian_ik",
                    "steps": steps,
                    "max_ik_position_error_m": max_pos_err,
                }
            )
        else:
            keyframes.append((t_end, label, end_pose))
            segment_reports.append(
                {
                    "segment": f"{waypoints[idx - 1].get('label', idx - 1)}->{label}",
                    "mode": "joint",
                    "steps": 1,
                    "max_ik_position_error_m": 0.0,
                }
            )

        current_t = t_end
        if hold_s > 0.0:
            current_t += hold_s
            keyframes.append((current_t, f"{label}_hold", end_pose))

    return tuple(keyframes), segment_reports


def generate_episode_from_waypoints(
    waypoints: list[dict[str, Any]],
    output_dir: Path,
    *,
    mjcf_path: Path = DEFAULT_MJCF,
    fps: float = 30.0,
    substeps: int = 20,
    squeeze_overdrive: float = 0.12,
    finger_friction: float = 1.5,
    impratio: float = 10.0,
    noslip_iterations: int = 2,
    force: bool = True,
    show_viewer: bool = False,
    waypoints_source: Path | None = None,
) -> dict[str, Any]:
    """Expand waypoints via IK and run MuJoCo physics simulation into an episode."""
    telemetry_path = output_dir / "telemetry.npz"
    metadata_path = output_dir / "metadata.json"
    if not force and (telemetry_path.exists() or metadata_path.exists()):
        raise FileExistsError(f"refusing to overwrite {output_dir}; pass --force")

    model = _load_course_model(mjcf_path.resolve(), add_grip_pads=True)
    qpos_adr, dof_adr, actuator_adr = _model_map(model)

    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.iterations = max(int(model.opt.iterations), 100)
    model.opt.impratio = impratio
    model.opt.noslip_iterations = noslip_iterations

    left_geom_ids = _hand_geom_ids(model, "left")
    right_geom_ids = _hand_geom_ids(model, "right")
    for geom_id in left_geom_ids | right_geom_ids:
        model.geom_friction[geom_id, 0] = finger_friction

    keyframes, segment_reports = build_keyframes_from_waypoints(
        model,
        qpos_adr,
        waypoints,
        squeeze_overdrive=squeeze_overdrive,
    )

    record_dt = 1.0 / fps
    model.opt.timestep = record_dt / substeps
    duration_s = float(keyframes[-1][0])
    frame_count = int(round(duration_s * fps)) + 1

    data = mujoco.MjData(model)
    data.qpos[qpos_adr] = keyframes[0][2]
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

    def capture(frame: int) -> None:
        left_c, right_c, left_f, right_f = _object_hand_contact(
            model, data, object_geom_id, left_geom_ids, right_geom_ids
        )
        qpos[frame] = data.qpos[qpos_adr]
        qvel[frame] = data.qvel[dof_adr]
        qpos_target[frame] = _target_at(data.time, keyframes)
        sim_time[frame] = data.time
        object_pose[frame] = data.qpos[object_qpos_adr : object_qpos_adr + 7]
        object_velocity[frame] = data.qvel[object_dof_adr : object_dof_adr + 6]
        hand_object_contacts[frame] = (left_c, right_c)
        hand_normal_force[frame] = (left_f, right_f)

    viewer_context = nullcontext(None)
    if show_viewer:
        from mujoco import viewer as mujoco_viewer

        viewer_context = mujoco_viewer.launch_passive(model, data)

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
            if viewer is not None and viewer.is_running():
                viewer.sync()
                deadline = wall_start + frame * record_dt
                time.sleep(max(0.0, deadline - time.perf_counter()))

    ref_frame = min(int(round(0.5 * fps)), frame_count - 1)
    resting_z = float(object_pose[ref_frame, 2])
    peak_z = float(np.max(object_pose[:, 2]))
    height_gain = peak_z - resting_z
    lifted_mask = object_pose[:, 2] >= resting_z + 0.02
    if np.any(lifted_mask):
        lifted_contacts = hand_object_contacts[lifted_mask]
        both_contact_frac = float(
            np.mean((lifted_contacts[:, 0] > 0) & (lifted_contacts[:, 1] > 0))
        )
    else:
        both_contact_frac = 0.0
    grasp_success = bool(height_gain >= 0.05 and both_contact_frac >= 0.5)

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

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "episode": output_dir.name,
        "source": "viser_waypoints_ik_mujoco",
        "robot": "p7_i1_o6_bimanual",
        "qpos_units": "radian",
        "qpos_order": list(JOINT_NAMES),
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "mujoco_timestep": float(model.opt.timestep),
        "substeps_per_frame": substeps,
        "keyframes": [
            {"time_s": frame_time, "label": label}
            for frame_time, label, _pose in keyframes
        ],
        "waypoints_source": str(waypoints_source) if waypoints_source else None,
        "segments": segment_reports,
        "physics": {
            "box_mass_kg": 0.25,
            "finger_slide_friction": finger_friction,
            "finger_squeeze_overdrive_rad": squeeze_overdrive,
            "contact_solver": "Newton",
            "friction_cone": "elliptic",
            "friction_to_normal_impratio": impratio,
            "noslip_iterations": noslip_iterations,
            "box_pose_is_never_kinematically_assigned": True,
        },
        "lift": {
            "measured_height_gain_m": height_gain,
            "both_hands_contact_fraction": both_contact_frac,
            "success": grasp_success,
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
        "duration_s": duration_s,
        "object_height_gain_m": height_gain,
        "both_hands_contact_fraction": both_contact_frac,
        "grasp_success": grasp_success,
        "peak_left_normal_force_N": float(hand_normal_force[:, 0].max()),
        "peak_right_normal_force_N": float(hand_normal_force[:, 1].max()),
        "output_dir": str(output_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Interpolate recorded bimanual waypoints with IK and simulate in MuJoCo."
    )
    parser.add_argument("--waypoints", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/episode_custom_waypoints",
    )
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--substeps", type=int, default=20)
    parser.add_argument("--squeeze-overdrive", type=float, default=0.12)
    parser.add_argument("--finger-friction", type=float, default=1.5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    waypoints = load_waypoints_file(args.waypoints)
    summary = generate_episode_from_waypoints(
        waypoints,
        args.output,
        mjcf_path=args.mjcf,
        fps=args.fps,
        substeps=args.substeps,
        squeeze_overdrive=args.squeeze_overdrive,
        finger_friction=args.finger_friction,
        force=args.force,
        show_viewer=args.viewer,
        waypoints_source=args.waypoints,
    )
    print("[waypoints->episode] generated successfully")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if args.viewer:
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
