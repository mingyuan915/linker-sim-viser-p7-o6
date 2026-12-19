"""Inspect static P7+O6 bimanual grasp keyposes in MuJoCo.

No physics step is performed. Each requested pose is solved with 6D damped
least-squares IK, forwarded once, and held until the viewer is closed.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer as mujoco_viewer

from generate_p7_o6_episode import (
    CLOSED_HAND,
    DEFAULT_MJCF,
    JOINT_NAMES,
    LEFT_ARM,
    OPEN_HAND,
    RIGHT_ARM,
    _load_course_model,
    _model_map,
    _name_id,
    _set_mimic_initial_state,
)


POSES = ("zero", "pregrasp", "grasp", "lift")


def _rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return the world-frame rotation vector from current to target."""
    relative = target @ current.T
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    skew = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    )
    if angle < 1e-7:
        return 0.5 * skew
    return angle * skew / (2.0 * np.sin(angle))


def _desired_hand_rotation(side: str, toe_in_degrees: float) -> np.ndarray:
    """Build a palm-inward, fingers-forward hand-base orientation."""
    angle = np.deg2rad(toe_in_degrees)
    inward_sign = -1.0 if side == "left" else 1.0
    finger_direction = np.array(
        [np.cos(angle), inward_sign * np.sin(angle), 0.0]
    )
    palm_normal = np.array([0.0, inward_sign, 0.0])
    palm_normal -= finger_direction * np.dot(palm_normal, finger_direction)
    palm_normal /= np.linalg.norm(palm_normal)
    hand_y = np.cross(finger_direction, palm_normal)
    hand_y /= np.linalg.norm(hand_y)
    # Columns are the hand-base local +X (palm normal), +Y, +Z (fingers).
    return np.column_stack((palm_normal, hand_y, finger_direction))


def _solve_hand_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    joint_names: tuple[str, ...],
    target_xyz: np.ndarray,
    target_rotation: np.ndarray,
    max_iterations: int = 300,
    position_tolerance: float = 5e-4,
    rotation_tolerance: float = np.deg2rad(0.5),
    damping: float = 2e-2,
    orientation_weight: float = 0.25,
    reference_qpos: np.ndarray | None = None,
    posture_weight: float = 0.0,
) -> tuple[float, float]:
    """Move one hand base to a 6D target; return position/radian residuals."""
    body_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    joint_ids = np.asarray(
        [_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    )
    qpos_adr = model.jnt_qposadr[joint_ids]
    dof_adr = model.jnt_dofadr[joint_ids]
    lower = model.jnt_range[joint_ids, 0] + 1e-4
    upper = model.jnt_range[joint_ids, 1] - 1e-4
    if reference_qpos is not None:
        reference_qpos = np.asarray(reference_qpos, dtype=np.float64)
        if reference_qpos.shape != qpos_adr.shape:
            raise ValueError("IK reference_qpos must match the selected joints")
    jac_position = np.zeros((3, model.nv), dtype=np.float64)
    jac_rotation = np.zeros((3, model.nv), dtype=np.float64)

    position_residual = float("inf")
    rotation_residual = float("inf")
    for _ in range(max_iterations):
        mujoco.mj_forward(model, data)
        position_error = target_xyz - data.xpos[body_id]
        rotation_error = _rotation_error(
            target_rotation, data.xmat[body_id].reshape(3, 3)
        )
        position_residual = float(np.linalg.norm(position_error))
        rotation_residual = float(np.linalg.norm(rotation_error))
        if (
            position_residual <= position_tolerance
            and rotation_residual <= rotation_tolerance
        ):
            break

        mujoco.mj_jacBody(model, data, jac_position, jac_rotation, body_id)
        jacobian = np.vstack(
            (
                jac_position[:, dof_adr],
                orientation_weight * jac_rotation[:, dof_adr],
            )
        )
        error = np.concatenate(
            (position_error, orientation_weight * rotation_error)
        )
        regularized = jacobian @ jacobian.T + damping**2 * np.eye(6)
        pseudoinverse = jacobian.T @ np.linalg.solve(
            regularized, np.eye(regularized.shape[0])
        )
        update = pseudoinverse @ error
        if reference_qpos is not None and posture_weight > 0.0:
            nullspace = np.eye(len(joint_names)) - pseudoinverse @ jacobian
            posture_error = reference_qpos - data.qpos[qpos_adr]
            update += posture_weight * (nullspace @ posture_error)
        update_norm = float(np.linalg.norm(update))
        if update_norm > 0.08:
            update *= 0.08 / update_norm
        data.qpos[qpos_adr] = np.clip(
            data.qpos[qpos_adr] + update, lower, upper
        )

    mujoco.mj_forward(model, data)
    return position_residual, rotation_residual


def _object_geometry(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[np.ndarray, np.ndarray]:
    body_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "course_object")
    geom_id = _name_id(model, mujoco.mjtObj.mjOBJ_GEOM, "course_object_geom")
    return data.xpos[body_id].copy(), model.geom_size[geom_id].copy()


def _set_hand_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos_adr: np.ndarray,
    closed: bool,
) -> None:
    base = np.asarray(CLOSED_HAND if closed else OPEN_HAND, dtype=np.float64)
    for offset, names in ((14, JOINT_NAMES[14:20]), (20, JOINT_NAMES[20:26])):
        hand = base.copy()
        thumb_yaw_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, names[0])
        hand[0] = model.jnt_range[thumb_yaw_id, 1]
        data.qpos[qpos_adr[offset : offset + 6]] = hand


def main() -> int:
    parser = argparse.ArgumentParser(
        description="View one static P7+O6 bimanual grasp keypose."
    )
    parser.add_argument("--pose", choices=POSES, default="pregrasp")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument(
        "--pregrasp-offset",
        type=float,
        default=0.11,
        help="TCP distance outside each object's Y face in metres",
    )
    parser.add_argument(
        "--grasp-offset",
        type=float,
        default=0.055,
        help="TCP distance outside each object's Y face in metres",
    )
    parser.add_argument(
        "--lift-height",
        type=float,
        default=0.15,
        help="vertical lift distance in metres",
    )
    parser.add_argument(
        "--toe-in-degrees",
        type=float,
        default=12.0,
        help="inward angle of both hands from world +X",
    )
    args = parser.parse_args()

    if not args.mjcf.is_file():
        parser.error(f"MJCF not found: {args.mjcf}")
    if min(args.pregrasp_offset, args.grasp_offset, args.lift_height) < 0.0:
        parser.error("offsets and lift height must be non-negative")

    model = _load_course_model(args.mjcf.resolve())
    data = mujoco.MjData(model)
    qpos_adr, _dof_adr, _actuator_adr = _model_map(model)
    data.qpos[qpos_adr] = 0.0
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)

    residuals: dict[str, tuple[float, float]] = {}
    if args.pose != "zero":
        object_center, object_half_size = _object_geometry(model, data)
        side_offset = (
            args.pregrasp_offset if args.pose == "pregrasp" else args.grasp_offset
        )
        def targets_at(height: float) -> tuple[np.ndarray, np.ndarray]:
            return (
                np.array(
                    [
                        object_center[0],
                        object_center[1] + object_half_size[1] + side_offset,
                        height,
                    ]
                ),
                np.array(
                    [
                        object_center[0],
                        object_center[1] - object_half_size[1] - side_offset,
                        height,
                    ]
                ),
            )

        left_rotation = _desired_hand_rotation("left", args.toe_in_degrees)
        right_rotation = _desired_hand_rotation("right", args.toe_in_degrees)

        # Build lift from the grasp solution so the Cartesian move stays on a
        # continuous IK branch instead of solving the elevated pose from zero.
        left_target, right_target = targets_at(object_center[2])
        if args.pose == "lift":
            _solve_hand_pose(
                model,
                data,
                "hand_left_lh_hand_base_link",
                LEFT_ARM,
                left_target,
                left_rotation,
            )
            _solve_hand_pose(
                model,
                data,
                "hand_right_rh_hand_base_link",
                RIGHT_ARM,
                right_target,
                right_rotation,
            )
            left_target, right_target = targets_at(
                object_center[2] + args.lift_height
            )

        residuals["left"] = _solve_hand_pose(
            model,
            data,
            "hand_left_lh_hand_base_link",
            LEFT_ARM,
            left_target,
            left_rotation,
        )
        residuals["right"] = _solve_hand_pose(
            model,
            data,
            "hand_right_rh_hand_base_link",
            RIGHT_ARM,
            right_target,
            right_rotation,
        )
        _set_hand_pose(
            model, data, qpos_adr, closed=args.pose in ("grasp", "lift")
        )
        _set_mimic_initial_state(model, data)
        mujoco.mj_forward(model, data)

        print(
            f"[mujoco] pose={args.pose} "
            f"left_error={residuals['left'][0] * 1000:.1f}mm/"
            f"{np.rad2deg(residuals['left'][1]):.1f}deg "
            f"right_error={residuals['right'][0] * 1000:.1f}mm/"
            f"{np.rad2deg(residuals['right'][1]):.1f}deg",
            flush=True,
        )
    else:
        print("[mujoco] pose=zero", flush=True)

    print("[mujoco] static keypose; close the window to exit", flush=True)
    with mujoco_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(1.0 / 30.0)

    # Skip a known GLFW extension teardown crash on this workstation.
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
