"""Interactively edit a static P7+O6 keypose in MuJoCo.

The colored mocap frames are hand IK targets. MuJoCo physics is never stepped;
the arm pose is updated with damped least-squares IK and ``mj_forward`` only.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer as mujoco_viewer

from generate_p7_o6_episode import (
    DEFAULT_MJCF,
    JOINT_NAMES,
    LEFT_ARM,
    RIGHT_ARM,
    _load_course_model,
    _model_map,
    _name_id,
    _set_mimic_initial_state,
)
from view_p7_o6_keypose import (
    POSES,
    _desired_hand_rotation,
    _object_geometry,
    _set_hand_pose,
    _solve_hand_pose,
)


LEFT_BODY = "hand_left_lh_hand_base_link"
RIGHT_BODY = "hand_right_rh_hand_base_link"
LEFT_TARGET = "course_left_hand_target"
RIGHT_TARGET = "course_right_hand_target"
ENVIRONMENT_GEOMS = (
    "course_floor",
    "course_table_top",
    "course_table_leg_0",
    "course_table_leg_1",
    "course_table_leg_2",
    "course_table_leg_3",
    "course_object_geom",
)
FINGER_SPECS = (
    (
        "left thumb",
        "hand_left_lh_thumb_cmc_pitch",
        "hand_left_lh_thumb_",
    ),
    (
        "left index",
        "hand_left_lh_index_mcp_pitch",
        "hand_left_lh_index_",
    ),
    (
        "left middle",
        "hand_left_lh_middle_mcp_pitch",
        "hand_left_lh_middle_",
    ),
    (
        "left ring",
        "hand_left_lh_ring_mcp_pitch",
        "hand_left_lh_ring_",
    ),
    (
        "left pinky",
        "hand_left_lh_pinky_mcp_pitch",
        "hand_left_lh_pinky_",
    ),
    (
        "right thumb",
        "hand_right_rh_thumb_cmc_pitch",
        "hand_right_rh_thumb_",
    ),
    (
        "right index",
        "hand_right_rh_index_mcp_pitch",
        "hand_right_rh_index_",
    ),
    (
        "right middle",
        "hand_right_rh_middle_mcp_pitch",
        "hand_right_rh_middle_",
    ),
    (
        "right ring",
        "hand_right_rh_ring_mcp_pitch",
        "hand_right_rh_ring_",
    ),
    (
        "right pinky",
        "hand_right_rh_pinky_mcp_pitch",
        "hand_right_rh_pinky_",
    ),
)


def _body_id(model: mujoco.MjModel, name: str) -> int:
    return _name_id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def _mocap_id(model: mujoco.MjModel, body_name: str) -> int:
    mocap_id = int(model.body_mocapid[_body_id(model, body_name)])
    if mocap_id < 0:
        raise ValueError(f"body is not a mocap target: {body_name}")
    return mocap_id


def _matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quaternion, rotation.reshape(9))
    return quaternion


def _quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    rotation = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation, quaternion)
    return rotation.reshape(3, 3)


def _environment_geom_ids(model: mujoco.MjModel) -> set[int]:
    return {
        _name_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in ENVIRONMENT_GEOMS
    }


def _max_robot_environment_penetration(
    data: mujoco.MjData, environment_geom_ids: set[int]
) -> float:
    """Return the deepest robot/environment overlap in metres."""
    deepest = 0.0
    for index in range(data.ncon):
        contact = data.contact[index]
        first_is_environment = int(contact.geom1) in environment_geom_ids
        second_is_environment = int(contact.geom2) in environment_geom_ids
        if first_is_environment == second_is_environment:
            continue
        deepest = max(deepest, -float(contact.dist))
    return deepest


def _body_ids_with_prefix(model: mujoco.MjModel, prefix: str) -> set[int]:
    body_ids: set[int] = set()
    for body_id in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if name is not None and name.startswith(prefix):
            body_ids.add(body_id)
    if not body_ids:
        raise ValueError(f"no finger bodies found with prefix: {prefix}")
    return body_ids


def _finger_object_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_geom_id: int,
    finger_body_ids: set[int],
) -> tuple[bool, float]:
    """Return whether a finger touches the object and its deepest overlap."""
    has_contact = False
    deepest = 0.0
    for index in range(data.ncon):
        contact = data.contact[index]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 == object_geom_id:
            finger_geom = geom2
        elif geom2 == object_geom_id:
            finger_geom = geom1
        else:
            continue
        if int(model.geom_bodyid[finger_geom]) not in finger_body_ids:
            continue
        has_contact = True
        deepest = max(deepest, -float(contact.dist))
    return has_contact, deepest


def _close_each_finger_to_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    collision_tolerance: float,
    search_iterations: int = 16,
) -> None:
    """Close all ten digits independently until each contacts the object."""
    object_geom_id = _name_id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "course_object_geom"
    )
    statuses: list[str] = []

    for label, joint_name, body_prefix in FINGER_SPECS:
        joint_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        qpos_address = int(model.jnt_qposadr[joint_id])
        finger_body_ids = _body_ids_with_prefix(model, body_prefix)
        start = float(data.qpos[qpos_address])
        target = max(start, float(model.jnt_range[joint_id, 1]) - 1e-4)

        mujoco.mj_forward(model, data)
        start_contact, start_depth = _finger_object_contact(
            model, data, object_geom_id, finger_body_ids
        )
        if start_contact and start_depth >= collision_tolerance:
            statuses.append(f"{label}=already-contacting")
            continue

        data.qpos[qpos_address] = target
        _set_mimic_initial_state(model, data)
        mujoco.mj_forward(model, data)
        target_contact, target_depth = _finger_object_contact(
            model, data, object_geom_id, finger_body_ids
        )
        if not target_contact or target_depth <= collision_tolerance:
            state = "contact" if target_contact else "fully-closed/no-contact"
            statuses.append(f"{label}={state}")
            continue

        low = start
        high = target
        best = start
        for _ in range(search_iterations):
            angle = 0.5 * (low + high)
            data.qpos[qpos_address] = angle
            _set_mimic_initial_state(model, data)
            mujoco.mj_forward(model, data)
            _contact, depth = _finger_object_contact(
                model, data, object_geom_id, finger_body_ids
            )
            if depth <= collision_tolerance:
                low = angle
                best = angle
            else:
                high = angle

        data.qpos[qpos_address] = best
        _set_mimic_initial_state(model, data)
        mujoco.mj_forward(model, data)
        statuses.append(f"{label}=contact")

    print("[mujoco] finger closure: " + ", ".join(statuses), flush=True)


def _limit_motion_at_collision(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    start_qpos: np.ndarray,
    environment_geom_ids: set[int],
    tolerance: float,
    search_iterations: int = 14,
) -> tuple[bool, float]:
    """Keep a kinematic update at the last non-penetrating configuration."""
    candidate_qpos = data.qpos.copy()
    candidate_depth = _max_robot_environment_penetration(
        data, environment_geom_ids
    )

    data.qpos[:] = start_qpos
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)
    start_depth = _max_robot_environment_penetration(data, environment_geom_ids)

    # An already intersecting imported pose must still be allowed to move out.
    allowed_depth = max(start_depth, tolerance)
    if candidate_depth <= allowed_depth:
        data.qpos[:] = candidate_qpos
        _set_mimic_initial_state(model, data)
        mujoco.mj_forward(model, data)
        return False, candidate_depth

    low = 0.0
    high = 1.0
    best_qpos = start_qpos.copy()
    for _ in range(search_iterations):
        fraction = 0.5 * (low + high)
        data.qpos[:] = start_qpos + fraction * (candidate_qpos - start_qpos)
        _set_mimic_initial_state(model, data)
        mujoco.mj_forward(model, data)
        depth = _max_robot_environment_penetration(data, environment_geom_ids)
        if depth <= allowed_depth:
            low = fraction
            best_qpos[:] = data.qpos
        else:
            high = fraction

    data.qpos[:] = best_qpos
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)
    return True, _max_robot_environment_penetration(data, environment_geom_ids)


def _initial_targets(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pose: str,
    pregrasp_offset: float,
    grasp_offset: float,
    lift_height: float,
    toe_in_degrees: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    left_rotation = _desired_hand_rotation("left", toe_in_degrees)
    right_rotation = _desired_hand_rotation("right", toe_in_degrees)

    if pose == "zero":
        mujoco.mj_forward(model, data)
        left_id = _body_id(model, LEFT_BODY)
        right_id = _body_id(model, RIGHT_BODY)
        return (
            data.xpos[left_id].copy(),
            data.xmat[left_id].reshape(3, 3).copy(),
            data.xpos[right_id].copy(),
            data.xmat[right_id].reshape(3, 3).copy(),
        )

    object_center, object_half_size = _object_geometry(model, data)
    side_offset = pregrasp_offset if pose == "pregrasp" else grasp_offset
    height = object_center[2] + (lift_height if pose == "lift" else 0.0)
    left_position = np.array(
        [object_center[0], object_center[1] + object_half_size[1] + side_offset, height]
    )
    right_position = np.array(
        [object_center[0], object_center[1] - object_half_size[1] - side_offset, height]
    )
    return left_position, left_rotation, right_position, right_rotation


def _save_pose(
    output_path: Path,
    data: mujoco.MjData,
    qpos_adr: np.ndarray,
    left_mocap_id: int,
    right_mocap_id: int,
) -> None:
    document = {
        "joint_names": list(JOINT_NAMES),
        "qpos": data.qpos[qpos_adr].tolist(),
        "left_target": {
            "position": data.mocap_pos[left_mocap_id].tolist(),
            "quaternion_wxyz": data.mocap_quat[left_mocap_id].tolist(),
        },
        "right_target": {
            "position": data.mocap_pos[right_mocap_id].tolist(),
            "quaternion_wxyz": data.mocap_quat[right_mocap_id].tolist(),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"[mujoco] saved keypose: {output_path}", flush=True)


def _load_pose(
    input_path: Path,
    data: mujoco.MjData,
    qpos_adr: np.ndarray,
    left_mocap_id: int,
    right_mocap_id: int,
) -> None:
    try:
        document = json.loads(input_path.read_text(encoding="utf-8"))
        saved_names = document["joint_names"]
        saved_qpos = document["qpos"]
        left_target = document["left_target"]
        right_target = document["right_target"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot load keypose {input_path}: {exc}") from exc

    if saved_names != list(JOINT_NAMES):
        raise ValueError(
            f"joint_names in {input_path} do not match the P7+O6 configuration"
        )
    if len(saved_qpos) != len(JOINT_NAMES):
        raise ValueError(
            f"qpos in {input_path} has {len(saved_qpos)} values; "
            f"expected {len(JOINT_NAMES)}"
        )

    data.qpos[qpos_adr] = np.asarray(saved_qpos, dtype=np.float64)
    for target, mocap_id, label in (
        (left_target, left_mocap_id, "left_target"),
        (right_target, right_mocap_id, "right_target"),
    ):
        position = np.asarray(target.get("position"), dtype=np.float64)
        quaternion = np.asarray(target.get("quaternion_wxyz"), dtype=np.float64)
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError(f"invalid {label} in {input_path}")
        quaternion_norm = float(np.linalg.norm(quaternion))
        if quaternion_norm < 1e-8:
            raise ValueError(f"zero-length quaternion in {label} of {input_path}")
        data.mocap_pos[mocap_id] = position
        data.mocap_quat[mocap_id] = quaternion / quaternion_norm

    print(f"[mujoco] loaded keypose: {input_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Drag P7+O6 hand targets to edit a static MuJoCo keypose."
    )
    parser.add_argument("--pose", choices=POSES, default="pregrasp")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument(
        "--input",
        type=Path,
        help="load a previously saved keypose before editing",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/keyposes/p7_o6_keypose.json"),
    )
    parser.add_argument("--pregrasp-offset", type=float, default=0.11)
    parser.add_argument("--grasp-offset", type=float, default=0.055)
    parser.add_argument("--lift-height", type=float, default=0.15)
    parser.add_argument("--toe-in-degrees", type=float, default=12.0)
    parser.add_argument(
        "--collision-tolerance",
        type=float,
        default=0.0005,
        help="maximum permitted robot/environment penetration in metres",
    )
    parser.add_argument(
        "--show-collision-geoms",
        action="store_true",
        help="show robot collision meshes instead of visual meshes",
    )
    args = parser.parse_args()

    if not args.mjcf.is_file():
        parser.error(f"MJCF not found: {args.mjcf}")
    if args.input is not None and not args.input.is_file():
        parser.error(f"keypose input not found: {args.input}")
    if args.collision_tolerance < 0.0:
        parser.error("--collision-tolerance must be non-negative")

    model = _load_course_model(
        args.mjcf.resolve(), add_ik_targets=True, add_grip_pads=True
    )
    data = mujoco.MjData(model)
    qpos_adr, _dof_adr, _actuator_adr = _model_map(model)
    data.qpos[qpos_adr] = 0.0
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)

    left_mocap_id = _mocap_id(model, LEFT_TARGET)
    right_mocap_id = _mocap_id(model, RIGHT_TARGET)
    environment_geom_ids = _environment_geom_ids(model)
    if args.input is not None:
        try:
            _load_pose(
                args.input,
                data,
                qpos_adr,
                left_mocap_id,
                right_mocap_id,
            )
        except ValueError as exc:
            parser.error(str(exc))
    else:
        left_position, left_rotation, right_position, right_rotation = _initial_targets(
            model,
            data,
            args.pose,
            args.pregrasp_offset,
            args.grasp_offset,
            args.lift_height,
            args.toe_in_degrees,
        )
        data.mocap_pos[left_mocap_id] = left_position
        data.mocap_quat[left_mocap_id] = _matrix_to_quaternion(left_rotation)
        data.mocap_pos[right_mocap_id] = right_position
        data.mocap_quat[right_mocap_id] = _matrix_to_quaternion(right_rotation)
        _set_hand_pose(
            model, data, qpos_adr, closed=args.pose in ("grasp", "lift")
        )
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)

    initial_qpos = data.qpos.copy()
    initial_mocap_pos = data.mocap_pos.copy()
    initial_mocap_quat = data.mocap_quat.copy()
    initial_penetration = _max_robot_environment_penetration(
        data, environment_geom_ids
    )
    if initial_penetration > args.collision_tolerance:
        print(
            f"[mujoco] warning: loaded pose already penetrates the environment by "
            f"{initial_penetration * 1000:.2f} mm; move the targets outward first",
            flush=True,
        )

    pending = {"save": False, "print": False, "reset": False, "hand": None}

    def key_callback(keycode: int) -> None:
        if keycode == ord("S"):
            pending["save"] = True
        elif keycode == ord("P"):
            pending["print"] = True
        elif keycode == ord("R"):
            pending["reset"] = True
        elif keycode == ord("O"):
            pending["hand"] = False
        elif keycode == ord("C"):
            pending["hand"] = True

    print(
        "[mujoco] double-click a colored target; Ctrl+left-drag rotates, "
        "Ctrl+right-drag moves vertically, Ctrl+Shift+right-drag moves horizontally",
        flush=True,
    )
    print(
        "[mujoco] keys: S save, P print qpos, O open hands, C close hands, "
        "R reset targets",
        flush=True,
    )
    print("[mujoco] static IK mode: physics stepping is disabled", flush=True)

    with mujoco_viewer.launch_passive(
        model, data, key_callback=key_callback
    ) as viewer:
        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            if args.show_collision_geoms:
                viewer.opt.geomgroup[1] = 0
                viewer.opt.geomgroup[3] = 1
        collision_was_blocked = False
        while viewer.is_running():
            motion_start_qpos = data.qpos.copy()
            if pending["reset"]:
                data.qpos[:] = initial_qpos
                data.mocap_pos[:] = initial_mocap_pos
                data.mocap_quat[:] = initial_mocap_quat
                motion_start_qpos = data.qpos.copy()
                pending["reset"] = False

            if pending["hand"] is not None:
                if bool(pending["hand"]):
                    _close_each_finger_to_contact(
                        model, data, args.collision_tolerance
                    )
                else:
                    _set_hand_pose(model, data, qpos_adr, closed=False)
                pending["hand"] = None

            _solve_hand_pose(
                model,
                data,
                LEFT_BODY,
                LEFT_ARM,
                data.mocap_pos[left_mocap_id].copy(),
                _quaternion_to_matrix(data.mocap_quat[left_mocap_id]),
                max_iterations=8,
            )
            _solve_hand_pose(
                model,
                data,
                RIGHT_BODY,
                RIGHT_ARM,
                data.mocap_pos[right_mocap_id].copy(),
                _quaternion_to_matrix(data.mocap_quat[right_mocap_id]),
                max_iterations=8,
            )
            _set_mimic_initial_state(model, data)
            mujoco.mj_forward(model, data)
            collision_blocked, penetration = _limit_motion_at_collision(
                model,
                data,
                motion_start_qpos,
                environment_geom_ids,
                args.collision_tolerance,
            )
            if collision_blocked and not collision_was_blocked:
                print(
                    "[mujoco] collision boundary reached; robot motion stopped "
                    f"at {penetration * 1000:.2f} mm penetration",
                    flush=True,
                )
            collision_was_blocked = collision_blocked

            if pending["print"]:
                print(
                    "[mujoco] qpos="
                    + np.array2string(
                        data.qpos[qpos_adr], precision=6, separator=", "
                    ),
                    flush=True,
                )
                pending["print"] = False
            if pending["save"]:
                penetration = _max_robot_environment_penetration(
                    data, environment_geom_ids
                )
                if penetration > args.collision_tolerance:
                    print(
                        "[mujoco] keypose not saved: robot/environment penetration "
                        f"is {penetration * 1000:.2f} mm",
                        flush=True,
                    )
                else:
                    _save_pose(
                        args.output,
                        data,
                        qpos_adr,
                        left_mocap_id,
                        right_mocap_id,
                    )
                pending["save"] = False

            viewer.sync()
            time.sleep(1.0 / 60.0)

    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
