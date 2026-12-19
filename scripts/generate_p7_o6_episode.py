"""Generate a P7+O6 bimanual MuJoCo episode for the lesson demo.

The motion is produced by torque-controlled MuJoCo simulation. ``qpos`` in the
output contains the 26 actuated joints in the Viser robot-config order; mimic
finger joints stay inside MuJoCo and are reconstructed by the URDF during
Viser playback.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MJCF = (
    REPO_ROOT
    / "packages/linker-robot-assets/src/linker_robot_assets/assets/workstations"
    / "p7_i1_o6_bimanual/workstation.xml"
)
DEFAULT_OUTPUT = REPO_ROOT / "data/episode_p7_o6_mujoco"
COURSE_SCENE_Z_OFFSET = 0.15

LEFT_ARM = tuple(f"arm_left_L{i}_Joint" for i in range(1, 8))
RIGHT_ARM = tuple(f"arm_right_R{i}_Joint" for i in range(1, 8))
LEFT_HAND = (
    "hand_left_lh_thumb_cmc_yaw",
    "hand_left_lh_thumb_cmc_pitch",
    "hand_left_lh_index_mcp_pitch",
    "hand_left_lh_middle_mcp_pitch",
    "hand_left_lh_ring_mcp_pitch",
    "hand_left_lh_pinky_mcp_pitch",
)
RIGHT_HAND = (
    "hand_right_rh_thumb_cmc_yaw",
    "hand_right_rh_thumb_cmc_pitch",
    "hand_right_rh_index_mcp_pitch",
    "hand_right_rh_middle_mcp_pitch",
    "hand_right_rh_ring_mcp_pitch",
    "hand_right_rh_pinky_mcp_pitch",
)
JOINT_NAMES = LEFT_ARM + RIGHT_ARM + LEFT_HAND + RIGHT_HAND


def _pose(
    left_arm: tuple[float, ...],
    right_arm: tuple[float, ...],
    hand: tuple[float, ...],
) -> np.ndarray:
    return np.asarray(left_arm + right_arm + hand + hand, dtype=np.float64)


OPEN_HAND = (0.15, 0.08, 0.10, 0.10, 0.10, 0.10)
CLOSED_HAND = (0.95, 0.48, 1.20, 1.20, 1.15, 1.10)
HOME_LEFT = (0.0, -0.40, -0.50, 1.00, 0.0, -0.40, 0.0)
HOME_RIGHT = (0.0, 0.40, 0.50, -1.00, 0.0, 0.40, 0.0)
REACH_LEFT = (0.10, -0.48, -1.20, 1.15, 0.15, -0.32, 0.15)
REACH_RIGHT = (-0.10, 0.48, 1.20, -1.15, -0.15, 0.32, -0.15)
LIFT_LEFT = (-0.18, -0.70, -1.05, 1.05, 0.20, -0.25, 0.25)
LIFT_RIGHT = (0.18, 0.70, 1.05, -1.05, -0.20, 0.25, -0.25)

# time, label, desired 26-DoF pose. Repeated poses create explicit holds.
KEYFRAMES = (
    (0.0, "home", _pose(HOME_LEFT, HOME_RIGHT, OPEN_HAND)),
    (1.0, "home_hold", _pose(HOME_LEFT, HOME_RIGHT, OPEN_HAND)),
    (3.0, "reach", _pose(REACH_LEFT, REACH_RIGHT, OPEN_HAND)),
    (4.0, "reach_hold", _pose(REACH_LEFT, REACH_RIGHT, OPEN_HAND)),
    (5.0, "grasp", _pose(REACH_LEFT, REACH_RIGHT, CLOSED_HAND)),
    (6.5, "lift", _pose(LIFT_LEFT, LIFT_RIGHT, CLOSED_HAND)),
    (7.5, "lift_hold", _pose(LIFT_LEFT, LIFT_RIGHT, CLOSED_HAND)),
    (9.0, "return", _pose(HOME_LEFT, HOME_RIGHT, CLOSED_HAND)),
    (10.0, "release", _pose(HOME_LEFT, HOME_RIGHT, OPEN_HAND)),
    (11.0, "done", _pose(HOME_LEFT, HOME_RIGHT, OPEN_HAND)),
)


def _load_course_model(
    mjcf_path: Path,
    *,
    add_ik_targets: bool = False,
    add_grip_pads: bool = False,
) -> mujoco.MjModel:
    """Load the workstation with a presentation scene, without editing assets."""
    tree = ET.parse(mjcf_path)
    root = tree.getroot()

    # from_xml_string has no source directory, so make mesh references absolute
    # before adding course-only scene elements to the generated XML tree.
    compiler = root.find("compiler")
    mesh_dir = Path(compiler.get("meshdir", ".")) if compiler is not None else Path(".")
    for mesh in root.findall("./asset/mesh"):
        mesh_file = mesh.get("file")
        if mesh_file and not Path(mesh_file).is_absolute():
            mesh.set("file", str((mjcf_path.parent / mesh_dir / mesh_file).resolve()))
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)

    if root.find("statistic") is None:
        ET.SubElement(root, "statistic", center="0 0 0.85", extent="1.15")

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    if visual.find("global") is None:
        ET.SubElement(visual, "global", azimuth="135", elevation="-22")
    if visual.find("headlight") is None:
        ET.SubElement(
            visual,
            "headlight",
            ambient="0.35 0.35 0.35",
            diffuse="0.75 0.75 0.75",
            specular="0.15 0.15 0.15",
        )
    if visual.find("rgba") is None:
        ET.SubElement(visual, "rgba", haze="0.12 0.22 0.34 1")
    if visual.find("quality") is None:
        ET.SubElement(visual, "quality", shadowsize="4096")

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"MJCF has no worldbody: {mjcf_path}")
    if worldbody.find("./geom[@name='course_floor']") is None:
        ET.SubElement(
            worldbody,
            "geom",
            name="course_floor",
            type="plane",
            pos="0 0 -0.02",
            size="0 0 0.05",
            rgba="0.72 0.76 0.80 1",
            friction="1.0 0.005 0.0001",
        )
    if worldbody.find("./light[@name='course_key_light']") is None:
        ET.SubElement(
            worldbody,
            "light",
            name="course_key_light",
            pos="-1.5 -1.0 3.0",
            dir="0.35 0.2 -1",
            diffuse="0.8 0.8 0.8",
            castshadow="true",
        )

    # Fixed worktable. Its front edge starts at x=0.05 m, leaving clearance
    # around the torso while placing the top under the bimanual reach pose.
    if worldbody.find("./body[@name='course_table']") is None:
        table = ET.SubElement(worldbody, "body", name="course_table", pos="0.6 0 0")
        ET.SubElement(
            table,
            "geom",
            name="course_table_top",
            type="box",
            pos="0 0 0.54",
            size="0.30 0.48 0.03",
            rgba="0.32 0.36 0.40 1",
            friction="1.0 0.005 0.0001",
        )
        for index, (x, y) in enumerate(
            ((-0.23, -0.39), (-0.23, 0.39), (0.23, -0.39), (0.23, 0.39))
        ):
            ET.SubElement(
                table,
                "geom",
                name=f"course_table_leg_{index}",
                type="box",
                pos=f"{x} {y} 0.255",
                size="0.035 0.035 0.255",
                rgba="0.20 0.23 0.26 1",
                friction="1.0 0.005 0.0001",
            )

    # A free, lightweight box spans the gap between the inward-facing palms.
    # It begins 1 cm above the tabletop and settles before the grasp phase.
    if worldbody.find("./body[@name='course_object']") is None:
        course_object = ET.SubElement(
            worldbody, "body", name="course_object", pos="0.4 0 0.64"
        )
        ET.SubElement(course_object, "freejoint", name="course_object_freejoint")
        ET.SubElement(
            course_object,
            "geom",
            name="course_object_geom",
            type="box",
            size="0.03 0.145 0.060",
            mass="0.25",
            rgba="0.92 0.32 0.12 1",
            friction="1.2 0.01 0.001",
        )
        ET.SubElement(
            course_object,
            "site",
            name="course_object_center",
            type="sphere",
            size="0.008",
            rgba="1 0.85 0.15 1",
        )

    if add_ik_targets:
        target_specs = (
            ("course_left_hand_target", "0.15 0.75 0.85", "0.1 0.85 0.95 0.8"),
            ("course_right_hand_target", "0.15 -0.75 0.85", "1 0.45 0.1 0.8"),
        )
        for body_name, position, center_color in target_specs:
            target = ET.SubElement(
                worldbody,
                "body",
                name=body_name,
                mocap="true",
                pos=position,
            )
            ET.SubElement(
                target,
                "geom",
                name=f"{body_name}_center",
                type="sphere",
                size="0.028",
                rgba=center_color,
                contype="0",
                conaffinity="0",
            )
            for axis, endpoint, color in (
                ("x", "0.09 0 0", "0.9 0.15 0.15 0.9"),
                ("y", "0 0.09 0", "0.15 0.8 0.2 0.9"),
                ("z", "0 0 0.09", "0.15 0.35 0.95 0.9"),
            ):
                ET.SubElement(
                    target,
                    "geom",
                    name=f"{body_name}_{axis}",
                    type="capsule",
                    fromto=f"0 0 0 {endpoint}",
                    size="0.006",
                    rgba=color,
                    contype="0",
                    conaffinity="0",
                )

    if add_grip_pads:
        # Reuse each distal link's fitted collision mesh as the rubber pad.
        # A 1 mm contact margin adds compliance without a visibly oversized
        # capsule or a collision surface unrelated to the fingertip contour.
        for side, hand_prefix in (("left", "lh"), ("right", "rh")):
            pad_specs = (
                (
                    "thumb",
                    f"hand_{side}_{hand_prefix}_thumb_distal",
                ),
                (
                    "index",
                    f"hand_{side}_{hand_prefix}_index_distal",
                ),
                (
                    "middle",
                    f"hand_{side}_{hand_prefix}_middle_distal",
                ),
                (
                    "ring",
                    f"hand_{side}_{hand_prefix}_ring_distal",
                ),
                (
                    "pinky",
                    f"hand_{side}_{hand_prefix}_pinky_distal",
                ),
            )
            for finger, body_name in pad_specs:
                body = worldbody.find(f".//body[@name='{body_name}']")
                if body is None:
                    raise ValueError(f"cannot add grip pad; missing body {body_name}")
                collision_geom = next(
                    (
                        geom
                        for geom in body.findall("geom")
                        if (geom.get("class") or "").endswith("_collision")
                    ),
                    None,
                )
                if collision_geom is None:
                    raise ValueError(
                        f"cannot add grip pad; {body_name} has no collision geom"
                    )
                collision_geom.set("name", f"course_{side}_{finger}_grip_pad")
                collision_geom.set("condim", "4")
                collision_geom.set("margin", "0.001")
                collision_geom.set("friction", "1.5 0.02 0.001")
                collision_geom.set("solref", "0.01 1")
                collision_geom.set("solimp", "0.95 0.99 0.001")
                collision_geom.set("rgba", "0.15 0.9 0.35 0.45")

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    # Apply one shared vertical offset after parsing so scene tuning remains
    # relative: the table and free object's initial pose move together.
    table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "course_table")
    object_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "course_object_freejoint"
    )
    if table_id < 0 or object_joint_id < 0:
        raise ValueError("course scene must define course_table and course_object")
    model.body_pos[table_id, 2] += COURSE_SCENE_Z_OFFSET
    object_qpos_adr = int(model.jnt_qposadr[object_joint_id])
    model.qpos0[object_qpos_adr + 2] += COURSE_SCENE_Z_OFFSET
    return model


def smooth_target(time_s: float) -> np.ndarray:
    """Interpolate the teaching keyframes with minimum-jerk timing."""
    if time_s <= KEYFRAMES[0][0]:
        return KEYFRAMES[0][2].copy()
    if time_s >= KEYFRAMES[-1][0]:
        return KEYFRAMES[-1][2].copy()

    for (t0, _label0, q0), (t1, _label1, q1) in zip(KEYFRAMES, KEYFRAMES[1:]):
        if time_s <= t1:
            u = (time_s - t0) / (t1 - t0)
            blend = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            return q0 + blend * (q1 - q0)
    raise AssertionError("unreachable target time")


def _name_id(model: mujoco.MjModel, obj: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, obj, name)
    if idx < 0:
        raise ValueError(f"MuJoCo model is missing {obj.name}: {name}")
    return idx


def _model_map(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return qpos, dof and actuator addresses in JOINT_NAMES order."""
    qpos_adr: list[int] = []
    dof_adr: list[int] = []
    actuator_adr: list[int] = []
    for name in JOINT_NAMES:
        joint_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        actuator_id = _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_act")
        if int(model.actuator_trnid[actuator_id, 0]) != joint_id:
            raise ValueError(f"actuator {name}_act does not drive joint {name}")
        qpos_adr.append(int(model.jnt_qposadr[joint_id]))
        dof_adr.append(int(model.jnt_dofadr[joint_id]))
        actuator_adr.append(actuator_id)
    if len(set(qpos_adr)) != len(JOINT_NAMES):
        raise ValueError("actuated joints do not have unique scalar qpos addresses")
    return (
        np.asarray(qpos_adr, dtype=np.int32),
        np.asarray(dof_adr, dtype=np.int32),
        np.asarray(actuator_adr, dtype=np.int32),
    )


def _set_mimic_initial_state(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Initialize dependent O6 joints so the equality solver starts quietly."""
    pairs = (
        ("hand_left_lh_thumb_ip", "hand_left_lh_thumb_cmc_pitch", 1.8788),
        ("hand_left_lh_index_dip", "hand_left_lh_index_mcp_pitch", 0.89),
        ("hand_left_lh_middle_dip", "hand_left_lh_middle_mcp_pitch", 0.89),
        ("hand_left_lh_ring_dip", "hand_left_lh_ring_mcp_pitch", 0.89),
        ("hand_left_lh_pinky_dip", "hand_left_lh_pinky_mcp_pitch", 0.89),
        ("hand_right_rh_thumb_ip", "hand_right_rh_thumb_cmc_pitch", 1.86),
        ("hand_right_rh_index_dip", "hand_right_rh_index_mcp_pitch", 0.89),
        ("hand_right_rh_middle_dip", "hand_right_rh_middle_mcp_pitch", 0.89),
        ("hand_right_rh_ring_dip", "hand_right_rh_ring_mcp_pitch", 0.89),
        ("hand_right_rh_pinky_dip", "hand_right_rh_pinky_mcp_pitch", 0.89),
    )
    for dependent, driver, ratio in pairs:
        dependent_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, dependent)
        driver_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, driver)
        dependent_adr = int(model.jnt_qposadr[dependent_id])
        driver_adr = int(model.jnt_qposadr[driver_id])
        data.qpos[dependent_adr] = ratio * data.qpos[driver_adr]


def generate_episode(
    mjcf_path: Path,
    output_dir: Path,
    fps: float,
    substeps: int,
    force: bool,
    show_viewer: bool = False,
) -> dict[str, object]:
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    if substeps < 1:
        raise ValueError("substeps must be at least 1")
    if not mjcf_path.is_file():
        raise FileNotFoundError(f"MJCF not found: {mjcf_path}")

    telemetry_path = output_dir / "telemetry.npz"
    metadata_path = output_dir / "metadata.json"
    existing = [p for p in (telemetry_path, metadata_path) if p.exists()]
    if existing and not force:
        names = ", ".join(str(p) for p in existing)
        raise FileExistsError(f"refusing to overwrite {names}; pass --force")

    model = _load_course_model(mjcf_path.resolve())
    data = mujoco.MjData(model)
    qpos_adr, dof_adr, actuator_adr = _model_map(model)

    record_dt = 1.0 / fps
    model.opt.timestep = record_dt / substeps
    duration = float(KEYFRAMES[-1][0])
    frame_count = int(round(duration * fps)) + 1

    data.qpos[qpos_adr] = smooth_target(0.0)
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)

    arm_count = len(LEFT_ARM) + len(RIGHT_ARM)
    kp = np.concatenate(
        (np.full(arm_count, 220.0), np.full(len(JOINT_NAMES) - arm_count, 12.0))
    )
    kd = np.concatenate(
        (np.full(arm_count, 18.0), np.full(len(JOINT_NAMES) - arm_count, 0.8))
    )
    ctrl_lo = model.actuator_ctrlrange[actuator_adr, 0]
    ctrl_hi = model.actuator_ctrlrange[actuator_adr, 1]

    qpos = np.empty((frame_count, len(JOINT_NAMES)), dtype=np.float32)
    qvel = np.empty_like(qpos)
    qpos_target = np.empty_like(qpos)
    sim_time = np.empty(frame_count, dtype=np.float64)
    contacts = np.empty(frame_count, dtype=np.int32)
    ee_left = np.empty((frame_count, 3), dtype=np.float32)
    ee_right = np.empty((frame_count, 3), dtype=np.float32)
    left_site = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_left_tool0")
    right_site = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_right_tool0")
    object_joint = _name_id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "course_object_freejoint"
    )
    object_qpos_adr = int(model.jnt_qposadr[object_joint])
    object_pose = np.empty((frame_count, 7), dtype=np.float32)

    def capture(frame: int) -> None:
        qpos[frame] = data.qpos[qpos_adr]
        qvel[frame] = data.qvel[dof_adr]
        qpos_target[frame] = smooth_target(frame * record_dt)
        sim_time[frame] = data.time
        contacts[frame] = data.ncon
        ee_left[frame] = data.site_xpos[left_site]
        ee_right[frame] = data.site_xpos[right_site]
        object_pose[frame] = data.qpos[object_qpos_adr : object_qpos_adr + 7]

    viewer_context = nullcontext(None)
    if show_viewer:
        try:
            from mujoco import viewer as mujoco_viewer

            viewer_context = mujoco_viewer.launch_passive(model, data)
        except Exception as exc:
            raise RuntimeError(
                "failed to open the MuJoCo viewer; check that a desktop DISPLAY "
                "is available, or omit --viewer for headless generation"
            ) from exc

    with viewer_context as viewer:
        if viewer is not None:
            viewer.sync()
        capture(0)
        wall_start = time.perf_counter()
        for frame in range(1, frame_count):
            for _ in range(substeps):
                target = smooth_target(data.time)
                position_error = target - data.qpos[qpos_adr]
                torque = kp * position_error - kd * data.qvel[dof_adr]
                # qfrc_bias supplies gravity/Coriolis compensation in DoF order.
                torque += data.qfrc_bias[dof_adr]
                data.ctrl[actuator_adr] = np.clip(torque, ctrl_lo, ctrl_hi)
                mujoco.mj_step(model, data)
            capture(frame)

            if viewer is not None and viewer.is_running():
                viewer.sync()
                # Headless generation runs as fast as possible; the native
                # viewer is paced against wall time so the lesson motion is
                # shown at its recorded 1x speed.
                deadline = wall_start + frame * record_dt
                time.sleep(max(0.0, deadline - time.perf_counter()))

    arrays = (qpos, qvel, qpos_target, sim_time, ee_left, ee_right, object_pose)
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise RuntimeError("simulation produced NaN or infinite values")

    joint_lo = model.jnt_range[
        [_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES], 0
    ]
    joint_hi = model.jnt_range[
        [_name_id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES], 1
    ]
    tolerance = 1e-5
    if np.any(qpos < joint_lo - tolerance) or np.any(qpos > joint_hi + tolerance):
        raise RuntimeError("simulated actuated joint position exceeded its MJCF range")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        telemetry_path,
        qpos=qpos,
        qvel=qvel,
        qpos_target=qpos_target,
        sim_time=sim_time,
        contacts=contacts,
        ee_left=ee_left,
        ee_right=ee_right,
        object_pose=object_pose,
    )
    metadata: dict[str, object] = {
        "schema_version": 1,
        "episode": output_dir.name,
        "source": "mujoco_pd_simulation",
        "scene": "course_table_object",
        "object": {
            "name": "course_object",
            "pose_key": "object_pose",
            "pose_format": "xyz_wxyz",
            "size_xyz_m": [0.11, 0.29, 0.12],
            "mass_kg": 0.25,
        },
        "robot": "p7_i1_o6_bimanual",
        "frame_count": frame_count,
        "fps": fps,
        "dt": record_dt,
        "duration_s": duration,
        "mujoco_timestep": float(model.opt.timestep),
        "substeps_per_frame": substeps,
        "qpos_units": "radian",
        "qpos_order": list(JOINT_NAMES),
        "keyframes": [
            {"time_s": time_s, "label": label}
            for time_s, label, _pose_value in KEYFRAMES
        ],
        "mjcf": str(mjcf_path.resolve()),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    rms_error = float(np.sqrt(np.mean(np.square(qpos - qpos_target))))
    return {
        "frames": frame_count,
        "duration_s": duration,
        "rms_joint_error_rad": rms_error,
        "max_contacts": int(contacts.max()),
        "telemetry": str(telemetry_path),
        "metadata": str(metadata_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the P7+O6 MuJoCo lesson episode."
    )
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--substeps",
        type=int,
        default=20,
        help="MuJoCo integration steps per recorded frame (default: 20)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite telemetry.npz and metadata.json if present",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="show the native MuJoCo viewer and run the simulation in real time",
    )
    args = parser.parse_args()

    try:
        summary = generate_episode(
            mjcf_path=args.mjcf,
            output_dir=args.output,
            fps=args.fps,
            substeps=args.substeps,
            force=args.force,
            show_viewer=args.viewer,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print("[mujoco] P7+O6 lesson episode generated")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    if args.viewer:
        # On this Linux/GLFW stack, both the uv and Conda MuJoCo viewers can
        # segfault in extension teardown after the window has closed cleanly.
        # All episode files are already closed here; bypass only those finalizers.
        print("[mujoco] native viewer closed", flush=True)
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
