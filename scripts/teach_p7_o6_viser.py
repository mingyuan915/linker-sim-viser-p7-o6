"""Browser-based interactive P7+O6 drag-to-teach & waypoint recorder in Viser.

Students drag 3D transform gizmos on the left/right hands directly inside the
browser while MuJoCo solves real-time damped least-squares IK (with elbow-branch
protection and optional collision clamping against the table and box).

Workflow:
1. Drag the left/right 3D gizmos to pose the arms; open or close fingers.
2. Click "Record Waypoint" at each key stage (e.g. zero -> lift -> pregrasp ->
   close -> lift_box -> release).
3. Click "Save Waypoints JSON" and/or "Simulate in MuJoCo" to interpolate
   between recorded end-effector poses with IK, run MuJoCo physics simulation,
   and emit a standard episode ready for ``scripts/replay.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import viser

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from edit_p7_o6_keypose import (
    _close_each_finger_to_contact,
    _environment_geom_ids,
    _limit_motion_at_collision,
    _matrix_to_quaternion,
    _quaternion_to_matrix,
)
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
    DEFAULT_GRASP,
    DEFAULT_PREGRASP,
    LEFT_HAND_BODY,
    RIGHT_HAND_BODY,
    _load_robot_pose,
    _solve_course_hand_pose,
)
from linker_sim_viser.config import load_robot_config
from linker_sim_viser.viewer import CourseScene, SceneRobot
from view_p7_o6_keypose import _set_hand_pose
from waypoints_to_episode import generate_episode_from_waypoints

ROBOT_CONFIG = REPO_ROOT / "configs/robots/p7_i1_o6_bimanual.yaml"
DEFAULT_WAYPOINTS_OUT = REPO_ROOT / "data/waypoints/student_waypoints.json"
DEFAULT_EPISODE_OUT = REPO_ROOT / "data/episode_student_custom"


class DragTeachSession:
    """Owns the MuJoCo IK state, Viser scene, gizmos, and recorded waypoints."""

    def __init__(
        self,
        server: viser.ViserServer,
        *,
        mjcf_path: Path = DEFAULT_MJCF,
        robot_config_path: Path = ROBOT_CONFIG,
        waypoints_out: Path = DEFAULT_WAYPOINTS_OUT,
        episode_out: Path = DEFAULT_EPISODE_OUT,
        initial_waypoints: list[dict[str, Any]] | None = None,
    ) -> None:
        self._server = server
        self._mjcf_path = mjcf_path.resolve()
        self._lock = threading.Lock()
        self._suppress_gizmo_cb = False
        self._gizmo_dirty = False
        self._pending_actions: list[str] = []

        # MuJoCo model for real-time IK, collision checking, and finger contact.
        self._model = _load_course_model(self._mjcf_path, add_grip_pads=True)
        self._data = mujoco.MjData(self._model)
        self._qpos_adr, _dof, _act = _model_map(self._model)
        self._env_geom_ids = _environment_geom_ids(self._model)
        self._left_body_id = _name_id(
            self._model, mujoco.mjtObj.mjOBJ_BODY, LEFT_HAND_BODY
        )
        self._right_body_id = _name_id(
            self._model, mujoco.mjtObj.mjOBJ_BODY, RIGHT_HAND_BODY
        )

        # Let the box rest cleanly on the table surface (z = 0.78 m) in the
        # static preview scene so fingers close onto the true resting surface.
        obj_joint_id = _name_id(
            self._model, mujoco.mjtObj.mjOBJ_JOINT, "course_object_freejoint"
        )
        obj_qadr = int(self._model.jnt_qposadr[obj_joint_id])
        self._data.qpos[self._qpos_adr] = 0.0
        self._data.qpos[obj_qadr : obj_qadr + 7] = [0.4, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0]
        _set_mimic_initial_state(self._model, self._data)
        mujoco.mj_forward(self._model, self._data)
        self._resting_box_pose = self._data.qpos[obj_qadr : obj_qadr + 7].copy()

        # Viser robot + static course table & resting box.
        robot_cfg = load_robot_config(robot_config_path)
        self._scene_robot = SceneRobot(server, urdf_path=robot_cfg.urdf_path)
        self._course_scene = CourseScene(
            server,
            self._resting_box_pose.reshape(1, 7).astype(np.float32),
        )

        # Draggable 3D transform controls at both hand base frames.
        l_pos, l_quat, r_pos, r_quat = self._current_hand_targets()
        self._left_gizmo = server.scene.add_transform_controls(
            "/targets/left_hand",
            scale=0.14,
            line_width=3.0,
            position=tuple(float(v) for v in l_pos),
            wxyz=tuple(float(v) for v in l_quat),
        )
        self._right_gizmo = server.scene.add_transform_controls(
            "/targets/right_hand",
            scale=0.14,
            line_width=3.0,
            position=tuple(float(v) for v in r_pos),
            wxyz=tuple(float(v) for v in r_quat),
        )

        @self._left_gizmo.on_update
        def _on_left_drag(_event: viser.ScenePointerEvent | Any) -> None:
            if not self._suppress_gizmo_cb:
                with self._lock:
                    self._gizmo_dirty = True

        @self._right_gizmo.on_update
        def _on_right_drag(_event: viser.ScenePointerEvent | Any) -> None:
            if not self._suppress_gizmo_cb:
                with self._lock:
                    self._gizmo_dirty = True

        self._waypoints: list[dict[str, Any]] = list(initial_waypoints or [])
        self._preview_handles: list[Any] = []

        self._build_gui(waypoints_out=waypoints_out, episode_out=episode_out)
        self._sync_robot_visual()
        self._refresh_waypoint_preview()

    def _build_gui(self, *, waypoints_out: Path, episode_out: Path) -> None:
        s = self._server

        with s.gui.add_folder("1. Drag & Hand"):
            btn_zero = s.gui.add_button("Reset to Zero")
            btn_pregrasp = s.gui.add_button("Load Preset: Pregrasp")
            btn_grasp = s.gui.add_button("Load Preset: Grasp")
            btn_open = s.gui.add_button("Open Hands")
            btn_close = s.gui.add_button("Close Fingers to Box")
            self._clamp_cb = s.gui.add_checkbox("Clamp Collisions", initial_value=True)
            gizmo_cb = s.gui.add_checkbox("Show 3D Gizmos", initial_value=True)
            self._ik_txt = s.gui.add_text("IK Error", initial_value="0.0 mm", disabled=True)

            btn_zero.on_click(lambda _: self._queue("reset_zero"))
            btn_pregrasp.on_click(lambda _: self._queue("load_pregrasp"))
            btn_grasp.on_click(lambda _: self._queue("load_grasp"))
            btn_open.on_click(lambda _: self._queue("open_hands"))
            btn_close.on_click(lambda _: self._queue("close_hands"))

            @gizmo_cb.on_update
            def _toggle_gizmos(_e: Any) -> None:
                self._left_gizmo.visible = gizmo_cb.value
                self._right_gizmo.visible = gizmo_cb.value

        with s.gui.add_folder("2. Record Waypoints"):
            self._label_txt = s.gui.add_text(
                "Label", initial_value=f"wp_{len(self._waypoints) + 1:02d}"
            )
            self._dur_slider = s.gui.add_slider(
                "Move Time (s)", min=0.5, max=6.0, step=0.5, initial_value=2.0
            )
            self._hold_slider = s.gui.add_slider(
                "Hold Time (s)", min=0.0, max=3.0, step=0.5, initial_value=0.5
            )
            self._interp_dd = s.gui.add_dropdown(
                "Interpolate",
                options=("cartesian", "joint"),
                initial_value="cartesian",
            )
            self._squeeze_cb = s.gui.add_checkbox(
                "Squeeze Fingers (+overdrive)", initial_value=False
            )
            btn_record = s.gui.add_button("Record Waypoint")
            btn_undo = s.gui.add_button("Undo Last")
            btn_clear = s.gui.add_button("Clear All")
            self._wp_list_md = s.gui.add_markdown("_No waypoints recorded yet._")

            btn_record.on_click(lambda _: self._queue("record"))
            btn_undo.on_click(lambda _: self._queue("undo"))
            btn_clear.on_click(lambda _: self._queue("clear"))

        with s.gui.add_folder("3. Save & Simulate"):
            self._wp_path_txt = s.gui.add_text(
                "Waypoints JSON", initial_value=str(waypoints_out)
            )
            self._ep_path_txt = s.gui.add_text(
                "Output Episode", initial_value=str(episode_out)
            )
            btn_save = s.gui.add_button("Save Waypoints JSON")
            btn_sim = s.gui.add_button("IK + Simulate in MuJoCo")
            self._status_txt = s.gui.add_text(
                "Status", initial_value="Ready: drag gizmos to pose", disabled=True
            )

            btn_save.on_click(lambda _: self._queue("save"))
            btn_sim.on_click(lambda _: self._queue("simulate"))

    def _queue(self, action: str) -> None:
        with self._lock:
            self._pending_actions.append(action)

    def _current_hand_targets(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        l_pos = self._data.xpos[self._left_body_id].copy()
        l_quat = _matrix_to_quaternion(
            self._data.xmat[self._left_body_id].reshape(3, 3)
        )
        r_pos = self._data.xpos[self._right_body_id].copy()
        r_quat = _matrix_to_quaternion(
            self._data.xmat[self._right_body_id].reshape(3, 3)
        )
        return l_pos, l_quat, r_pos, r_quat

    def _sync_gizmos_from_fk(self) -> None:
        l_pos, l_quat, r_pos, r_quat = self._current_hand_targets()
        self._suppress_gizmo_cb = True
        try:
            self._left_gizmo.position = tuple(float(v) for v in l_pos)
            self._left_gizmo.wxyz = tuple(float(v) for v in l_quat)
            self._right_gizmo.position = tuple(float(v) for v in r_pos)
            self._right_gizmo.wxyz = tuple(float(v) for v in r_quat)
        finally:
            self._suppress_gizmo_cb = False

    def _sync_robot_visual(self) -> None:
        q = self._data.qpos[self._qpos_adr]
        self._scene_robot.set_q_by_name(dict(zip(JOINT_NAMES, q)))

    def _apply_pose_qpos(self, q: np.ndarray, status: str) -> None:
        self._data.qpos[self._qpos_adr] = q
        _set_mimic_initial_state(self._model, self._data)
        mujoco.mj_forward(self._model, self._data)
        self._sync_gizmos_from_fk()
        self._sync_robot_visual()
        self._ik_txt.value = "0.0 mm"
        self._status_txt.value = status

    def _solve_from_gizmos(self) -> None:
        start_qpos = self._data.qpos.copy()
        current_q = self._data.qpos[self._qpos_adr].copy()

        l_pos = np.asarray(self._left_gizmo.position, dtype=np.float64)
        l_rot = _quaternion_to_matrix(np.asarray(self._left_gizmo.wxyz, dtype=np.float64))
        r_pos = np.asarray(self._right_gizmo.position, dtype=np.float64)
        r_rot = _quaternion_to_matrix(np.asarray(self._right_gizmo.wxyz, dtype=np.float64))

        l_err = _solve_course_hand_pose(
            self._model,
            self._data,
            LEFT_HAND_BODY,
            LEFT_ARM,
            l_pos,
            l_rot,
            reference_qpos=current_q[:7],
        )
        r_err = _solve_course_hand_pose(
            self._model,
            self._data,
            RIGHT_HAND_BODY,
            RIGHT_ARM,
            r_pos,
            r_rot,
            reference_qpos=current_q[7:14],
        )
        _set_mimic_initial_state(self._model, self._data)
        mujoco.mj_forward(self._model, self._data)

        if self._clamp_cb.value:
            blocked, pen = _limit_motion_at_collision(
                self._model,
                self._data,
                start_qpos,
                self._env_geom_ids,
                tolerance=0.0005,
            )
            if blocked:
                self._sync_gizmos_from_fk()
                self._status_txt.value = f"Collision clamped ({pen * 1000:.1f} mm)"
            else:
                self._status_txt.value = "Tracking gizmos"

        self._ik_txt.value = (
            f"L:{l_err[0] * 1000:.1f}mm | R:{r_err[0] * 1000:.1f}mm"
        )
        self._sync_robot_visual()

    def record_current_waypoint(self) -> dict[str, Any]:
        """Append the current robot pose and 6D hand targets to the waypoint list."""
        l_pos, l_quat, r_pos, r_quat = self._current_hand_targets()
        label = self._label_txt.value.strip() or f"wp_{len(self._waypoints) + 1:02d}"
        wp: dict[str, Any] = {
            "label": label,
            "duration_s": 0.0 if not self._waypoints else float(self._dur_slider.value),
            "hold_s": float(self._hold_slider.value),
            "interpolate": str(self._interp_dd.value),
            "steps": 8,
            "squeeze": bool(self._squeeze_cb.value),
            "left_target": {
                "position": l_pos.tolist(),
                "quaternion_wxyz": l_quat.tolist(),
            },
            "right_target": {
                "position": r_pos.tolist(),
                "quaternion_wxyz": r_quat.tolist(),
            },
            "qpos": self._data.qpos[self._qpos_adr].tolist(),
        }
        self._waypoints.append(wp)
        self._label_txt.value = f"wp_{len(self._waypoints) + 1:02d}"
        self._refresh_waypoint_preview()
        self._status_txt.value = f"Recorded #{len(self._waypoints)}: {label}"
        print(f"[teach-viser] recorded waypoint #{len(self._waypoints)}: {label}", flush=True)
        return wp

    def save_waypoints(self, path: Path) -> Path:
        if len(self._waypoints) < 2:
            raise ValueError("Record at least 2 waypoints before saving.")
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema_version": 1,
            "robot": "p7_i1_o6_bimanual",
            "joint_names": list(JOINT_NAMES),
            "waypoints": self._waypoints,
        }
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        self._status_txt.value = f"Saved {len(self._waypoints)} pts -> {path.name}"
        print(f"[teach-viser] saved waypoints: {path}", flush=True)
        return path

    def _refresh_waypoint_preview(self) -> None:
        for handle in self._preview_handles:
            handle.remove()
        self._preview_handles.clear()

        if not self._waypoints:
            self._wp_list_md.content = "_No waypoints recorded yet._"
            return

        lines: list[str] = []
        left_pts: list[list[float]] = []
        right_pts: list[list[float]] = []
        for idx, wp in enumerate(self._waypoints, start=1):
            sq = " [squeeze]" if wp.get("squeeze") else ""
            lines.append(
                f"{idx}. **{wp['label']}** ({wp['duration_s']:.1f}s, "
                f"hold {wp['hold_s']:.1f}s, {wp['interpolate']}){sq}"
            )
            lp = wp["left_target"]["position"]
            rp = wp["right_target"]["position"]
            left_pts.append(lp)
            right_pts.append(rp)
            self._preview_handles.append(
                self._server.scene.add_icosphere(
                    f"/waypoints/left_{idx}",
                    radius=0.014,
                    color=(80, 140, 220),
                    position=tuple(float(v) for v in lp),
                )
            )
            self._preview_handles.append(
                self._server.scene.add_icosphere(
                    f"/waypoints/right_{idx}",
                    radius=0.014,
                    color=(230, 130, 60),
                    position=tuple(float(v) for v in rp),
                )
            )
            self._preview_handles.append(
                self._server.scene.add_label(
                    f"/waypoints/label_{idx}",
                    text=f"{idx}:{wp['label']}",
                    position=(float(lp[0]), float(lp[1]), float(lp[2]) + 0.03),
                )
            )

        if len(left_pts) >= 2:
            for name, pts_list, col in (
                ("/waypoints/path_left", left_pts, (80, 140, 220)),
                ("/waypoints/path_right", right_pts, (230, 130, 60)),
            ):
                arr = np.asarray(pts_list, dtype=np.float32)
                segs = np.stack([arr[:-1], arr[1:]], axis=1)
                cols = np.broadcast_to(
                    np.asarray(col, dtype=np.uint8), segs.shape
                ).copy()
                self._preview_handles.append(
                    self._server.scene.add_line_segments(
                        name, points=segs, colors=cols, line_width=2.5
                    )
                )

        self._wp_list_md.content = "\n".join(lines)

    def step(self) -> None:
        """Process one tick of queued GUI actions and gizmo drags on main thread."""
        with self._lock:
            actions = list(self._pending_actions)
            self._pending_actions.clear()
            dirty = self._gizmo_dirty
            self._gizmo_dirty = False

        for action in actions:
            if action == "reset_zero":
                self._apply_pose_qpos(np.zeros(len(JOINT_NAMES)), "Reset to zero")
                dirty = False
            elif action == "load_pregrasp":
                if DEFAULT_PREGRASP.is_file():
                    self._apply_pose_qpos(
                        _load_robot_pose(DEFAULT_PREGRASP), "Loaded pregrasp preset"
                    )
                    dirty = False
                else:
                    self._status_txt.value = "Missing p7_o6_pregrasp.json"
            elif action == "load_grasp":
                if DEFAULT_GRASP.is_file():
                    self._apply_pose_qpos(
                        _load_robot_pose(DEFAULT_GRASP), "Loaded grasp preset"
                    )
                    dirty = False
                else:
                    self._status_txt.value = "Missing p7_o6_grasp.json"
            elif action == "open_hands":
                _set_hand_pose(self._model, self._data, self._qpos_adr, closed=False)
                _set_mimic_initial_state(self._model, self._data)
                mujoco.mj_forward(self._model, self._data)
                self._sync_robot_visual()
                self._status_txt.value = "Hands opened"
            elif action == "close_hands":
                _close_each_finger_to_contact(self._model, self._data, 0.0005)
                self._sync_robot_visual()
                self._status_txt.value = "Fingers closed to box contact"
            elif action == "record":
                self.record_current_waypoint()
            elif action == "undo":
                if self._waypoints:
                    removed = self._waypoints.pop()
                    self._refresh_waypoint_preview()
                    self._status_txt.value = f"Removed: {removed['label']}"
            elif action == "clear":
                self._waypoints.clear()
                self._label_txt.value = "wp_01"
                self._refresh_waypoint_preview()
                self._status_txt.value = "Cleared all waypoints"
            elif action == "save":
                try:
                    self.save_waypoints(Path(self._wp_path_txt.value.strip()))
                except Exception as exc:
                    self._status_txt.value = f"Error: {exc}"
            elif action == "simulate":
                try:
                    wp_path = self.save_waypoints(Path(self._wp_path_txt.value.strip()))
                    ep_dir = Path(self._ep_path_txt.value.strip())
                    self._status_txt.value = "Running IK + MuJoCo sim..."
                    summary = generate_episode_from_waypoints(
                        self._waypoints,
                        ep_dir,
                        mjcf_path=self._mjcf_path,
                        force=True,
                        waypoints_source=wp_path,
                    )
                    verdict = "PASS" if summary["grasp_success"] else "DONE"
                    self._status_txt.value = (
                        f"{verdict}: {summary['frames']}f, "
                        f"dZ={summary['object_height_gain_m']:+.3f}m"
                    )
                    print(
                        "[teach-viser] episode ready! Replay it with:\n"
                        f"  .venv/bin/python scripts/replay.py "
                        f"--robot p7_i1_o6_bimanual "
                        f"--episode {ep_dir} "
                        f"--viewer-config configs/viewer_p7_course.yaml",
                        flush=True,
                    )
                except Exception as exc:
                    self._status_txt.value = f"Sim error: {exc}"
                    print(f"[teach-viser] simulation failed: {exc}", flush=True)

        if dirty:
            self._solve_from_gizmos()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Interactive Viser drag-to-teach waypoint recorder for P7+O6."
    )
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--robot-config", type=Path, default=ROBOT_CONFIG)
    parser.add_argument("--load", type=Path, default=None, help="load existing waypoints JSON")
    parser.add_argument("--waypoints-out", type=Path, default=DEFAULT_WAYPOINTS_OUT)
    parser.add_argument("--episode-out", type=Path, default=DEFAULT_EPISODE_OUT)
    args = parser.parse_args()

    initial_waypoints: list[dict[str, Any]] = []
    if args.load is not None:
        doc = json.loads(args.load.read_text(encoding="utf-8"))
        initial_waypoints = list(doc.get("waypoints", []))

    server = viser.ViserServer(port=args.port)

    @server.on_client_connect
    def _init_camera(client: viser.ClientHandle) -> None:
        client.camera.position = (1.35, -1.25, 1.25)
        client.camera.look_at = (0.25, 0.0, 0.82)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    session = DragTeachSession(
        server,
        mjcf_path=args.mjcf,
        robot_config_path=args.robot_config,
        waypoints_out=args.waypoints_out,
        episode_out=args.episode_out,
        initial_waypoints=initial_waypoints,
    )
    print(
        f"[teach-viser] interactive P7+O6 waypoint studio -> http://localhost:{args.port}",
        flush=True,
    )

    try:
        while True:
            session.step()
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
