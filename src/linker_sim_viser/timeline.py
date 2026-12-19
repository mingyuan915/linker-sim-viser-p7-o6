"""Sidebar playback controls: frame slider, play/pause, speed presets, loop.

v0 keeps everything in the Viser sidebar. When curation gets cramped, switch
to a companion-DOM timeline (Path 2 in the design doc).
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import viser

from .episode import Episode


class PlaybackGUI:
    """Owns playback state + its Viser widgets. Drive it from the main loop.

    Timing model: `tick()` advances `frame` by `elapsed_wall_time * speed / dt`,
    accumulating fractional progress across ticks so speed changes stay smooth.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        n_frames: int,
        dt: float,
        speed_presets: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0),
        default_speed: float = 1.0,
        default_loop: bool = True,
    ) -> None:
        self._n_frames = n_frames
        self._dt = dt
        self._frame_f = 0.0                     # float accumulator
        self._last_tick_wall: float | None = None

        with server.gui.add_folder("Playback"):
            self._slider = server.gui.add_slider(
                "Frame", min=0, max=n_frames - 1, step=1, initial_value=0
            )
            self._play_btn = server.gui.add_button("Play")
            self._speed = server.gui.add_dropdown(
                "Speed",
                options=tuple(f"{s}x" for s in speed_presets),
                initial_value=f"{default_speed}x",
            )
            self._loop = server.gui.add_checkbox("Loop", initial_value=default_loop)
            self._time_label = server.gui.add_text(
                "Time", initial_value=self._format_time(0), disabled=True
            )

        self._playing = False
        self._play_btn.on_click(lambda _: self._toggle_play())
        self._slider.on_update(lambda _: self._on_scrub())

    @property
    def frame(self) -> int:
        return int(self._frame_f)

    def tick(self) -> None:
        """Call once per main-loop iteration."""
        now = time.monotonic()
        if not self._playing:
            self._last_tick_wall = now
            return
        if self._last_tick_wall is None:
            self._last_tick_wall = now
            return

        elapsed = now - self._last_tick_wall
        self._last_tick_wall = now
        speed = self._current_speed()
        self._frame_f += elapsed * speed / self._dt

        if self._frame_f >= self._n_frames:
            if self._loop.value:
                self._frame_f = self._frame_f % self._n_frames
            else:
                self._frame_f = float(self._n_frames - 1)
                self._set_playing(False)

        # Push to widgets. Guard against re-entering on_update on the slider.
        target = int(self._frame_f)
        if self._slider.value != target:
            self._slider.value = target
        self._time_label.value = self._format_time(target)

    def _current_speed(self) -> float:
        return float(self._speed.value.rstrip("x"))

    def _toggle_play(self) -> None:
        self._set_playing(not self._playing)

    def _set_playing(self, playing: bool) -> None:
        if self._playing == playing:
            return
        self._playing = playing
        self._play_btn.label = "Pause" if playing else "Play"
        self._last_tick_wall = None            # reset elapsed accumulator
        # Stable marker for external tools (e.g. Web window recorder) to
        # start/stop capture when the operator clicks Play/Pause.
        print(
            f"[linker-sim-viser] playing={'1' if playing else '0'}",
            flush=True,
        )

    def _on_scrub(self) -> None:
        # Viser hands us typed-in slider values verbatim, without clamping to
        # the widget's min/max -- so a client can send any frame number at all
        # (issue #11: typing past the end used to IndexError out of the main
        # loop and kill the server). Clamp, and snap the widget so the box
        # agrees with the frame being rendered.
        frame = max(0, min(int(self._slider.value), self._n_frames - 1))
        if self._slider.value != frame:
            self._slider.value = frame     # re-enters here once, then agrees
        if not self._playing:
            self._frame_f = float(frame)
            self._time_label.value = self._format_time(frame)

    def seek(self, frame: int) -> None:
        """Pause playback and jump directly to `frame` (clamped to valid range)."""
        target = max(0, min(int(frame), self._n_frames - 1))
        self._set_playing(False)
        self._frame_f = float(target)
        if self._slider.value != target:
            self._slider.value = target
        self._time_label.value = self._format_time(target)

    def _format_time(self, frame: int) -> str:
        t = frame * self._dt
        return f"{t:6.2f}s  ({frame}/{self._n_frames - 1})"


# High-signal keyframes offered in the quick-jump dropdown for classroom demos.
_JUMP_LABELS = (
    "zero",
    "zero_hold",
    "above_table_outside_hold",
    "side_clearance_hold",
    "pregrasp_hold",
    "approach_hold",
    "close_and_squeeze",
    "grasp_hold",
    "lift_hold",
    "lower_hold",
    "release",
    "pregrasp_return_hold",
    "done",
    # Fallback labels used by the shorter episode_p7_o6_mujoco demo.
    "home",
    "reach_hold",
    "grasp",
    "lift",
    "return",
)


class TelemetryHUD:
    """Sidebar readouts for stage, object height, contacts, forces, and tracking error."""

    def __init__(
        self,
        server: viser.ViserServer,
        episode: Episode,
        *,
        on_jump: Callable[[int], None] | None = None,
    ) -> None:
        self._ep = episode
        self._last_frame = -1
        self._resting_z: float | None = None
        if episode.object_pose is not None:
            # Prefer the settled zero_hold frame (~1 s) as baseline height.
            ref_frame = next(
                (f for f, lbl in episode.keyframes if lbl in ("zero_hold", "home_hold")),
                min(30, episode.n_frames - 1),
            )
            self._resting_z = float(episode.object_pose[ref_frame, 2])

        self._stage_txt = None
        self._obj_z_txt = None
        self._contacts_txt = None
        self._force_txt = None
        self._err_txt = None
        self._jump_map: dict[str, int] = {}

        with server.gui.add_folder("Trajectory Evidence"):
            if episode.keyframes:
                self._stage_txt = server.gui.add_text(
                    "Stage", initial_value=episode.stage_at(0), disabled=True
                )
            if episode.object_pose is not None:
                self._obj_z_txt = server.gui.add_text(
                    "Object Z", initial_value="-", disabled=True
                )
            if episode.hand_object_contacts is not None:
                self._contacts_txt = server.gui.add_text(
                    "Contacts L/R", initial_value="-", disabled=True
                )
            if episode.hand_normal_force is not None:
                self._force_txt = server.gui.add_text(
                    "Normal Force", initial_value="-", disabled=True
                )
            if (
                episode.qpos_target is not None
                and episode.qpos_raw is not None
                and episode.qpos_target.shape == episode.qpos_raw.shape
            ):
                self._err_txt = server.gui.add_text(
                    "Track Err (max)", initial_value="-", disabled=True
                )

            verdict = self._format_verdict(episode.metadata)
            if verdict:
                server.gui.add_text("Verdict", initial_value=verdict, disabled=True)

            if on_jump is not None and episode.keyframes:
                options: list[str] = ["(select stage)"]
                for kf_frame, label in episode.keyframes:
                    if label in _JUMP_LABELS:
                        opt = f"{label} @{kf_frame} ({kf_frame * episode.dt:.1f}s)"
                        options.append(opt)
                        self._jump_map[opt] = kf_frame
                if len(options) > 1:
                    jump_dd = server.gui.add_dropdown(
                        "Jump to Stage",
                        options=tuple(options),
                        initial_value=options[0],
                    )

                    @jump_dd.on_update
                    def _handle_jump(_event: viser.GuiEvent) -> None:
                        target = self._jump_map.get(jump_dd.value)
                        if target is not None:
                            on_jump(target)

        self.update(0)

    def update(self, frame: int) -> None:
        f = max(0, min(int(frame), self._ep.n_frames - 1))
        if f == self._last_frame:
            return
        self._last_frame = f

        if self._stage_txt is not None:
            self._stage_txt.value = self._ep.stage_at(f)

        if self._obj_z_txt is not None and self._ep.object_pose is not None:
            z = float(self._ep.object_pose[f, 2])
            dz = z - (self._resting_z if self._resting_z is not None else z)
            self._obj_z_txt.value = f"{z:.3f} m ({dz:+.3f} m)"

        if self._contacts_txt is not None and self._ep.hand_object_contacts is not None:
            left_c, right_c = (int(v) for v in self._ep.hand_object_contacts[f])
            if left_c > 0 and right_c > 0:
                tag = "BILATERAL"
            elif left_c > 0 or right_c > 0:
                tag = "ONE-SIDE"
            else:
                tag = "NONE"
            self._contacts_txt.value = f"L:{left_c}  R:{right_c}  [{tag}]"

        if self._force_txt is not None and self._ep.hand_normal_force is not None:
            left_n, right_n = (float(v) for v in self._ep.hand_normal_force[f])
            self._force_txt.value = f"L:{left_n:5.2f} N | R:{right_n:5.2f} N"

        if (
            self._err_txt is not None
            and self._ep.qpos_target is not None
            and self._ep.qpos_raw is not None
        ):
            err = np.abs(self._ep.qpos_target[f] - self._ep.qpos_raw[f])
            if err.shape[0] >= 26:
                arm_err = float(err[:14].max())
                hand_err = float(err[14:26].max())
                self._err_txt.value = f"arm {arm_err:.3f} | hand {hand_err:.3f} rad"
            else:
                self._err_txt.value = f"max {float(err.max()):.3f} rad"

    @staticmethod
    def _format_verdict(metadata: dict) -> str:
        lift = metadata.get("lift")
        if not isinstance(lift, dict):
            return ""
        status = "PASS" if lift.get("success") else "FAIL"
        dz = lift.get("measured_height_gain_m")
        contact_frac = lift.get("both_hands_contact_fraction")
        physics = metadata.get("physics") or {}
        free_box = physics.get("box_pose_is_never_kinematically_assigned")
        parts = [status]
        if isinstance(dz, (int, float)):
            parts.append(f"dZ={dz:.3f}m")
        if isinstance(contact_frac, (int, float)):
            parts.append(f"bilat={contact_frac * 100:.0f}%")
        if free_box is True:
            parts.append("free-box")
        return " | ".join(parts)
