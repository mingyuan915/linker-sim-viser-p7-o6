"""Main entry: launch ViserServer, load one episode, drive playback."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import viser

from .config import load_robot_config, load_viewer_config
from .episode import load_episode
from .timeline import PlaybackGUI, TelemetryHUD
from .trails import (
    GrowingTrail,
    add_keypose_stamps,
    compute_ee_positions,
    keypose_events_from_hand,
    keypose_events_from_keyframes,
)
from .viewer import CourseScene, SceneRobot


def run(
    robot_config_path: str | Path,
    episode_path: str | Path,
    viewer_config_path: str | Path | None = None,
    port: int | None = None,
) -> None:
    """Bring up the viewer for a single episode."""
    robot = load_robot_config(robot_config_path)
    episode = load_episode(episode_path, robot)

    viewer_cfg = (
        load_viewer_config(viewer_config_path)
        if viewer_config_path
        else load_viewer_config(
            Path(__file__).resolve().parents[2] / "configs" / "viewer.yaml"
        )
    )
    resolved_port = port if port is not None else viewer_cfg.port

    server = viser.ViserServer(port=resolved_port)
    scene = SceneRobot(server, urdf_path=robot.urdf_path)
    course_scene = (
        CourseScene(server, episode.object_pose)
        if episode.object_pose is not None
        else None
    )
    gui = PlaybackGUI(
        server,
        n_frames=episode.n_frames,
        dt=episode.dt,
        speed_presets=viewer_cfg.speed_presets,
        default_speed=viewer_cfg.default_speed,
        default_loop=viewer_cfg.loop,
    )
    hud = (
        TelemetryHUD(server, episode, on_jump=gui.seek)
        if episode.has_evidence
        else None
    )

    @server.on_client_connect
    def _init_camera(client: viser.ClientHandle) -> None:
        if course_scene is not None:
            client.camera.position = (1.35, -1.25, 1.25)
            client.camera.look_at = (0.25, 0.0, 0.82)
        else:
            # Workstation extent is ~0.5x0.6x1.6m centered near (0, 0, 0.7).
            client.camera.position = (1.6, -1.6, 1.2)
            client.camera.look_at = (0.0, 0.0, 0.9)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    trails: list[GrowingTrail] = []
    ee_xyz_by_label: dict[str, np.ndarray] = {}
    ee_color_by_label: dict[str, tuple[int, int, int]] = {}
    # EE FK positions feed both trails and keypose stamps; compute them if
    # either is enabled (cheap), but only build trail geometry when trails are on.
    if viewer_cfg.trails.enabled or viewer_cfg.keyposes.enabled:
        for ee in robot.ee_frames:
            xyz = compute_ee_positions(scene.urdf, episode.joint_positions, ee.link)
            ee_xyz_by_label[ee.label] = xyz
            ee_color_by_label[ee.label] = ee.color
            if viewer_cfg.trails.enabled:
                trails.append(
                    GrowingTrail(
                        server,
                        positions=xyz,
                        name=f"/trails/{ee.label}",
                        color=ee.color,
                    )
                )

    # Keypose stamps (opt-in): detect from SDK hand streams when present, or
    # project authored milestone keyframes onto the EE trails for MuJoCo episodes.
    if viewer_cfg.keyposes.enabled:
        label_by_side = {"left": "left_tcp", "right": "right_tcp"}
        if episode.hand_sdk:
            for side, sdk in episode.hand_sdk.items():
                label = label_by_side.get(side)
                if label is None or label not in ee_xyz_by_label:
                    continue
                events = keypose_events_from_hand(sdk, side=side)
                print(f"[linker-sim-viser] keyposes {side}-hand: {len(events)} event(s)")
                if events:
                    add_keypose_stamps(
                        server,
                        events=events,
                        ee_xyz_by_side={side: ee_xyz_by_label[label]},
                        color_by_side={side: ee_color_by_label[label]},
                    )
        elif episode.keyframes:
            sides = tuple(
                side for side, label in label_by_side.items() if label in ee_xyz_by_label
            )
            events = keypose_events_from_keyframes(episode.keyframes, sides=sides)
            print(f"[linker-sim-viser] keyposes from metadata: {len(events)} stamp(s)")
            if events:
                add_keypose_stamps(
                    server,
                    events=events,
                    ee_xyz_by_side={s: ee_xyz_by_label[label_by_side[s]] for s in sides},
                    color_by_side={s: ee_color_by_label[label_by_side[s]] for s in sides},
                )

    joint_names = tuple(episode.joint_positions.keys())
    joint_stack = _stack_joints(episode.joint_positions, joint_names)   # (T, J)

    print(f"[linker-sim-viser] episode={episode.name} frames={episode.n_frames} "
          f"dt={episode.dt:.4f}s -> http://localhost:{resolved_port}")

    last_rendered = -1
    while True:
        gui.tick()
        f = gui.frame
        if f != last_rendered:
            scene.set_q_by_name(dict(zip(joint_names, joint_stack[f])))
            if course_scene is not None:
                course_scene.update(f)
            if hud is not None:
                hud.update(f)
            for tr in trails:
                tr.update(f)
            last_rendered = f
        time.sleep(1.0 / 120.0)                # 120 Hz outer loop cap


def _stack_joints(joint_positions, joint_names):
    return np.stack([joint_positions[n] for n in joint_names], axis=1)
