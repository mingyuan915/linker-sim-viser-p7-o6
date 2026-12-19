"""Compare open loop, learned XY and learned XY + force control in live MuJoCo."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from generate_p7_o6_episode import REPO_ROOT
from mujoco import viewer
from p7_o6_force import DEFAULT_FORCE_N
from p7_o6_residual_env import FPS, GraspEnv
from run_p7_o6_rl import policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument(
        "--force-target", type=float, default=DEFAULT_FORCE_N, help="Target N per hand"
    )
    parser.add_argument(
        "--policy", type=Path, default=REPO_ROOT / "task3/results/policy.json"
    )
    args = parser.parse_args()
    if not np.isfinite(args.force_target) or args.force_target <= 0 or args.seed < 0:
        parser.error("Use a positive force target and a non-negative seed")
    gains = np.array(json.loads(args.policy.read_text())["gains"])
    env = GraspEnv()
    m, d = env.model, env.data
    mode, paused, restart = 3, False, False

    def key(k):
        nonlocal mode, paused, restart
        if k in (ord("1"), ord("2"), ord("3"), ord("R")):
            if k != ord("R"):
                mode = k - ord("0")
            restart, paused = True, False
        elif k == 32:
            paused = not paused

    # Keep GUI synchronization out of the controller's contact state.
    display = mj.MjData(m)
    with viewer.launch_passive(
        m, display, key_callback=key, show_left_ui=False, show_right_ui=False
    ) as window:
        window.cam.lookat[:] = [0.4, 0, 0.87]
        window.cam.azimuth, window.cam.elevation, window.cam.distance = 149, -21, 1.07
        while window.is_running():
            restart = False
            selected = mode
            obs = env.reset(args.seed)
            action = policy(gains, obs) if selected > 1 else np.zeros(2)
            target = args.force_target if selected == 3 else None
            title = ("1  Prior", "2  Residual RL", "3  Residual RL + force")[
                selected - 1
            ]
            base = None
            for i, _, (_, _, left, right) in env.frames(action, target):
                if restart or not window.is_running():
                    break
                if i == FPS:
                    base = d.qpos[env.obj + 2]
                height = (d.qpos[env.obj + 2] - base) * 100 if base is not None else 0.0
                grip = env.grip
                status = "Off"
                if grip is not None:
                    status = (
                        f"{target:.1f} N / hand" if grip.active else "Waiting for grip"
                    )
                dl, dr = grip.delta if grip else (0.0, 0.0)
                display.qpos[:] = d.qpos
                display.qvel[:] = d.qvel
                display.time = d.time
                mj.mj_forward(m, display)
                while window.is_running() and not restart:
                    window.set_texts(
                        (
                            None,
                            None,
                            (
                                f"{title}\nSeed {args.seed}   {d.time:.1f} s   Lift {height:+.1f} cm\n"
                                f"Force control   {status}\nLeft   {left:.2f} N   {dl:+.4f} rad\n"
                                f"Right  {right:.2f} N   {dr:+.4f} rad\n"
                                "1 Prior   2 RL   3 RL+force   R Restart   Space Pause"
                            ),
                            "",
                        )
                    )
                    window.sync()
                    if not paused:
                        break
                    time.sleep(1 / FPS)
                    start = time.monotonic() - i / FPS
                if i == 0:
                    start = time.monotonic()
                time.sleep(max(0.0, start + (i + 1) / FPS - time.monotonic()))
            else:
                print(
                    f"{title}   seed={args.seed}   end lift={height:.2f} cm", flush=True
                )


if __name__ == "__main__":
    main()
    # Same GLFW teardown workaround as view_p7_o6_scene.py on this workstation.
    os._exit(0)
