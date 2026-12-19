"""Open the static P7+O6 teaching scene in MuJoCo's native viewer.

This entry point never calls ``mj_step``. It is intended for scene adjustment
and for students to inspect the robot, table, object, lighting, and camera
without any state changing underneath them.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import mujoco
from mujoco import viewer as mujoco_viewer

from generate_p7_o6_episode import (
    DEFAULT_MJCF,
    _load_course_model,
    _model_map,
    _set_mimic_initial_state,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="View the static P7+O6 MuJoCo teaching scene."
    )
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    args = parser.parse_args()

    if not args.mjcf.is_file():
        parser.error(f"MJCF not found: {args.mjcf}")

    model = _load_course_model(args.mjcf.resolve())
    data = mujoco.MjData(model)
    qpos_adr, _dof_adr, _actuator_adr = _model_map(model)
    data.qpos[qpos_adr] = 0.0
    _set_mimic_initial_state(model, data)
    mujoco.mj_forward(model, data)

    print("[mujoco] static P7+O6 course scene; close the window to exit", flush=True)
    with mujoco_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(1.0 / 30.0)

    # The viewer context is closed and no files are pending at this point.
    # Skip a known GLFW extension teardown crash on this workstation.
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
