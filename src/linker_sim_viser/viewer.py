"""Viser scene wrapper: URDF via `viser.extras.ViserUrdf` (yourdfpy under the hood).

`yourdfpy` resolves URDF `<mimic>` natively, so LinkerHand tendon coupling
works with no extra code. We load the URDF ourselves and hand it to
`ViserUrdf`, keeping direct access to the yourdfpy handle for FK.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import viser
import yourdfpy
from viser.extras import ViserUrdf


class SceneRobot:
    """One URDF-backed robot mounted under a scene subtree."""

    def __init__(
        self,
        server: viser.ViserServer,
        urdf_path: Path,
        root: str = "/robot",
    ) -> None:
        urdf_path = Path(urdf_path)
        self._urdf: yourdfpy.URDF = yourdfpy.URDF.load(
            str(urdf_path),
            build_scene_graph=True,
            build_collision_scene_graph=False,
            load_meshes=True,
            load_collision_meshes=False,
            filename_handler=partial(
                yourdfpy.filename_handler_magic, dir=urdf_path.parent
            ),
        )
        self._viser_urdf = ViserUrdf(
            server, urdf_or_path=self._urdf, root_node_name=root
        )
        self._joint_names: tuple[str, ...] = self._viser_urdf.get_actuated_joint_names()
        self._name_to_idx: dict[str, int] = {n: i for i, n in enumerate(self._joint_names)}
        self._cfg = np.zeros(len(self._joint_names), dtype=np.float32)

    @property
    def actuated_joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    @property
    def urdf(self) -> yourdfpy.URDF:
        return self._urdf

    def set_q_by_name(self, q_by_name: dict[str, float] | dict[str, np.floating]) -> None:
        for name, value in q_by_name.items():
            idx = self._name_to_idx.get(name)
            if idx is not None:
                self._cfg[idx] = float(value)
        self._viser_urdf.update_cfg(self._cfg)


# Exact geometry shared with scripts/generate_p7_o6_episode.py (`_load_course_model`),
# where MuJoCo half-extents are doubled into Viser full box dimensions and shifted by
# COURSE_SCENE_Z_OFFSET = 0.15 m.
COURSE_SCENE_Z_OFFSET = 0.15
COURSE_TABLE_TOP_POS = (0.6, 0.0, 0.54 + COURSE_SCENE_Z_OFFSET)
COURSE_TABLE_TOP_DIM = (0.60, 0.96, 0.06)
COURSE_TABLE_LEG_XY = ((-0.23, -0.39), (-0.23, 0.39), (0.23, -0.39), (0.23, 0.39))
COURSE_TABLE_LEG_Z = 0.255 + COURSE_SCENE_Z_OFFSET
COURSE_TABLE_LEG_DIM = (0.07, 0.07, 0.51)
COURSE_OBJECT_DIM = (0.06, 0.29, 0.12)


class CourseScene:
    """Static worktable + recorded free-object box for physics-free Viser replay."""

    def __init__(
        self,
        server: viser.ViserServer,
        object_pose: np.ndarray,
        *,
        object_dimensions: tuple[float, float, float] = COURSE_OBJECT_DIM,
        root: str = "/scene",
    ) -> None:
        if object_pose.ndim != 2 or object_pose.shape[1] != 7:
            raise ValueError(
                f"object_pose must have shape (T, 7) [xyz_wxyz]; got {object_pose.shape}"
            )
        self._poses = np.asarray(object_pose, dtype=np.float32)
        self._last_frame = -1

        server.scene.add_box(
            f"{root}/table/top",
            color=(82, 92, 102),
            dimensions=COURSE_TABLE_TOP_DIM,
            position=COURSE_TABLE_TOP_POS,
        )
        for index, (dx, dy) in enumerate(COURSE_TABLE_LEG_XY):
            server.scene.add_box(
                f"{root}/table/leg_{index}",
                color=(51, 59, 66),
                dimensions=COURSE_TABLE_LEG_DIM,
                position=(0.6 + dx, dy, COURSE_TABLE_LEG_Z),
            )

        pose0 = self._poses[0]
        self._box = server.scene.add_box(
            f"{root}/course_object",
            color=(235, 82, 31),
            dimensions=object_dimensions,
            position=tuple(float(v) for v in pose0[:3]),
            wxyz=tuple(float(v) for v in pose0[3:7]),
        )

    def update(self, frame: int) -> None:
        """Move the box to its recorded pose at `frame` without running physics."""
        f = max(0, min(int(frame), self._poses.shape[0] - 1))
        if f == self._last_frame:
            return
        self._last_frame = f
        pose = self._poses[f]
        self._box.position = tuple(float(v) for v in pose[:3])
        self._box.wxyz = tuple(float(v) for v in pose[3:7])
