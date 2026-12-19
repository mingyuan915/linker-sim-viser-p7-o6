"""One-decision residual grasp task. All distances in metres, angles in radians."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from generate_p7_o6_episode import (
    DEFAULT_MJCF,
    JOINT_NAMES,
    REPO_ROOT,
    _load_course_model,
    _model_map,
    _set_mimic_initial_state,
)
from generate_p7_o6_physics_grasp import (
    LEFT_HAND_BODY,
    RIGHT_HAND_BODY,
    _hand_geom_ids,
    _object_hand_contact,
)
from p7_o6_force import FLEXION, FORCE_HZ, GripForce
from view_p7_o6_keypose import _rotation_error

PRIOR = REPO_ROOT / "data/episode_p7_o6_physics_grasp"
FPS, SUBSTEPS = 30, 30
START, END = 9, 23
RANGE = np.array([0.040, 0.025])
MAX_SHIFT = 0.035
N = (END - START) * FPS + 1


def perturbation(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-RANGE, RANGE, 2)


def score(z, contacts, alignment_error):
    """Use settled height as zero. Check all 16 samples spanning the last 0.5 s."""
    dz = z - z[FPS]
    bilateral = (contacts > 0).all(axis=1)
    hold = slice(-FPS // 2 - 1, None)
    minimum = float(dz[hold].min())
    fraction = float(bilateral[hold].mean())
    success = minimum >= 0.10 and fraction == 1.0
    # Dense pre-close registration feedback, then real lift/contact outcomes.
    reward = (
        3 * np.exp(-alignment_error / 0.020)
        + bilateral[(19 - START) * FPS : (21 - START) * FPS].mean()
        + 2 * np.clip(minimum / 0.15, 0, 1)
        + fraction
        + 2 * success
    )
    return {
        "reward": float(reward),
        "success": success,
        "min_hold_m": minimum,
        "peak_m": float(dz.max()),
        "bilateral_hold": fraction,
        "alignment_m": float(alignment_error),
    }


class GraspEnv:
    """Contextual bandit. One bounded XY action moves both wrists together."""

    def __init__(self):
        self.meta = json.loads((PRIOR / "metadata.json").read_text())
        if self.meta["qpos_order"] != list(JOINT_NAMES) or self.meta["fps"] != FPS:
            raise ValueError("Unexpected P7+O6 prior joint order or fps")
        with np.load(PRIOR / "telemetry.npz") as ep:
            self.ref = ep["qpos_target"][START * FPS : END * FPS + 1].astype(float)
        m = self.model = _load_course_model(DEFAULT_MJCF, add_grip_pads=True)
        # Match the supplied successful demonstration for BOTH policies.
        m.opt.timestep = 1 / (FPS * SUBSTEPS)
        m.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        m.opt.iterations = max(m.opt.iterations, 100)
        m.opt.impratio = 10
        m.opt.noslip_iterations = 2
        self.left, self.right = (_hand_geom_ids(m, s) for s in ("left", "right"))
        m.geom_friction[list(self.left | self.right), 0] = 1.5
        self.box = m.geom("course_object_geom").id
        joint = m.joint("course_object_freejoint")
        self.obj = int(joint.qposadr[0])
        self.vel = int(joint.dofadr[0])
        self.q, self.v, self.u = _model_map(m)
        self.hands = [m.body(name).id for name in (LEFT_HAND_BODY, RIGHT_HAND_BODY)]
        self.kp = np.repeat([220.0, 14.0], [14, 12])
        self.kd = np.repeat([18.0, 0.9], [14, 12])
        limit = np.repeat([80.0, 2.5], [14, 12])
        lo, hi = m.actuator_ctrlrange[self.u].T
        self.bounds = np.maximum(lo, -limit), np.minimum(hi, limit)
        self.limits = m.jnt_range[[m.joint(n).id for n in JOINT_NAMES[:14]]].T
        self.flexion_limits = np.moveaxis(
            m.jnt_range[[m.joint(n).id for n in JOINT_NAMES]][FLEXION], -1, 0
        )
        self.data = mj.MjData(m)
        self.ik = mj.MjData(m)  # never solve IK on the evolving physics state
        self.ik.qpos[self.q] = self.ref[(16 - START) * FPS]
        mj.mj_kinematics(m, self.ik)
        self.nominal_xy = self.ik.xpos[self.hands, :2].copy()
        self.ready = False

    def reset(self, seed: int):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[self.q] = self.ref[0]
        _set_mimic_initial_state(m, d)
        xy = slice(self.obj, self.obj + 2)
        d.qpos[xy] += perturbation(seed)
        mj.mj_forward(m, d)
        if any(self.box in c.geom and c.dist < 0 for c in d.contact):
            raise RuntimeError(f"Initial box penetration at seed {seed}")
        self.grip = None
        self.seed = seed
        self.ready = True
        return d.qpos[xy] - m.qpos0[xy]

    def _shift_arms(self, pose, shift):
        """Damped IK on the reference branch, preserving both hand rotations."""
        m, d = self.model, self.ik
        d.qpos[self.q] = pose
        mj.mj_kinematics(m, d)
        goal = d.xpos[self.hands] + np.r_[shift, 0.0]
        rotation = d.xmat[self.hands].reshape(2, 3, 3)
        jp, jr = np.empty((2, 3, m.nv))
        lo = np.maximum(self.limits[0], pose[:14] - 0.55)
        hi = np.minimum(self.limits[1], pose[:14] + 0.55)
        for _ in range(5):
            mj.mj_comPos(m, d)
            for side, body in enumerate(self.hands):
                sl = slice(7 * side, 7 * side + 7)
                mj.mj_jacBody(m, d, jp, jr, body)
                J = np.vstack((jp, 0.25 * jr))[:, self.v[sl]]
                err = np.concatenate(
                    (
                        goal[side] - d.xpos[body],
                        0.25
                        * _rotation_error(rotation[side], d.xmat[body].reshape(3, 3)),
                    )
                )
                step = J.T @ np.linalg.solve(J @ J.T + 0.015**2 * np.eye(6), err)
                q = self.q[sl]
                d.qpos[q] = np.clip(d.qpos[q] + step, lo[sl], hi[sl])
            mj.mj_kinematics(m, d)
        return d.qpos[self.q[:14]]

    def commands(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected two finite wrist offsets")
        cmd = self.ref.copy()
        if not action.any():
            return cmd
        shift = np.clip(action, -MAX_SHIFT, MAX_SHIFT)
        # Fade in over the initial side-clearance hold. Reuse solutions at stationary wrists.
        for i in range(1, N):
            if i > FPS and np.array_equal(self.ref[i, :14], self.ref[i - 1, :14]):
                cmd[i, :14] = cmd[i - 1, :14]
                continue
            t = min(i / FPS, 1.0)
            cmd[i, :14] = self._shift_arms(
                self.ref[i], shift * t**3 * (10 - 15 * t + 6 * t * t)
            )
        return cmd

    def _contact(self):
        return _object_hand_contact(
            self.model, self.data, self.box, self.left, self.right
        )

    def _correct(self, target):
        if self.grip is None or not self.grip.active:
            return target
        target = target.copy()
        target[FLEXION] = np.clip(
            target[FLEXION] + self.grip.delta[:, None], *self.flexion_limits
        )
        return target

    def frames(self, action, force_target_n=None):
        """Simulate one episode. Both live viewer and evaluation use this loop."""
        if not self.ready:
            raise RuntimeError("Call reset(seed) before each grasp")
        cmd = self.commands(action)
        self.grip = GripForce(force_target_n) if force_target_n is not None else None
        self.ready = False
        m, d = self.model, self.data
        stride, remainder = divmod(FPS * SUBSTEPS, FORCE_HZ)
        if remainder or SUBSTEPS % stride:
            raise ValueError("Force updates must align with physics and telemetry")
        targets = cmd[:-1, None, :] + np.diff(cmd, axis=0)[:, None, :] * (
            np.arange(SUBSTEPS)[None, :, None] / SUBSTEPS
        )
        yield 0, cmd[0], self._contact()
        for i, group in enumerate(targets, start=1):
            control = self.grip is not None and i > (18 - START) * FPS
            for j, target in enumerate(group):
                if control:
                    if j % stride == 0:
                        self.grip.update(self._contact()[2:])
                    target = self._correct(target)
                tau = self.kp * (target - d.qpos[self.q]) - self.kd * d.qvel[self.v]
                tau += d.qfrc_bias[self.v]
                d.ctrl[self.u] = np.clip(tau, *self.bounds)
                mj.mj_step(m, d)
            yield i, self._correct(cmd[i]), self._contact()

    def step(self, action, record=False, force_target_n=None):
        m, d = self.model, self.data
        z = np.empty(N)
        contacts = np.empty((N, 2), dtype=np.int32)
        forces = np.empty((N, 2))
        if record:
            log = {
                "sim_time": np.arange(N) / FPS,
                "qpos_target": np.empty_like(self.ref),
                "qpos_ref": self.ref,
                "hand_object_contacts": contacts,
                "hand_normal_force": forces,
                "qpos": np.empty_like(self.ref),
                "qvel": np.empty_like(self.ref),
                "object_pose": np.empty((N, 7)),
                "object_velocity": np.empty((N, 6)),
                "mj_qpos": np.empty((N, m.nq)),
            }
            if force_target_n is not None:
                log["grip_delta_rad"] = np.zeros((N, 2))
                log["grip_filtered_n"] = np.zeros((N, 2))
                log["grip_active"] = np.zeros(N, dtype=bool)
        for i, target, contact in self.frames(action, force_target_n):
            z[i] = d.qpos[self.obj + 2]
            contacts[i] = contact[:2]
            forces[i] = contact[2:]
            if i == (16 - START) * FPS:
                box_shift = (
                    d.qpos[self.obj : self.obj + 2] - m.qpos0[self.obj : self.obj + 2]
                )
                err = d.xpos[self.hands, :2] - self.nominal_xy - box_shift
                alignment = np.linalg.norm(err, axis=1).mean()
            if record:
                log["mj_qpos"][i] = d.qpos
                log["qpos"][i] = d.qpos[self.q]
                log["qvel"][i] = d.qvel[self.v]
                log["object_pose"][i] = d.qpos[self.obj : self.obj + 7]
                log["object_velocity"][i] = d.qvel[self.vel : self.vel + 6]
                log["qpos_target"][i] = target
                if self.grip is not None:
                    log["grip_delta_rad"][i] = self.grip.delta
                    log["grip_filtered_n"][i] = self.grip.filtered
                    log["grip_active"][i] = self.grip.active
        if not np.isfinite(z).all() or abs(d.time - (END - START)) > 1e-6:
            raise RuntimeError("Unstable physics rollout")
        result = score(z, contacts, alignment)
        lift = forces[(20 - START) * FPS :]
        result.update(
            peak_force_n=float(forces.max()),
            mean_imbalance_n=float(np.abs(lift[:, 0] - lift[:, 1]).mean()),
            mean_lift_force_n=float(lift.mean()),
        )
        return result, log if record else None

    def save(self, path: Path, result, log):
        path.mkdir(parents=True, exist_ok=True)
        stages = [{"time_s": 0.0, "label": "side_clearance"}] + [
            {"time_s": k["time_s"] - START, "label": k["label"]}
            for k in self.meta["keyframes"]
            if START < k["time_s"] <= END
        ]
        meta = {
            "schema_version": 1,
            "episode": path.name,
            "source": "mujoco_residual_grasp",
            "robot": self.meta["robot"],
            "fps": FPS,
            "frame_count": N,
            "duration_s": END - START,
            "qpos_order": list(JOINT_NAMES),
            "qpos_units": "radian",
            "keyframes": stages,
            "seed": self.seed,
            "offset_m": perturbation(self.seed).tolist(),
            "metrics": result,
            "substeps_per_frame": SUBSTEPS,
            "mujoco_timestep": self.model.opt.timestep,
            "telemetry": self.meta["telemetry"],
        }
        if self.grip is not None:
            meta["force_control"] = {
                "target_per_hand_n": self.grip.target_n,
                "rate_hz": FORCE_HZ,
                "source": "MuJoCo hand-object contact normals",
                "flexion_indices": FLEXION.tolist(),
            }
        np.savez_compressed(path / "telemetry.npz", **log)
        (path / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
