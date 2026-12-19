"""Outer normal-force feedback for the two simulated O6 hands."""

from __future__ import annotations

import numpy as np

# The two thumb yaw joints are excluded. Positive pitch closes every finger.
FLEXION = np.array([[15, 16, 17, 18, 19], [21, 22, 23, 24, 25]])
DEFAULT_FORCE_N = 5.0
FORCE_HZ = 90


class GripForce:
    """Independent PI corrections, armed by bilateral contact after closing."""

    max_angle = 0.06
    max_rate = 0.18
    deadband = 0.15
    kp = 0.003
    ki = 0.018

    def __init__(self, target_n=DEFAULT_FORCE_N):
        if not np.isfinite(target_n) or target_n <= 0:
            raise ValueError("Force target must be finite and positive")
        self.target_n = target_n
        self.filtered = np.zeros(2)
        self.integral = np.zeros(2)
        self.delta = np.zeros(2)
        self.active = False

    def update(self, forces):
        """Use the last completed physics step for the NEXT control interval."""
        measured = np.asarray(forces, dtype=float)
        if (
            measured.shape != (2,)
            or not np.isfinite(measured).all()
            or (measured < 0).any()
        ):
            raise ValueError("Expected left and right normal force in N")
        if not self.active:
            self.filtered[:] = measured
            if measured.min() < 0.2:
                return
            self.active = True
        self.filtered += (measured - self.filtered) * (
            1 - np.exp(-1 / (FORCE_HZ * 0.04))
        )
        error = self.target_n - self.filtered
        error = np.sign(error) * np.maximum(np.abs(error) - self.deadband, 0)
        # Back off for excessive force. After arming, lost contact also produces
        # a bounded closing command, without requiring a fresh bilateral trigger.
        self.integral = np.clip(
            self.integral + self.ki * error / FORCE_HZ, -self.max_angle, self.max_angle
        )
        goal = np.clip(self.kp * error + self.integral, -self.max_angle, self.max_angle)
        rate_limit = self.max_rate / FORCE_HZ
        self.delta += np.clip(goal - self.delta, -rate_limit, rate_limit)
