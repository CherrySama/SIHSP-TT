"""Partial plotted TN driving envelope; not a full hardware motor model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TN24_PROFILE = "tn24_partial_v1"


class PaceTN24Envelope:
    """Only the plotted positive-speed/positive-torque quadrant is known.

    Unknown velocities and braking retain the existing static total bounds.
    Curve files are cold-loaded; no raster parsing or extrapolation occurs
    online. The source plot voltage/thermal/braking uncertainties remain.
    """

    def __init__(self, lower, upper, *, data_path: Path | None = None):
        path = (
            data_path
            or Path(__file__).resolve().parents[3] / "conf/actuators/panthera_tn24_partial_v1.json"
        )
        data = json.loads(path.read_text())
        if data["profile"] != TN24_PROFILE or data["supply_voltage_V"] != 24:
            raise ValueError("TN envelope requires the explicit 24V partial research data")
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        if (
            self.lower.shape != (6,)
            or self.upper.shape != (6,)
            or not np.isfinite([self.lower, self.upper]).all()
            or np.any(self.lower >= 0)
            or np.any(self.upper <= 0)
        ):
            raise ValueError("Six finite static torque bounds must straddle zero")
        expected = ["5036-C", "6036-D", "6036-D", "5036-D", "4438", "4438"]
        if data["joint_motors"] != expected:
            raise ValueError("TN motor mapping differs from the six approved arm joints")
        self.curves = []
        for name in expected:
            curve = data["motors"][name]
            speed = np.asarray(curve["speed_rad_s"], dtype=np.float64)
            torque = np.asarray(curve["positive_torque_Nm"], dtype=np.float64)
            if (
                speed.ndim != 1
                or len(speed) < 2
                or speed.shape != torque.shape
                or not np.isfinite([speed, torque]).all()
                or np.any(speed <= 0)
                or np.any(np.diff(speed) <= 0)
                or np.any(torque <= 0)
                or np.any(np.diff(torque) > 1e-10)
            ):
                raise ValueError(
                    "TN knots require increasing positive speeds and decreasing torques"
                )
            self.curves.append((speed, torque))
        self.last_covered = np.empty((0, 6), dtype=bool)
        self.last_lower = np.empty((0, 6), dtype=np.float64)
        self.last_upper = np.empty((0, 6), dtype=np.float64)

    def bounds(self, velocities: np.ndarray, requested: np.ndarray):
        velocity = np.asarray(velocities, dtype=np.float64)
        effort = np.asarray(requested, dtype=np.float64)
        if (
            velocity.ndim != 2
            or velocity.shape[1] != 6
            or effort.shape != velocity.shape
            or not np.isfinite([velocity, effort]).all()
        ):
            raise ValueError("TN bounds require finite [num_envs, 6] velocity and effort")
        lower = np.broadcast_to(self.lower, velocity.shape).copy()
        upper = np.broadcast_to(self.upper, velocity.shape).copy()
        covered = np.zeros(velocity.shape, dtype=bool)
        for axis, (speed, torque) in enumerate(self.curves):
            known = (velocity[:, axis] >= speed[0]) & (velocity[:, axis] <= speed[-1])
            upper[known, axis] = np.minimum(
                upper[known, axis], np.interp(velocity[known, axis], speed, torque)
            )
            covered[:, axis] = known & (effort[:, axis] > 0)
        self.last_covered = covered
        self.last_lower, self.last_upper = lower, upper
        return lower, upper
