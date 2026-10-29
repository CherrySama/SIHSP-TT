"""Training-only substep feedback, with explicit units and reset boundaries."""

from __future__ import annotations

import numpy as np

ROBOT_CONTACT_BODIES = (
    "rail_carriage",
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "paddle_frame",
)
JOINT_NAMES = ("rail_joint", *(f"joint{i}" for i in range(1, 7)))
# Numerical reference scales, not hardware velocity/acceleration ratings.
ACCELERATION_SCALES = np.array([0.75, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])


def contact_quality_score(
    ball_position: np.ndarray,
    paddle_position: np.ndarray,
    ball_radius: float,
    face_half_thickness: float,
    width: float,
) -> np.ndarray:
    """Thickness-corrected centre-distance quality, not contact detection."""
    if any(
        not np.isfinite(value) or value <= 0 for value in (ball_radius, face_half_thickness, width)
    ):
        raise ValueError("Contact quality lengths must be finite and positive")
    distance = np.linalg.norm(ball_position - paddle_position, axis=-1)
    error = np.maximum(distance - (ball_radius + face_half_thickness), 0)
    return np.clip(1 - error / width, 0, 1)


class PaceRobotFeedback:
    """Aggregate solved effort, post-step state and contact force over one action.

    Effort is the solved step's joint actuator force (N or N m). Mechanical
    power uses that effort and the post-integration velocity, an endpoint
    discrete approximation, not electrical energy or a motor-loss model.
    Acceleration is a consecutive-substep velocity difference, not native qacc.
    """

    def __init__(self, num_envs: int, physics_dt: float, hard_limits: np.ndarray):
        limits = np.asarray(hard_limits, dtype=np.float64)
        if limits.shape != (7, 2) or not np.isfinite(limits).all():
            raise ValueError("PACE feedback requires seven finite joint ranges")
        if np.any(limits[:, 0] >= limits[:, 1]) or not np.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError("Joint ranges and physics_dt must be positive")
        self.physics_dt = float(physics_dt)
        self.half_range = (limits[:, 1] - limits[:, 0]) / 2
        midpoint = limits.mean(axis=1)
        self.soft_lower = midpoint - 0.9 * self.half_range
        self.soft_upper = midpoint + 0.9 * self.half_range
        self.effort = np.zeros((num_envs, 7), dtype=np.float64)
        self.previous_velocity = np.zeros_like(self.effort)
        self.sample_count = np.zeros(num_envs, dtype=np.int64)
        self.power_sum = np.zeros(num_envs, dtype=np.float64)
        self.acceleration_sum = np.zeros(num_envs, dtype=np.float64)
        self.limit_sum = np.zeros(num_envs, dtype=np.float64)
        self.contact_seen = np.zeros((num_envs, len(ROBOT_CONTACT_BODIES)), dtype=np.bool_)
        self.safety_latched = np.zeros(num_envs, dtype=np.bool_)
        self.new_safety_failure = np.zeros(num_envs, dtype=np.bool_)

    def begin_step(self) -> None:
        """Clear action-window statistics while retaining continuous history."""
        self.sample_count.fill(0)
        self.power_sum.fill(0)
        self.acceleration_sum.fill(0)
        self.limit_sum.fill(0)
        self.contact_seen.fill(False)
        self.new_safety_failure.fill(False)

    def latch_safety(self, unsafe: np.ndarray) -> None:
        """Latch a control-phase safety cause before reward, at most once."""
        self.new_safety_failure |= unsafe & ~self.safety_latched
        self.safety_latched |= unsafe

    def reset(self, env_ids: np.ndarray, velocity: np.ndarray) -> None:
        """Seed velocity from committed reset state; never difference episodes."""
        self.previous_velocity[env_ids] = velocity
        self.effort[env_ids] = 0
        for value in (
            self.sample_count,
            self.power_sum,
            self.acceleration_sum,
            self.limit_sum,
            self.contact_seen,
            self.safety_latched,
            self.new_safety_failure,
        ):
            value[env_ids] = 0

    def mean(self, total: np.ndarray) -> np.ndarray:
        return np.divide(
            total,
            self.sample_count,
            out=np.zeros_like(total),
            where=self.sample_count > 0,
        )

    def observe(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        effort: np.ndarray,
        forbidden_force: np.ndarray,
        active: np.ndarray,
    ) -> None:
        """Accumulate before reward; opposing power/acceleration never cancel."""
        if any(
            value.shape != self.effort.shape or not np.isfinite(value).all()
            for value in (position, velocity, effort)
        ):
            raise ValueError("Feedback state/effort must be finite (num_envs, 7)")
        expected = (*self.contact_seen.shape, 3)
        if forbidden_force.shape != expected or not np.isfinite(forbidden_force).all():
            raise ValueError("Feedback contact force must be finite (num_envs, bodies, 3)")
        ids = np.flatnonzero(active)
        speed = velocity[ids]
        acceleration = (speed - self.previous_velocity[ids]) / self.physics_dt
        power = effort[ids] * speed
        self.effort[ids] = effort[ids]
        self.previous_velocity[ids] = speed
        self.sample_count[ids] += 1
        self.power_sum[ids] += np.linalg.norm(power, axis=1)
        self.acceleration_sum[ids] += np.sum((acceleration / ACCELERATION_SCALES) ** 2, axis=1)
        excess = np.maximum(self.soft_lower - position[ids], 0)
        excess += np.maximum(position[ids] - self.soft_upper, 0)
        self.limit_sum[ids] += np.sum(excess / self.half_range, axis=1)
        contacts = np.linalg.norm(forbidden_force[ids], axis=-1) > 1.0
        self.contact_seen[ids] |= contacts
        unsafe = np.any(contacts, axis=1)
        self.new_safety_failure[ids] |= unsafe & ~self.safety_latched[ids]
        self.safety_latched[ids] |= unsafe
