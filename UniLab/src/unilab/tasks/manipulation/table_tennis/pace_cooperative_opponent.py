"""Independent opponent-only planning prototype, never a robot policy controller.

Free-flight drag/gravity and frictionless impact are nominal models.
No table restitution is modeled here; post-bounce timing is measured in physics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from unilab.tasks.manipulation.table_tennis.pace_flight import PaceFlightCfg, _rk4_step

BASE_NORMAL = np.array([-0.9474175426, 0.0, 0.32])
BASE_POSITION = np.array([1.45, 0.0, 1.10])
JOINT_LOWER = np.array([-0.45, -0.75, -0.25, -0.35, -0.35])
JOINT_UPPER = np.array([0.25, 0.75, 0.50, 0.35, 0.35])
NOMINAL_RESTITUTION = 0.13  # Fixed two-case hypothesis, not calibrated material restitution.


@dataclass(frozen=True)
class CooperativePlan:
    contact_delay: float
    incoming_position: list[float]
    incoming_velocity: list[float]
    desired_outgoing_velocity: list[float]
    desired_normal: list[float]
    contact_body_position: list[float]
    contact_body_velocity: list[float]
    yaw: float
    pitch: float
    target_landing: list[float]
    nominal_flight_time: float
    nominal_restitution: float

    def record(self):
        return asdict(self)


def face_normal(yaw, pitch):
    beta = np.arcsin(BASE_NORMAL[2]) + pitch
    return np.array([-np.cos(beta) * np.cos(yaw), -np.cos(beta) * np.sin(yaw), np.sin(beta)])


def rotate_normal(quaternion):
    """Apply actual body wxyz orientation to the authored local cylinder normal."""
    q = np.asarray(quaternion, dtype=float)
    q = q / np.linalg.norm(q)
    v = BASE_NORMAL
    return v + 2 * np.cross(q[1:], np.cross(q[1:], v) + q[0] * v)


def free_flight(position, velocity, duration):
    """No simulated world, contacts, or ball state writes; fixed bounded RK4."""
    if not 0 <= duration <= 0.6:
        raise ValueError("Nominal free-flight duration out of bounded domain")
    p = np.asarray(position, dtype=float).reshape(1, 3).copy()
    v = np.asarray(velocity, dtype=float).reshape(1, 3).copy()
    cfg = PaceFlightCfg()
    steps = max(1, int(np.ceil(duration / 0.005)))
    for _ in range(steps):
        p, v = _rk4_step(p, v, duration / steps, cfg)
    return p[0], v[0]


def solve_outgoing(position, target, flight_time=0.5):
    """At most six Newton iterations; no physical optimization or parameter scan."""
    p, goal = np.asarray(position, float), np.asarray(target, float)
    v = (goal - p) / flight_time + np.array([0.0, 0.0, 4.905 * flight_time])
    for _ in range(6):
        end, _ = free_flight(p, v, flight_time)
        error = end - goal
        if np.linalg.norm(error) <= 0.002:
            break
        jac = np.column_stack(
            [
                (free_flight(p, v + np.eye(3)[i] * 0.001, flight_time)[0] - end) / 0.001
                for i in range(3)
            ]
        )
        v -= np.linalg.solve(jac, error)
    end, _ = free_flight(p, v, flight_time)
    if (
        not np.isfinite(v).all()
        or np.linalg.norm(end - goal) > 0.005
        or not (-8 <= v[0] <= -0.5 and abs(v[1]) <= 3 and -1 <= v[2] <= 6)
    ):
        raise ValueError("No bounded nominal landing solution")
    # Whole ball must clear authored top z=.9125 plus radius=.02 and .03 margin.
    net_time = flight_time * p[0] / (p[0] - goal[0])
    for _ in range(4):
        net_p, net_v = free_flight(p, v, net_time)
        net_time = float(np.clip(net_time - net_p[0] / net_v[0], 0, flight_time))
    net_p, _ = free_flight(p, v, net_time)
    if abs(net_p[0]) > 0.005 or net_p[2] < 0.9625 or abs(net_p[1]) > 0.7425:
        raise ValueError("Nominal ball flight cannot clear net with margin")
    return v


def plan_cooperative_contact(position, velocity):
    """Caller must wait for actual opponent-side bounce release before using this."""
    p, v = np.asarray(position, float), np.asarray(velocity, float)
    if not np.isfinite(p).all() or not np.isfinite(v).all() or v[0] <= 0.5:
        raise ValueError("Invalid incoming state")
    delay = (1.20 - p[0]) / v[0]
    if not 0.02 <= delay <= 0.4:
        raise ValueError("Incoming interception outside planning horizon")
    for _ in range(3):
        incoming, incoming_v = free_flight(p, v, delay)
        delay += (1.20 - incoming[0]) / incoming_v[0]
        if not 0.01 <= delay <= 0.4:
            raise ValueError("No bounded incoming interception")
    incoming, incoming_v = free_flight(p, v, delay)
    target = np.array([-0.85, 0.0, 0.78])
    outgoing = solve_outgoing(incoming, target)
    delta = incoming_v - outgoing
    normal = -delta / np.linalg.norm(delta)
    if normal[0] >= 0:
        raise ValueError("Impact solution faces wrong side")
    yaw = np.arctan2(-normal[1], -normal[0])
    pitch = np.arcsin(normal[2]) - np.arcsin(BASE_NORMAL[2])
    # Provisional frictionless law. Actual soft-contact response is measured.
    normal_speed = np.dot(incoming_v, normal) - np.dot(delta, normal) / (1 + NOMINAL_RESTITUTION)
    body_velocity = normal * normal_speed
    body_position = incoming - normal * (0.02 + 0.00725)
    joint = np.r_[body_position - BASE_POSITION, yaw, pitch]
    if (
        np.any(joint < JOINT_LOWER)
        or np.any(joint > JOINT_UPPER)
        or not (-4.6 <= body_velocity[0] <= 1.2)
        or np.any(np.abs(body_velocity[1:]) > 3)
    ):
        raise ValueError("Nominal contact exceeds opponent joint/speed limits")
    return CooperativePlan(
        float(delay),
        incoming.tolist(),
        incoming_v.tolist(),
        outgoing.tolist(),
        normal.tolist(),
        body_position.tolist(),
        body_velocity.tolist(),
        float(yaw),
        float(pitch),
        target.tolist(),
        0.5,
        NOMINAL_RESTITUTION,
    )


def hermite_target(position, velocity, end_position, end_velocity, duration, elapsed):
    """Position servo command from measured start state to nominal impact state."""
    s = np.clip(elapsed / duration, 0.0, 1.0)
    return (
        (2 * s**3 - 3 * s**2 + 1) * position
        + (s**3 - 2 * s**2 + s) * duration * velocity
        + (-2 * s**3 + 3 * s**2) * end_position
        + (s**3 - s**2) * duration * end_velocity
    )


class CooperativeServo:
    """Opponent-only finite servo trajectory; no access to ball state setters."""

    def __init__(self):
        self.target = np.zeros(5)
        self.plan = None
        self.error = None
        self.start_time = 0.0
        self.start_position = self.start_velocity = None

    def command(
        self,
        now,
        ball_position,
        ball_velocity,
        body_position,
        body_velocity,
        *,
        bounce_released,
        contact_started,
        contact_released,
    ):
        if self.plan is None and self.error is None and bounce_released and not contact_started:
            try:
                self.plan = plan_cooperative_contact(ball_position, ball_velocity)
                self.start_time = now
                self.start_position = body_position.copy()
                self.start_velocity = body_velocity.copy()
            except (ValueError, np.linalg.LinAlgError) as exc:
                self.error = str(exc)  # No retuning or alternate physical attempt.
        desired = self.target.copy()
        if self.plan is not None and not contact_released:
            elapsed = now + 0.02 - self.start_time
            final_position = np.array(self.plan.contact_body_position)
            final_velocity = np.array(self.plan.contact_body_velocity)
            desired[:3] = (
                hermite_target(
                    self.start_position,
                    self.start_velocity,
                    final_position,
                    final_velocity,
                    self.plan.contact_delay,
                    elapsed,
                )
                - BASE_POSITION
            )
            if elapsed > self.plan.contact_delay:
                desired[:3] += final_velocity * min(elapsed - self.plan.contact_delay, 0.08)
            desired[3:] = [self.plan.yaw, self.plan.pitch]
        elif contact_released:
            desired[0] = 0.05
        # Bounds are on issued position commands, not a claim of actual servo velocity.
        lower_step = np.array([-4.6, -3.0, -3.0, -2.0, -2.0]) * 0.02
        upper_step = np.array([1.2, 3.0, 3.0, 2.0, 2.0]) * 0.02
        issued = self.target + np.clip(desired - self.target, lower_step, upper_step)
        self.target = np.clip(issued, JOINT_LOWER, JOINT_UPPER)
        return self.target.copy()
