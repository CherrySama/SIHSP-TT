"""Privileged return prediction for contact-free flight, never a success judge.

This model includes gravity and the task's coupled quadratic drag. It has no
net, table collision, spin lift, or racket collision. A predicted low net height
remains a valid geometric prediction; real contact events decide return success.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real

import numpy as np

from unilab.tasks.manipulation.table_tennis.ball_aerodynamics import BallAerodynamicsCfg


@dataclass(frozen=True)
class PaceFlightCfg:
    """SI parameters; ``dt`` and ``horizon`` are prediction integration seconds."""

    mass: float = 0.0027
    radius: float = 0.02
    air_drag: BallAerodynamicsCfg = field(default_factory=BallAerodynamicsCfg)
    gravity: float = 9.81
    dt: float = 0.00025
    horizon: float = 2.0
    table_z: float = 0.76

    def __post_init__(self) -> None:
        for name in ("mass", "radius", "gravity", "dt", "horizon", "table_z"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        for name in ("mass", "radius", "dt", "horizon"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.gravity < 0:
            raise ValueError("gravity must be non-negative")
        if not isinstance(self.air_drag, BallAerodynamicsCfg):
            raise ValueError("air_drag must be BallAerodynamicsCfg")
        if not math.isfinite(self.horizon / self.dt):
            raise ValueError("horizon / dt must be finite")


@dataclass(frozen=True)
class PaceFlightPrediction:
    """Finite read-only arrays; masks/reasons distinguish zero placeholders.

    Times are relative to the supplied outgoing sample. Net and landing masks
    are independent, including a net-plane prediction after a virtual landing.
    Landing means first descending crossing of the infinite plane at
    ``table_z + radius``; it does not assert a tabletop collision or legal bounds.
    A valid prediction has reason ``None``.
    """

    net_time: np.ndarray
    net_position: np.ndarray
    net_valid: np.ndarray
    landing_time: np.ndarray
    landing_position: np.ndarray
    landing_valid: np.ndarray
    net_invalid_reason: tuple[str | None, ...]
    landing_invalid_reason: tuple[str | None, ...]


def _states(position: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(position, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or v.shape != p.shape:
        raise ValueError("position and velocity must have matching (N, 3) shapes")
    if not np.isfinite(p).all() or not np.isfinite(v).all():
        raise ValueError("position and velocity must be finite")
    return p.copy(), v.copy()


def _acceleration(velocity: np.ndarray, cfg: PaceFlightCfg) -> np.ndarray:
    # Preserve a numerical-failure signal per row without passing non-finite
    # RK stages into the shared force validator or poisoning other batch rows.
    finite = np.asarray(np.isfinite(velocity).all(axis=1), dtype=bool)
    safe_velocity = np.where(finite[:, None], velocity, 0.0)
    result = cfg.air_drag.force(safe_velocity, radius=cfg.radius) / cfg.mass
    result[:, 2] -= cfg.gravity
    result[~finite] = np.nan
    return result


def _rk4_step(
    position: np.ndarray, velocity: np.ndarray, dt: float | np.ndarray, cfg: PaceFlightCfg
) -> tuple[np.ndarray, np.ndarray]:
    a1 = _acceleration(velocity, cfg)
    v2 = velocity + 0.5 * dt * a1
    a2 = _acceleration(v2, cfg)
    v3 = velocity + 0.5 * dt * a2
    a3 = _acceleration(v3, cfg)
    v4 = velocity + dt * a3
    a4 = _acceleration(v4, cfg)
    return (
        position + (dt / 6) * (velocity + 2 * v2 + 2 * v3 + v4),
        velocity + (dt / 6) * (a1 + 2 * a2 + 2 * a3 + a4),
    )


def _landing_inside_turning_step(
    position: np.ndarray,
    velocity: np.ndarray,
    dt: float,
    plane: float,
    cfg: PaceFlightCfg,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve a hidden upward/downward excursion with both endpoints below.

    Call only with initially rising, finally descending states. Gravity and
    drag give one apex. Local RK4 re-integration bisects velocity zero first,
    then the descending height root; it never selects the non-future t=0 root.
    These rare candidates do not change the regular batch integration step.
    """
    rows = len(position)
    lo, hi = np.zeros(rows), np.full(rows, dt)
    for _ in range(40):
        middle = (lo + hi) * 0.5
        _, middle_velocity = _rk4_step(position, velocity, middle[:, None], cfg)
        rising = middle_velocity[:, 2] > 0
        lo = np.where(rising, middle, lo)
        hi = np.where(rising, hi, middle)
    apex_time = (lo + hi) * 0.5
    apex_position, _ = _rk4_step(position, velocity, apex_time[:, None], cfg)
    valid = apex_position[:, 2] > plane
    lo, hi = apex_time, np.full(rows, dt)
    for _ in range(40):
        middle = (lo + hi) * 0.5
        middle_position, _ = _rk4_step(position, velocity, middle[:, None], cfg)
        above = middle_position[:, 2] > plane
        lo = np.where(above, middle, lo)
        hi = np.where(above, hi, middle)
    crossing_time = (lo + hi) * 0.5
    crossing_position, _ = _rk4_step(position, velocity, crossing_time[:, None], cfg)
    crossing_position[:, 2] = plane
    return valid, crossing_time, crossing_position


def predict_return_flight(
    position: np.ndarray, velocity: np.ndarray, cfg: PaceFlightCfg = PaceFlightCfg()
) -> PaceFlightPrediction:
    """Predict future geometric crossings once from a released ball state.

    Integration is vectorized across unresolved rows, with RK4 and linear event
    interpolation within each step. A rise and fall hidden inside one step is
    locally re-integrated to resolve its descending landing. Both events must
    occur at positive time.
    Finite but numerically unstable rows report ``numerical_failure`` instead of
    returning NaN/Inf. Malformed/non-finite initial states are caller errors.
    Inputs are copied and never mutated; the final partial step ends at horizon.
    """
    p, v = _states(position, velocity)
    rows = p.shape[0]
    landing_plane = cfg.table_z + cfg.radius
    net_time, landing_time = np.zeros(rows), np.zeros(rows)
    net_position, landing_position = np.zeros((rows, 3)), np.zeros((rows, 3))
    net_valid, landing_valid = np.zeros(rows, dtype=bool), np.zeros(rows, dtype=bool)
    net_pending = (p[:, 0] < 0) & (v[:, 0] > 0)
    landing_pending = ~((p[:, 2] <= landing_plane) & (v[:, 2] <= 0))
    net_reason: list[str | None] = [
        "net_not_in_future"
        if p[i, 0] >= 0
        else "not_toward_net"
        if v[i, 0] <= 0
        else "net_not_reached_within_horizon"
        for i in range(rows)
    ]
    landing_reason: list[str | None] = [
        "no_descending_crossing_within_horizon" if pending else "landing_not_in_future"
        for pending in landing_pending
    ]
    for step in range(math.ceil(cfg.horizon / cfg.dt)):
        ids = np.flatnonzero(net_pending | landing_pending)
        if not ids.size:
            break
        time = step * cfg.dt
        dt = min(cfg.dt, cfg.horizon - time)
        previous, previous_velocity = p[ids], v[ids]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            current, current_velocity = _rk4_step(previous, previous_velocity, dt, cfg)
        finite = np.isfinite(current).all(axis=1) & np.isfinite(current_velocity).all(axis=1)
        for index in ids[~finite]:
            if net_pending[index]:
                net_reason[index] = "numerical_failure"
            if landing_pending[index]:
                landing_reason[index] = "numerical_failure"
        net_pending[ids[~finite]] = False
        landing_pending[ids[~finite]] = False
        good = ids[finite]
        previous, current = previous[finite], current[finite]
        previous_velocity = previous_velocity[finite]
        current_velocity = current_velocity[finite]
        p[good], v[good] = current, current_velocity

        net_hit = net_pending[good] & (previous[:, 0] < 0) & (current[:, 0] >= 0)
        net_ids = good[net_hit]
        if net_ids.size:
            before, after = previous[net_hit], current[net_hit]
            fraction = -before[:, 0] / (after[:, 0] - before[:, 0])
            net_time[net_ids] = time + dt * fraction
            net_position[net_ids] = before + fraction[:, None] * (after - before)
            net_position[net_ids, 0] = 0.0
            net_valid[net_ids], net_pending[net_ids] = True, False
            for index in net_ids:
                net_reason[index] = None

        landing_hit = (
            landing_pending[good]
            & (previous[:, 2] > landing_plane)
            & (current[:, 2] <= landing_plane)
            & (current_velocity[:, 2] < 0)
        )
        landing_ids = good[landing_hit]
        if landing_ids.size:
            before, after = previous[landing_hit], current[landing_hit]
            fraction = (landing_plane - before[:, 2]) / (after[:, 2] - before[:, 2])
            landing_time[landing_ids] = time + dt * fraction
            landing_position[landing_ids] = before + fraction[:, None] * (after - before)
            landing_position[landing_ids, 2] = landing_plane
            landing_valid[landing_ids], landing_pending[landing_ids] = True, False
            for index in landing_ids:
                landing_reason[index] = None

        turning = (
            landing_pending[good]
            & (previous[:, 2] <= landing_plane)
            & (current[:, 2] <= landing_plane)
            & (previous_velocity[:, 2] > 0)
            & (current_velocity[:, 2] <= 0)
        )
        if np.any(turning):
            found, local_time, local_position = _landing_inside_turning_step(
                previous[turning], previous_velocity[turning], dt, landing_plane, cfg
            )
            landing_ids = good[turning][found]
            landing_time[landing_ids] = time + local_time[found]
            landing_position[landing_ids] = local_position[found]
            landing_valid[landing_ids], landing_pending[landing_ids] = True, False
            for index in landing_ids:
                landing_reason[index] = None

    arrays = (net_time, net_position, net_valid, landing_time, landing_position, landing_valid)
    for array in arrays:
        array.setflags(write=False)
    return PaceFlightPrediction(*arrays, tuple(net_reason), tuple(landing_reason))
