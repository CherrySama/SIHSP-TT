"""PACE-shaped physics rewards with explicit rates and one-shot budgets.

Reference apex and outgoing forecasts are privileged training information.
Functions are pure reads: event accounting is owned by the physics runtime.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv


def _reaching_mask(env: PaceReturnEnv) -> np.ndarray:
    # Task-local phase adaptation: guide the approach and post-bounce ascent.
    # Descending strikes remain legal; this only disables reaching shaping.
    velocity = env.scene["ball"].data.root_link_lin_vel_w
    before_bounce = np.asarray([tracker.own_bounce_time is None for tracker in env.return_trackers])
    return (
        env.reference_valid
        & (velocity[:, 0] < 0)
        & (before_bounce | (velocity[:, 2] > 0))
        & np.asarray(
            [tracker.hit_time is None and not tracker.done for tracker in env.return_trackers]
        )
    )


def _distance_score(error: np.ndarray, std: float, tolerance: float) -> np.ndarray:
    if not np.isfinite(std) or std <= 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Reward std must be positive and tolerance non-negative")
    # This matches PACE's unsquared distance exponent, not a Gaussian error.
    return np.exp(-np.maximum(error, tolerance) / std**2)


def reaching_paddle(env: PaceReturnEnv, std: float = 0.5, tolerance: float = 0.15) -> np.ndarray:
    position = env.physics_backend.get_body_pos_w(env.paddle_body_ids)[:, 0]
    error = np.linalg.norm(env.reference_position - position, axis=1)
    return _distance_score(error, std, tolerance) * _reaching_mask(env)


def reaching_rail(env: PaceReturnEnv, std: float = 0.5, tolerance: float = 0.05) -> np.ndarray:
    """Rail embodiment adapts PACE's body-position term to its single lateral axis."""
    error = np.abs(env.reference_rail_position - env.scene["robot"].data.joint_pos[:, 0])
    return _distance_score(error, std, tolerance) * _reaching_mask(env)


def rail_velocity(
    env: PaceReturnEnv,
    std: float = 1.2,
    tolerance: float = 0.1,
    gain: float = 4.0,
    speed_cap: float = 1.0,
) -> np.ndarray:
    """Reference velocity is reward shaping, not a hardware speed specification."""
    if not np.isfinite(gain) or gain < 0 or not np.isfinite(speed_cap) or speed_cap <= 0:
        raise ValueError("Reward velocity gain/cap must be finite and non-negative/positive")
    robot = env.scene["robot"].data
    desired = np.clip(
        gain * (env.reference_rail_position - robot.joint_pos[:, 0]), -speed_cap, speed_cap
    )
    return _distance_score(
        np.abs(desired - robot.joint_vel[:, 0]), std, tolerance
    ) * _reaching_mask(env)


def event_budget(env: PaceReturnEnv, event: str, budget: float) -> np.ndarray:
    if event not in {"paddle_hit", "success", "failure"} or not np.isfinite(budget) or budget < 0:
        raise ValueError("Expected a supported one-shot event and non-negative budget")
    pulse = np.asarray(
        [any(item.kind == event for item in events) for events in env.step_return_events],
        dtype=np.float32,
    )
    return budget * pulse / env.step_dt


def _release_mask(env: PaceReturnEnv) -> np.ndarray:
    return np.asarray(
        [any(item.kind == "paddle_release" for item in events) for events in env.step_return_events]
    )


def paddle_contact_quality(env: PaceReturnEnv, budget: float = 3.0) -> np.ndarray:
    """One real contact episode, graded by its best centre-distance score."""
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Contact reward budget must be finite and non-negative")
    return budget * env.contact_quality * _release_mask(env) / env.step_dt


def predicted_landing(
    env: PaceReturnEnv,
    budget: float = 1.2,
    offset: float = 3.0,
    target: tuple[float, float] | list[float] = (1.15, 0.0),
) -> np.ndarray:
    target_array = np.asarray(target)
    if target_array.shape != (2,) or not np.isfinite(target_array).all():
        raise ValueError("Landing target must contain two finite coordinates")
    if not np.isfinite(budget) or budget < 0 or not np.isfinite(offset):
        raise ValueError("Landing reward parameters must be finite with non-negative budget")
    error = np.linalg.norm(env.predicted_landing_position[:, :2] - target_array, axis=1)
    mask = _release_mask(env) & env.predicted_landing_valid
    # Keep a graded score for bad landings; legality is a separate real event.
    return budget * (offset - error) * mask / env.step_dt


def predicted_landing_region(
    env: PaceReturnEnv,
    budget: float = 1.2,
    offset: float = 3.0,
    target: tuple[float, float] | list[float] = (1.15, 0.0),
    outside_scale: float = 0.1,
) -> np.ndarray:
    """Optional release score with bounded distance-to-half-table penalty.

    The scale is a shaping choice, not a calibrated physical parameter.
    Forecast ball centres near an edge may differ from actual contact patches;
    this soft penalty never changes real return legality.
    """
    if not np.isfinite(outside_scale) or outside_scale <= 0:
        raise ValueError("Outside-distance scale must be finite and positive")
    original = predicted_landing(env, budget=budget, offset=offset, target=target)
    position = env.predicted_landing_position[:, :2]
    length = np.asarray([tracker.table_half_length for tracker in env.return_trackers])
    width = np.asarray([tracker.table_half_width for tracker in env.return_trackers])
    outside_x = np.maximum(np.maximum(-position[:, 0], position[:, 0] - length), 0.0)
    outside_y = np.maximum(np.abs(position[:, 1]) - width, 0.0)
    outside_distance = np.hypot(outside_x, outside_y)
    penalty = budget * -np.expm1(-outside_distance / outside_scale)
    mask = _release_mask(env) & env.predicted_landing_valid
    return original - penalty * mask / env.step_dt


def predicted_net(
    env: PaceReturnEnv, budget: float = 2.0, target_z: float = 1.11, height_scale: float = 0.4
) -> np.ndarray:
    if (
        not np.isfinite(budget)
        or budget < 0
        or not np.isfinite(target_z)
        or not np.isfinite(height_scale)
        or height_scale <= 0
    ):
        raise ValueError("Net reward parameters must be finite with positive height scale")
    error = np.abs(env.predicted_net_position[:, 2] - target_z)
    mask = _release_mask(env) & env.predicted_net_valid
    # Below-net forecasts still receive a continuous score if the future plane exists.
    return budget * np.exp(-error / height_scale) * mask / env.step_dt


def predicted_net_region(
    env: PaceReturnEnv,
    budget: float = 2.0,
    target_z: float = 1.11,
    height_scale: float = 0.4,
    outside_scale: float = 0.1,
) -> np.ndarray:
    """Optional lateral net-plane penalty, retaining the original height score.

    Geometry matches the event owner's centre-plane lateral criterion. This
    contact-free forecast is shaping, not a legality judge: net brushes can
    change the real path. Net contact flags and actual success remain untouched.
    """
    if not np.isfinite(outside_scale) or outside_scale <= 0:
        raise ValueError("Outside-distance scale must be finite and positive")
    original = predicted_net(env, budget=budget, target_z=target_z, height_scale=height_scale)
    half_width = np.asarray(
        [tracker.net_half_width - tracker.ball_radius for tracker in env.return_trackers]
    )
    outside = np.maximum(np.abs(env.predicted_net_position[:, 1]) - half_width, 0.0)
    penalty = budget * -np.expm1(-outside / outside_scale)
    mask = _release_mask(env) & env.predicted_net_valid
    return original - penalty * mask / env.step_dt


def action_smoothness(env: PaceReturnEnv) -> np.ndarray:
    return np.sum((env.action_manager.action - env.action_manager.prev_action) ** 2, axis=1)


def mechanical_power(env: PaceReturnEnv) -> np.ndarray:
    feedback = env.robot_feedback
    return feedback.mean(feedback.power_sum)


def joint_acceleration(env: PaceReturnEnv) -> np.ndarray:
    feedback = env.robot_feedback
    return feedback.mean(feedback.acceleration_sum)


def joint_limit_excess(env: PaceReturnEnv) -> np.ndarray:
    feedback = env.robot_feedback
    return feedback.mean(feedback.limit_sum)


def undesired_contacts(env: PaceReturnEnv) -> np.ndarray:
    """Authored bodies with >1 N forbidden net force in any substep."""
    return np.sum(env.robot_feedback.contact_seen, axis=1)


def arm_posture(
    env: PaceReturnEnv,
    include_rail: bool = False,
    axis_weights: tuple[float, ...] | list[float] | None = None,
) -> np.ndarray:
    """One light posture preference for the arm (and optionally the rail)."""
    if not isinstance(include_rail, bool):
        raise TypeError("include_rail must be boolean")
    start = 0 if include_rail else 1
    delta = np.abs(
        env.scene["robot"].data.joint_pos[:, start:] - env.nominal_joint_position[start:]
    )
    if axis_weights is None:
        return np.sum(delta, axis=1)
    weights = np.asarray(axis_weights, dtype=np.float64)
    if weights.shape != (delta.shape[1],) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"axis_weights must be {delta.shape[1]} finite non-negative numbers")
    return np.sum(delta * weights, axis=1)


def safety_failure(env: PaceReturnEnv, budget: float = 20.0) -> np.ndarray:
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Safety failure budget must be finite and non-negative")
    return budget * env.robot_feedback.new_safety_failure / env.step_dt


def rally_completion(env: PaceReturnEnv, budget: float = 8.0) -> np.ndarray:
    """One-shot bonus when an episode completes all configured balls legally."""
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Rally completion budget must be finite and non-negative")
    completed = getattr(env, "step_rally_completed", None)
    if completed is None:
        return np.zeros(env.num_envs, dtype=np.float32)
    return budget * completed.astype(np.float32) / env.step_dt
