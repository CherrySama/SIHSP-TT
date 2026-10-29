"""PACE position actions and optional arm target rates for seven-axis Panthera.

Default outputs select absolute nominal-relative positions. The independent
arm-velocity research profile integrates bounded target rates each control tick.
Rail PD gains are explicit experiment configuration, not calibrated hardware data.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from unilab.dtype_config import get_global_dtype
from unilab.managers import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
    from unilab.base.entity import Entity
    from unilab.managers._types import ManagerBasedRlEnv


def _scalar(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'non-negative'}")
    return result


def _vector(value: Any, width: int, name: str, *, non_negative: bool = False) -> np.ndarray:
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        result = np.full(width, value, dtype=get_global_dtype())
    elif isinstance(value, (tuple, list)) and len(value) == width:
        if any(isinstance(item, (bool, np.bool_)) or not isinstance(item, Real) for item in value):
            raise TypeError(f"{name} must contain real numbers")
        result = np.asarray(value, dtype=get_global_dtype()).copy()
    else:
        raise ValueError(f"{name} must be a real scalar or a sequence of {width} values")
    if not np.isfinite(result).all() or (non_negative and np.any(result < 0)):
        raise ValueError(f"{name} must be finite{' and non-negative' if non_negative else ''}")
    return result


def _bind(entity: Entity, joint_names: tuple[str, ...], actuator_names: tuple[str, ...]):
    joint_ids, resolved_joints = entity.find_joints(joint_names, preserve_order=True)
    actuator_ids, resolved_actuators = entity.find_actuators(actuator_names, preserve_order=True)
    if tuple(resolved_joints) != joint_names or tuple(resolved_actuators) != actuator_names:
        raise ValueError("PACE actions require one ordered joint and actuator per axis")
    # Entity owns the actual joint-to-actuator mapping; reject passive axes now.
    _, actuated_joints = entity.find_joints_by_actuator_names(joint_names)
    if tuple(actuated_joints) != joint_names:
        raise ValueError("PACE action joints must each have an actuator in the declared order")
    ids = np.asarray(joint_ids, dtype=np.intp)
    limits = np.asarray(entity.data.soft_joint_pos_limits)[ids].copy()
    controls = np.asarray(entity.data.actuator_ctrl_range)[actuator_ids].copy()
    for name, ranges in (("joint position", limits), ("actuator control", controls)):
        if not np.isfinite(ranges).all() or np.any(ranges[:, 0] >= ranges[:, 1]):
            raise ValueError(f"PACE {name} ranges must be finite with lower < upper")
    ids.setflags(write=False)
    return ids, limits, controls


class _PacePositionAction(ActionTerm):
    """Common raw-action storage and absolute nominal-relative target selection."""

    _entity: Entity
    _joint_ids: np.ndarray

    def _initialize(self, nominal: Any, scale: Any, lower: np.ndarray, upper: np.ndarray) -> None:
        self._lower, self._upper = lower.copy(), upper.copy()
        if np.any(self._lower >= self._upper):
            raise ValueError("PACE target position ranges must have lower < upper")
        self._nominal = _vector(nominal, len(lower), "nominal")
        self._scale = _vector(scale, len(lower), "scale", non_negative=True)
        if np.any(self._nominal < lower) or np.any(self._nominal > upper):
            raise ValueError("nominal must be inside the target position ranges")
        self._raw_action = np.zeros((self.num_envs, len(lower)), dtype=get_global_dtype())
        self._desired_target = np.broadcast_to(self._nominal, self._raw_action.shape).copy()
        self._target = self._entity.data.joint_pos[:, self._joint_ids].copy()
        np.clip(self._target, self._lower, self._upper, out=self._target)

    @property
    def action_dim(self) -> int:
        return len(self._joint_ids)

    @property
    def raw_action(self) -> np.ndarray:
        return self._raw_action

    @property
    def desired_target(self) -> np.ndarray:
        """Absolute requested position after raw-action and position clipping."""
        return self._desired_target

    @property
    def target(self) -> np.ndarray:
        """Position sent to the actuator or rail PD, after any command rate limit."""
        return self._target

    def _process(self, actions: np.ndarray) -> None:
        if not isinstance(actions, np.ndarray):
            raise TypeError("PACE actions must be an np.ndarray")
        if actions.shape != self._raw_action.shape:
            raise ValueError(f"expected action shape {self._raw_action.shape}, got {actions.shape}")
        if not np.isfinite(actions).all():
            raise ValueError("PACE actions received NaN or Inf")
        self._raw_action[:] = actions
        np.clip(actions, -1.0, 1.0, out=self._desired_target)
        self._desired_target *= self._scale
        self._desired_target += self._nominal
        np.clip(self._desired_target, self._lower, self._upper, out=self._desired_target)

    def reset(self, env_ids: np.ndarray | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw_action[ids] = 0.0
        measured = self._entity.data.joint_pos[ids][:, self._joint_ids]
        self._target[ids] = np.clip(measured, self._lower, self._upper)
        self._desired_target[ids] = self._target[ids]


@dataclass(kw_only=True)
class PaceArmPositionActionCfg(ActionTermCfg):
    """Arm targets; speeds above the retained ceiling require explicit research opt-in."""

    nominal: tuple[float, ...] | list[float]
    scale: float | tuple[float, ...] | list[float]
    max_target_velocity: float = 1.0
    allow_unvalidated_velocity: bool = False

    def build(self, env: ManagerBasedRlEnv) -> PaceArmPositionAction:
        return PaceArmPositionAction(self, env)


class PaceArmPositionAction(_PacePositionAction):
    def __init__(self, cfg: PaceArmPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        if cfg.clip is not None:
            raise ValueError(
                "PACE uses fixed raw-action clipping; actuator-name clip is unsupported"
            )
        joints = tuple(f"joint{index}" for index in range(1, 7))
        actuators = tuple(f"joint{index}_position" for index in range(1, 7))
        self._joint_ids, limits, controls = _bind(self._entity, joints, actuators)
        velocity = _scalar(cfg.max_target_velocity, "max_target_velocity", positive=True)
        if not isinstance(cfg.allow_unvalidated_velocity, bool):
            raise TypeError("allow_unvalidated_velocity must be boolean")
        if velocity > 1.0 and not cfg.allow_unvalidated_velocity:
            raise ValueError("max_target_velocity must not exceed the retained 1 rad/s limit")
        self._max_target_step = velocity * _scalar(env.step_dt, "step_dt", positive=True)
        self._initialize(
            cfg.nominal,
            cfg.scale,
            np.maximum(limits[:, 0], controls[:, 0]),
            np.minimum(limits[:, 1], controls[:, 1]),
        )

    def process_actions(self, actions: np.ndarray) -> None:
        self._process(actions)
        delta = np.clip(
            self._desired_target - self._target, -self._max_target_step, self._max_target_step
        )
        self._target += delta
        np.clip(self._target, self._lower, self._upper, out=self._target)

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self._target, joint_ids=self._joint_ids)


@dataclass(kw_only=True)
class PaceRailPositionActionCfg(ActionTermCfg):
    """Rail position selection and explicit, independently validated PD gains."""

    nominal: float
    scale: float
    kp: float
    kd: float
    force_limit: float = 100.0

    def build(self, env: ManagerBasedRlEnv) -> PaceRailPositionAction:
        return PaceRailPositionAction(self, env)


class PaceRailPositionAction(_PacePositionAction):
    """Convert a held rail position target to force from each substep's state."""

    requires_substep_state_feedback: ClassVar[bool] = True

    def __init__(self, cfg: PaceRailPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        if cfg.clip is not None:
            raise ValueError(
                "PACE uses fixed raw-action clipping; actuator-name clip is unsupported"
            )
        self._joint_ids, limits, controls = _bind(self._entity, ("rail_joint",), ("rail_force",))
        self._kp = _scalar(cfg.kp, "kp", positive=True)
        self._kd = _scalar(cfg.kd, "kd")
        force_limit = _scalar(cfg.force_limit, "force_limit", positive=True)
        self._force_lower = np.maximum(controls[:, 0], -force_limit)
        self._force_upper = np.minimum(controls[:, 1], force_limit)
        if np.any(self._force_lower >= 0) or np.any(self._force_upper <= 0):
            raise ValueError("rail actuator control range must allow positive and negative force")
        self._initialize(cfg.nominal, cfg.scale, limits[:, 0], limits[:, 1])
        self._force = np.zeros_like(self._target)

    @property
    def force(self) -> np.ndarray:
        return self._force

    def process_actions(self, actions: np.ndarray) -> None:
        self._process(actions)
        self._target[:] = self._desired_target

    def apply_actions(self) -> None:
        position = self._entity.data.joint_pos[:, self._joint_ids]
        velocity = self._entity.data.joint_vel[:, self._joint_ids]
        if not np.isfinite(position).all() or not np.isfinite(velocity).all():
            raise ValueError("rail feedback contains NaN or Inf")
        self._force[:] = self._kp * (self._target - position) - self._kd * velocity
        np.clip(self._force, self._force_lower, self._force_upper, out=self._force)
        self._entity.set_joint_effort_target(self._force, joint_ids=self._joint_ids)

    def reset(self, env_ids: np.ndarray | slice | None = None) -> None:
        super().reset(env_ids)
        self._force[slice(None) if env_ids is None else env_ids] = 0.0


__all__ = [
    "PaceArmPositionAction",
    "PaceArmPositionActionCfg",
    "PaceRailPositionAction",
    "PaceRailPositionActionCfg",
]
