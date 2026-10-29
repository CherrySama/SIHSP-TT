"""Native position-PD effort envelope; no inverse-dynamics tracking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np

from unisim.backend.base import (
    PositionServoEffortResult,
    PositionServoEffortView,
    ServoEffortLimitFn,
)

from .tracking import _names, _require_static_model, _scalar_joint_ids


def bind_position_servo_effort_control(
    backend: Any, joint_names: Sequence[str], actuator_names: Sequence[str]
) -> PositionServoEffortView:
    """Cache validated native servo metadata and one read-only scratch data object."""
    _require_static_model(backend)
    model = backend._model
    names = _names(joint_names, "joint_names")
    actuators = _names(actuator_names, "actuator_names")
    if len(names) != len(actuators):
        raise ValueError("servo requires one actuator per joint")
    joints = _scalar_joint_ids(model, names)
    actuator_ids, kp, kd = [], [], []
    for joint, name in zip(joints, actuators, strict=True):
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator < 0:
            raise ValueError(f"unknown actuator {name!r}")
        if (
            int(model.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT)
            or int(model.actuator_trnid[actuator, 0]) != joint
            or not np.array_equal(model.actuator_gear[actuator], [1, 0, 0, 0, 0, 0])
            or int(model.actuator_dyntype[actuator]) != int(mujoco.mjtDyn.mjDYN_NONE)
            or int(model.actuator_gaintype[actuator]) != int(mujoco.mjtGain.mjGAIN_FIXED)
            or int(model.actuator_biastype[actuator]) != int(mujoco.mjtBias.mjBIAS_AFFINE)
        ):
            raise NotImplementedError("servo requires direct unit-gear linear position actuators")
        gain = np.asarray(model.actuator_gainprm[actuator])
        bias = np.asarray(model.actuator_biasprm[actuator])
        if (
            not np.isfinite(gain).all()
            or not np.isfinite(bias).all()
            or gain[0] <= 0
            or np.any(gain[1:] != 0)
            or bias[0] != 0
            or bias[1] != -gain[0]
            or bias[2] > 0
            or np.any(bias[3:] != 0)
        ):
            raise NotImplementedError("servo requires positive kp and zero-velocity affine PD")
        if (
            bool(model.actuator_ctrllimited[actuator])
            or bool(model.actuator_forcelimited[actuator])
            or not bool(model.jnt_actgravcomp[joint])
            or not bool(model.jnt_actfrclimited[joint])
        ):
            raise NotImplementedError(
                "servo requires disabled native control/actuator-force clamps, "
                "actuator-routed gravity and static joint total-force caps"
            )
        if (
            np.count_nonzero(
                (model.actuator_trntype == int(mujoco.mjtTrn.mjTRN_JOINT))
                & (model.actuator_trnid[:, 0] == joint)
            )
            != 1
        ):
            raise NotImplementedError("servo joints require a single direct actuator")
        actuator_ids.append(actuator)
        kp.append(float(gain[0]))
        kd.append(float(-bias[2]))
    act_ids = np.asarray(actuator_ids, dtype=np.intp)
    qpos_ids = np.asarray(model.jnt_qposadr[joints], dtype=np.intp)
    dof_ids = np.asarray(model.jnt_dofadr[joints], dtype=np.intp)
    kp_array, kd_array = np.asarray(kp), np.asarray(kd)
    effort_lower = np.asarray(model.jnt_actfrcrange[joints, 0]).copy()
    effort_upper = np.asarray(model.jnt_actfrcrange[joints, 1]).copy()
    position_lower = np.maximum(
        model.actuator_ctrlrange[act_ids, 0],
        np.where(model.jnt_limited[joints], model.jnt_range[joints, 0], -np.inf),
    )
    position_upper = np.minimum(
        model.actuator_ctrlrange[act_ids, 1],
        np.where(model.jnt_limited[joints], model.jnt_range[joints, 1], np.inf),
    )
    scratch = mujoco.MjData(model)

    def compute(
        positions: np.ndarray, limit_callback: ServoEffortLimitFn
    ) -> PositionServoEffortResult:
        _require_static_model(backend)
        if backend._pool is None:
            raise RuntimeError("servo compute requires a materialized backend")
        q = np.empty_like(positions)
        velocity = np.empty_like(positions)
        gravity = np.empty_like(positions)
        for env in range(backend._num_envs):
            scratch.qpos[:] = backend._qpos_view[env]
            scratch.qvel[:] = backend._qvel_view[env]
            mujoco.mj_forward(model, scratch)
            q[env] = scratch.qpos[qpos_ids]
            velocity[env] = scratch.qvel[dof_ids]
            gravity[env] = scratch.qfrc_gravcomp[dof_ids]
        pd = np.clip(kp_array * (positions - q) - kd_array * velocity, effort_lower, effort_upper)
        requested = pd + gravity
        bounds = limit_callback(velocity.copy(), requested.copy())
        if not isinstance(bounds, tuple) or len(bounds) != 2:
            raise ValueError("servo callback must return a (lower, upper) tuple")
        low, high = (np.asarray(x) for x in bounds)
        for bound in (low, high):
            if (
                bound.shape != positions.shape
                or bound.dtype.kind not in "fi"
                or not np.isfinite(bound).all()
            ):
                raise ValueError("servo bounds must be finite real arrays with shape (N, J)")
        if np.any(low >= high) or np.any(low < effort_lower) or np.any(high > effort_upper):
            raise ValueError("servo bounds must have lower < upper within static effort caps")
        applied = np.clip(requested, np.maximum(low, effort_lower), np.minimum(high, effort_upper))
        control = q + (applied - gravity + kd_array * velocity) / kp_array
        return PositionServoEffortResult(control, requested, applied, gravity, velocity)

    return PositionServoEffortView(
        names,
        actuators,
        backend._num_envs,
        tuple(kp),
        tuple(kd),
        tuple(effort_lower),
        tuple(effort_upper),
        tuple(position_lower),
        tuple(position_upper),
        compute,
    )
