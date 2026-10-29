"""Behavioral contracts for PACE absolute positions and substep rail feedback."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from unisim.backend.base import SimBackend

from unilab.base.entity import EntityCfg, EntityScene
from unilab.managers import ActionManager
from unilab.managers._types import ManagerBasedRlEnv
from unilab.tasks.manipulation.table_tennis.pace_actions import (
    PaceArmPositionActionCfg,
    PaceRailPositionActionCfg,
)

_JOINTS = ("rail_joint", *(f"joint{index}" for index in range(1, 7)))
# Deliberately different from joint order, matching the actual scene actuator order.
_ACTUATORS = (*(f"joint{index}_position" for index in range(1, 7)), "rail_force")
_HOME = np.asarray([0.0, 0.0, 0.3, 0.3, 0.0, 0.0, 1.5], dtype=np.float32)
_LIMITS = np.asarray(
    [[-0.75, 0.75], [-2.4, 2.4], [-0.1, 3.2], [-0.1, 4], [-1.6, 1.6], [-1.7, 1.7], [-2.5, 2.5]],
    dtype=np.float32,
)


class _Backend:
    backend_type = "fake"
    num_envs = 2
    num_actuators = 7

    def __init__(self):
        self.position = np.tile(_HOME, (2, 1))
        self.velocity = np.zeros_like(self.position)
        self.controls = np.vstack((_LIMITS[1:], [-70.0, 90.0]))

    def get_actuator_names(self):
        return _ACTUATORS

    def get_actuator_joint_names(self):
        return (*_JOINTS[1:], _JOINTS[0])

    def get_actuator_ctrl_range(self):
        return self.controls.copy()

    def get_joint_dof_pos_indices(self, names):
        return np.asarray([_JOINTS.index(name) for name in names], dtype=np.int32)

    def get_joint_dof_vel_indices(self, names):
        return self.get_joint_dof_pos_indices(names)

    def get_dof_pos(self):
        return self.position

    def get_dof_vel(self):
        return self.velocity

    def get_default_dof_pos(self):
        return _HOME.copy()

    def get_joint_range(self):
        return _LIMITS.copy()


def _env(*, arm_control_range=None):
    backend = _Backend()
    if arm_control_range is not None:
        backend.controls[0] = arm_control_range
    control = np.zeros((2, 7), dtype=np.float32)
    scene = EntityScene(
        {"robot": EntityCfg(joint_names=_JOINTS, actuator_names=_ACTUATORS)},
        cast(SimBackend, backend),
        control,
    )
    env = cast(ManagerBasedRlEnv, SimpleNamespace(num_envs=2, scene=scene, step_dt=0.02))
    return env, backend, control


def _arm_cfg(**overrides):
    return PaceArmPositionActionCfg(
        **{"entity_name": "robot", "nominal": _HOME[1:].tolist(), "scale": 0.2, **overrides}
    )


def _rail_cfg(**overrides):
    return PaceRailPositionActionCfg(
        **{
            "entity_name": "robot",
            "nominal": 0.0,
            "scale": 0.5,
            "kp": 200.0,
            "kd": 10.0,
            **overrides,
        }
    )


def test_arm_absolute_request_does_not_accumulate_and_apply_does_not_advance_target():
    env, _, control = _env()
    action = _arm_cfg().build(env)
    raw = np.full((2, 6), 3.0, dtype=np.float32)
    action.process_actions(raw)
    np.testing.assert_array_equal(action.raw_action, raw)
    np.testing.assert_allclose(action.desired_target, np.tile(_HOME[1:] + 0.2, (2, 1)))
    np.testing.assert_allclose(action.target, np.tile(_HOME[1:] + 0.02, (2, 1)))
    for _ in range(80):
        action.apply_actions()
    np.testing.assert_allclose(control[:, :6], np.tile(_HOME[1:] + 0.02, (2, 1)))
    for _ in range(40):
        action.process_actions(raw)
    np.testing.assert_allclose(action.target, np.tile(_HOME[1:] + 0.2, (2, 1)))
    np.testing.assert_allclose(action.desired_target, action.target)
    action.process_actions(np.zeros_like(raw))
    np.testing.assert_allclose(action.desired_target, np.tile(_HOME[1:], (2, 1)))
    np.testing.assert_allclose(action.target, np.tile(_HOME[1:] + 0.18, (2, 1)))


def test_research_velocity_requires_explicit_opt_in_and_preserves_rate_limiting():
    env, _, _ = _env()
    with pytest.raises(ValueError, match="1 rad/s"):
        _arm_cfg(max_target_velocity=4.0).build(env)
    action = _arm_cfg(max_target_velocity=4.0, allow_unvalidated_velocity=True).build(env)
    action.process_actions(np.ones((2, 6), dtype=np.float32))
    np.testing.assert_allclose(action.target, np.tile(_HOME[1:] + 0.08, (2, 1)))


def test_arm_respects_joint_and_actuator_position_ranges():
    env, _, _ = _env(arm_control_range=(-1.0, 1.0))
    action = _arm_cfg(scale=10.0).build(env)
    action.process_actions(np.asarray([[1.0] * 6, [-1.0] * 6], dtype=np.float32))
    upper, lower = _LIMITS[1:, 1].copy(), _LIMITS[1:, 0].copy()
    upper[0], lower[0] = 1.0, -1.0
    np.testing.assert_allclose(action.desired_target, [upper, lower])


def test_rail_pd_reads_new_state_on_each_apply_and_preserves_asymmetric_force_limits():
    env, backend, control = _env()
    action = _rail_cfg(scale=10.0).build(env)
    assert action.requires_substep_state_feedback
    raw = np.asarray([[2.0], [-2.0]], dtype=np.float32)
    action.process_actions(raw)
    action.apply_actions()
    np.testing.assert_allclose(action.target[:, 0], [0.75, -0.75])
    np.testing.assert_allclose(control[:, 6], [90.0, -70.0])
    backend.position[:, 0] = [0.70, -0.70]
    backend.velocity[:, 0] = [0.5, -0.5]
    action.apply_actions()
    np.testing.assert_allclose(control[:, 6], [5.0, -5.0], atol=1e-5)
    np.testing.assert_array_equal(control[:, :6], 0.0)
    action.process_actions(raw)
    np.testing.assert_allclose(action.desired_target[:, 0], [0.75, -0.75])
    np.testing.assert_array_equal(action.raw_action, raw)


def test_rail_config_force_limit_can_only_narrow_actuator_range():
    env, _, control = _env()
    action = _rail_cfg(force_limit=15.0).build(env)
    action.process_actions(np.asarray([[1.0], [-1.0]], dtype=np.float32))
    action.apply_actions()
    np.testing.assert_allclose(control[:, 6], [15.0, -15.0])


def test_seven_channels_route_independently_through_action_manager():
    env, _, control = _env()
    manager = ActionManager({"rail": _rail_cfg(), "arm": _arm_cfg()}, env)
    assert manager.total_action_dim == 7
    assert manager.requires_substep_state_feedback
    for channel in range(7):
        manager.reset()
        raw = np.zeros((2, 7), dtype=np.float32)
        raw[:, channel] = 1.0
        manager.process_action(raw)
        manager.apply_action()
        expected = np.tile(_HOME[1:].tolist() + [0.0], (2, 1))
        if channel == 0:
            expected[:, 6] = 90.0
        else:
            expected[:, channel - 1] += 0.02
        np.testing.assert_allclose(control, expected, atol=1e-7)
        np.testing.assert_array_equal(manager.action, raw)


@pytest.mark.parametrize("kind", ["arm", "rail"])
def test_partial_reset_synchronizes_only_selected_targets_and_raw_actions(kind):
    env, backend, _ = _env()
    action = (_arm_cfg() if kind == "arm" else _rail_cfg()).build(env)
    action.process_actions(np.ones((2, action.action_dim), dtype=np.float32))
    previous = action.target[0].copy()
    backend.position[1] = [0.1, 0.1, 0.4, 0.5, 0.1, -0.2, 1.2]
    action.reset(np.asarray([1], dtype=np.int32))
    measured = backend.position[1, 1:] if kind == "arm" else backend.position[1, :1]
    np.testing.assert_array_equal(action.target[0], previous)
    np.testing.assert_allclose(action.target[1], measured)
    np.testing.assert_allclose(action.desired_target[1], measured)
    np.testing.assert_array_equal(action.raw_action[0], 1.0)
    np.testing.assert_array_equal(action.raw_action[1], 0.0)


@pytest.mark.parametrize("kind", ["arm", "rail"])
def test_invalid_actions_do_not_write_control(kind):
    env, _, control = _env()
    action = (_arm_cfg() if kind == "arm" else _rail_cfg()).build(env)
    with pytest.raises(ValueError, match="expected action shape"):
        action.process_actions(np.zeros((2, action.action_dim + 1)))
    with pytest.raises(ValueError, match="NaN or Inf"):
        action.process_actions(np.full((2, action.action_dim), np.nan))
    np.testing.assert_array_equal(control, 0.0)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"max_target_velocity": 1.01}, "1 rad/s"),
        ({"max_target_velocity": 0}, "positive"),
        ({"scale": -1}, "non-negative"),
        ({"nominal": [10.0] * 6}, "inside"),
        ({"nominal": [0.0] * 5}, "sequence of 6"),
        ({"scale": float("inf")}, "finite"),
    ],
)
def test_arm_configuration_fails_closed(overrides, match):
    env, _, _ = _env()
    with pytest.raises((ValueError, TypeError), match=match):
        _arm_cfg(**overrides).build(env)


@pytest.mark.parametrize("overrides", [{"kp": 0}, {"kd": -1}, {"force_limit": 0}])
def test_rail_configuration_fails_closed(overrides):
    env, _, _ = _env()
    with pytest.raises(ValueError):
        _rail_cfg(**overrides).build(env)
