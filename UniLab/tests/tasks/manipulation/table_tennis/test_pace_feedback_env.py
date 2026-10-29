"""Solved MuJoCo effort/contact feedback through the production task runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_feedback import (
    ACCELERATION_SCALES,
    JOINT_NAMES,
    ROBOT_CONTACT_BODIES,
)
from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv

pytest.importorskip("unisim.backend.mujoco.backend")
mujoco = pytest.importorskip("mujoco")


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(
        "unilab.tasks.manipulation.table_tennis.pace_training.load_apex_model",
        lambda _path: BallApexMLP(),
    )
    root = Path(__file__).resolve().parents[4]
    with initialize_config_dir(version_base=None, config_dir=str(root / "src/unilab/conf/ppo")):
        config = compose(
            config_name="config",
            overrides=["task=panthera_pace/mujoco", "env.auto_reset=false"],
        )
    registry.ensure_registries()
    instance = registry.make(
        "PantheraPaceReturn",
        num_envs=2,
        sim_backend="mujoco",
        env_cfg_override=BackendAdapter(config, root_dir=root).build_task_env_cfg_override(),
    )
    assert isinstance(instance, PaceReturnEnv)
    instance.init_state()
    yield instance
    instance.close()


@pytest.fixture
def model():
    # Independent cold-path metadata, never the production backend's private model/data.
    return mujoco.MjModel.from_xml_path(str(ASSETS_ROOT_PATH / "robots/panthera/pace_scene.xml"))


def _set_robot_pose(env, model, pose):
    state = env.physics_backend.get_state(("qpos", "qvel"))
    for name, value in zip(JOINT_NAMES, pose, strict=True):
        joint = model.joint(name)
        state["qpos"][:, int(joint.qposadr[0])] = value
        state["qvel"][:, int(joint.dofadr[0])] = 0
    env.physics_backend.set_state(np.arange(2), state["qpos"], state["qvel"])


def test_effort_sensor_order_and_real_saturation_are_not_pd_command_estimates(env, model):
    names = tuple(f"pace_effort_{name}" for name in JOINT_NAMES)
    assert tuple(model.sensor(name).dim[0] for name in names) == (1,) * 7
    effort = env.scene.bind_sensor_data(names)
    # A single public backend step isolates solved actuator saturation from the
    # production action slew. The position controls are radians; rail is newtons.
    backend = env.physics_backend
    backend.set_pre_step_control(None)
    control = backend.get_state("ctrl")["ctrl"]
    commands = {
        "rail_force": 100,
        "joint1_position": 2.4,
        "joint2_position": 3.2,
        "joint3_position": 4.0,
        "joint4_position": 1.6,
        "joint5_position": 1.7,
        "joint6_position": -2.5,
    }
    for column, name in enumerate(backend.get_actuator_names()):
        control[:, column] = commands[name]
    backend.step(control, nsteps=1)
    expected = np.array([100, 21, 36, 36, 21, 10, -10])
    np.testing.assert_allclose(effort.read(), np.tile(expected, (2, 1)), atol=1e-6)
    np.testing.assert_allclose(env.robot_feedback.effort, effort.read())
    assert np.all(np.abs(env.robot_feedback.effort[:, 1]) < 30 * 2.4)


def test_eighty_solved_substeps_are_aggregated_and_partial_reset_is_row_local(env):
    feedback = env.robot_feedback
    backend = env.physics_backend
    effort_view = env.scene.bind_sensor_data([f"pace_effort_{name}" for name in JOINT_NAMES])
    original_observer = env._observe_physics
    samples = []

    def observe(physics):
        original_observer(physics)
        robot = env.scene["robot"].data
        samples.append((robot.joint_pos.copy(), robot.joint_vel.copy(), effort_view.read().copy()))

    backend.set_post_step_observer(observe)
    initial_velocity = env.scene["robot"].data.joint_vel.copy()
    actions = np.zeros((2, 7), dtype=np.float32)
    actions[:, 0] = [0.8, -0.5]
    env.step(actions)
    assert len(samples) == 80
    np.testing.assert_array_equal(feedback.sample_count, [80, 80])
    position, velocity, effort = (np.stack(values) for values in zip(*samples, strict=True))
    # Match the declared accumulation precision without relaxing comparisons:
    # native sample power is reduced per sample, then accumulated in float64;
    # velocity history is retained in the feedback owner's float64 buffer.
    previous = np.concatenate((initial_velocity[None], velocity[:-1]), axis=0).astype(np.float64)
    expected_power = np.linalg.norm(effort * velocity, axis=-1).sum(axis=0, dtype=np.float64)
    expected_acceleration = np.square(
        (velocity - previous) / env.physics_dt / ACCELERATION_SCALES
    ).sum(axis=(0, 2))
    np.testing.assert_allclose(feedback.power_sum, expected_power)
    np.testing.assert_allclose(feedback.acceleration_sum, expected_acceleration)
    assert np.all(expected_power > 0)
    assert np.all(expected_acceleration > 0)
    np.testing.assert_allclose(feedback.effort, effort[-1])
    np.testing.assert_allclose(feedback.previous_velocity, velocity[-1])
    assert position.shape == (80, 2, 7)

    fields = (
        "effort",
        "previous_velocity",
        "sample_count",
        "power_sum",
        "acceleration_sum",
        "limit_sum",
        "contact_seen",
        "safety_latched",
        "new_safety_failure",
    )
    other = {name: getattr(feedback, name)[1].copy() for name in fields}
    env.reset(np.array([0]))
    for name in fields:
        np.testing.assert_array_equal(getattr(feedback, name)[1], other[name])
        np.testing.assert_array_equal(getattr(feedback, name)[0], 0)


def test_real_ball_paddle_force_is_excluded_from_robot_safety(env, model):
    backend = env.physics_backend
    paddle_id = backend.get_body_ids(["paddle_frame"])
    position = backend.get_body_pos_w(paddle_id)[:, 0]
    q = backend.get_body_quat_w(paddle_id)[:, 0]
    normal = np.column_stack(
        (
            2 * (q[:, 1] * q[:, 3] + q[:, 0] * q[:, 2]),
            2 * (q[:, 2] * q[:, 3] - q[:, 0] * q[:, 1]),
            1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2),
        )
    )
    state = backend.get_state(("qpos", "qvel"))
    ball = model.joint("ball_free")
    qadr, vadr = int(ball.qposadr[0]), int(ball.dofadr[0])
    state["qpos"][:, qadr : qadr + 3] = position + 0.03 * normal
    state["qvel"][:, vadr : vadr + 3] = -4 * normal
    backend.set_state(np.arange(2), state["qpos"], state["qvel"])
    ball_force = env.scene.bind_sensor_data(["pace_ball_paddle_frame"])
    total_force = env.scene.bind_sensor_data(["pace_total_paddle_frame"])
    original_observer = env._observe_physics
    samples = []

    def observe(physics):
        original_observer(physics)
        samples.append((ball_force.read().copy(), total_force.read().copy()))

    backend.set_post_step_observer(observe)
    env.step(np.zeros((2, 7), dtype=np.float32))
    ball_samples, total_samples = (np.stack(values) for values in zip(*samples, strict=True))
    assert np.max(np.linalg.norm(ball_samples, axis=-1)) > 1.0
    np.testing.assert_allclose(total_samples, ball_samples, atol=1e-9)
    assert not env.robot_feedback.contact_seen.any()
    assert not env.robot_feedback.safety_latched.any()


def test_real_transient_paddle_table_collision_remains_latched_after_force_disappears(env, model):
    # Independent native search found only paddle--table contacts at this pose;
    # it is a deliberately invalid initial state, not an executable policy target.
    collision_pose = [
        0.12170698894531427,
        -0.22611553241632354,
        1.6820451147232143,
        1.287310486175325,
        -0.8762501848239858,
        0.04121362222412168,
        1.5133078190793063,
    ]
    backend = env.physics_backend
    force = env.scene.bind_sensor_data(["pace_total_paddle_frame"])
    assert force.read().shape == (2, 3)
    home = env.scene["robot"].data.joint_pos[0].copy()
    _set_robot_pose(env, model, collision_pose)
    env.robot_feedback.begin_step()
    control = backend.get_state("ctrl")["ctrl"]
    backend.step(control, nsteps=1)
    assert np.all(np.linalg.norm(force.read(), axis=-1) > 1.0)
    index = ROBOT_CONTACT_BODIES.index("paddle_frame")
    assert env.robot_feedback.contact_seen[:, index].all()
    np.testing.assert_array_equal(env.robot_feedback.contact_seen.sum(axis=1), [1, 1])
    assert env.robot_feedback.new_safety_failure.all()
    _set_robot_pose(env, model, home)
    backend.step(control, nsteps=79)
    np.testing.assert_allclose(force.read(), 0, atol=1e-9)
    np.testing.assert_array_equal(env.robot_feedback.sample_count, [80, 80])
    assert env.robot_feedback.contact_seen[:, index].all()
    assert env.robot_feedback.safety_latched.all()
    assert env.robot_feedback.new_safety_failure.all()
    env.robot_feedback.begin_step()
    backend.step(control, nsteps=1)
    assert not env.robot_feedback.contact_seen.any()
    assert not env.robot_feedback.new_safety_failure.any()
    assert env.robot_feedback.safety_latched.all()
