"""Auxiliary reward units, one-shot safety budgets and production termination wiring."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.managers import RewardManager, RewardTermCfg
from unilab.tasks.manipulation.table_tennis import pace_rewards as rewards
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_feedback import JOINT_NAMES, PaceRobotFeedback
from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv


def _reward_env(dt):
    feedback = PaceRobotFeedback(2, 0.00025, np.tile([-2.0, 2.0], (7, 1)))
    feedback.sample_count[:] = 2
    feedback.power_sum[:] = [20, 0]
    feedback.acceleration_sum[:] = [56, 0]
    feedback.limit_sum[:] = [0.1, 0]
    feedback.contact_seen[0, :2] = True
    nominal = np.asarray([0.0, 0.0, 0.3, 0.3, 0.0, 0.0, 1.5])
    position = np.tile(nominal, (2, 1))
    position[0, :3] += [0.7, 1.0, -0.5]
    position[1, 0] = -0.7
    action = np.zeros((2, 7))
    action[0, :2] = [1, -2]
    return SimpleNamespace(
        num_envs=2,
        step_dt=dt,
        robot_feedback=feedback,
        nominal_joint_position=nominal,
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos=position))},
        action_manager=SimpleNamespace(action=action, prev_action=np.zeros_like(action)),
    )


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04])
def test_auxiliary_rates_integrate_once_with_approved_weights_and_remain_pure(dt):
    env = _reward_env(dt)
    terms = {
        "power": RewardTermCfg(func=rewards.mechanical_power, weight=-0.0015),
        "acceleration": RewardTermCfg(func=rewards.joint_acceleration, weight=-3.125e-8),
        "limits": RewardTermCfg(func=rewards.joint_limit_excess, weight=-2.0),
        "contacts": RewardTermCfg(func=rewards.undesired_contacts, weight=-80.0),
        "posture": RewardTermCfg(func=rewards.arm_posture, weight=-0.05),
        "actions": RewardTermCfg(func=rewards.action_smoothness, weight=-0.025),
    }
    manager = RewardManager(terms, env)
    before = {
        name: value.copy()
        for name, value in vars(env.robot_feedback).items()
        if isinstance(value, np.ndarray)
    }
    expected_rate = -0.0015 * 10 - 3.125e-8 * 28 - 2 * 0.05 - 80 * 2 - 0.05 * 1.5 - 0.025 * 5
    for _ in range(2):
        np.testing.assert_allclose(manager.compute(dt), [expected_rate * dt, 0], rtol=1e-6)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(env.robot_feedback, name), value)
    # The rail displacement does not receive a posture-to-home penalty.
    np.testing.assert_allclose(rewards.arm_posture(env), [1.5, 0])


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04])
def test_safety_budget_is_dt_invariant_read_only_and_requires_a_new_owner_pulse(dt):
    env = _reward_env(dt)
    manager = RewardManager(
        {"safety": RewardTermCfg(func=rewards.safety_failure, weight=-1, params={"budget": 20})},
        env,
    )
    env.robot_feedback.latch_safety(np.asarray([True, False]))
    # Re-reading a reward does not consume or manufacture the owner's pulse.
    for _ in range(2):
        np.testing.assert_allclose(manager.compute(dt), [-20, 0])
    env.robot_feedback.begin_step()
    env.robot_feedback.latch_safety(np.asarray([True, False]))
    np.testing.assert_array_equal(manager.compute(dt), 0)
    env.robot_feedback.reset(np.asarray([0]), np.zeros((1, 7)))
    env.robot_feedback.latch_safety(np.asarray([True, False]))
    np.testing.assert_allclose(manager.compute(dt), [-20, 0])


@pytest.mark.parametrize("budget", [-1, np.nan, np.inf])
def test_invalid_safety_budget_fails_closed(budget):
    with pytest.raises(ValueError, match="finite and non-negative"):
        rewards.safety_failure(_reward_env(0.02), budget=budget)


@pytest.fixture
def env(monkeypatch):
    pytest.importorskip("unisim.backend.mujoco.backend")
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


def _current_safety_contribution(env):
    return (
        np.asarray(
            [
                dict(env.reward_manager.get_active_iterable_terms(index))["safety_failure"][0]
                for index in range(2)
            ]
        )
        * env.step_dt
    )


@pytest.mark.parametrize("outcome", ["success", "miss", "deadline"])
def test_production_non_safety_terminal_outcomes_do_not_receive_failure_budget(env, outcome):
    # Inject the task outcome, not a successful trajectory: this checks reward
    # wiring when the production termination manager sees a completed episode.
    if outcome == "deadline":
        env.set_episode_length_buf(np.full(2, env.max_episode_length, dtype=np.int64))
    else:
        for tracker in env.return_trackers:
            tracker.done = True
            tracker.success = outcome == "success"
            tracker.failure_reason = None if outcome == "success" else "own_table_after_hit"
    state = env.step(np.zeros((2, 7), dtype=np.float32))
    assert state.terminated.all()
    assert not env.termination_manager.get_term("robot_safety").any()
    assert not env.robot_feedback.safety_latched.any()
    np.testing.assert_array_equal(_current_safety_contribution(env), 0)


def test_production_measured_joint_speed_causes_exactly_one_safety_budget_and_reset_clears_it(env):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(ASSETS_ROOT_PATH / "robots/panthera/pace_scene.xml"))
    physics = env.physics_backend.get_state(("qpos", "qvel"))
    index = int(model.joint("joint1").dofadr[0])
    physics["qvel"][0, index] = 4
    env.physics_backend.set_state(np.arange(2), physics["qpos"], physics["qvel"])
    state = env.step(np.zeros((2, 7), dtype=np.float32))
    np.testing.assert_array_equal(env.termination_manager.get_term("joint_speed"), [True, False])
    np.testing.assert_array_equal(env.termination_manager.get_term("robot_safety"), [True, False])
    np.testing.assert_array_equal(state.terminated, [True, False])
    np.testing.assert_allclose(_current_safety_contribution(env), [-20, 0])
    assert not env.robot_feedback.contact_seen.any()

    env.reset(np.asarray([0]))
    assert not env.robot_feedback.safety_latched[0]
    assert not env.robot_feedback.new_safety_failure[0]
    env.step(np.zeros((2, 7), dtype=np.float32))
    np.testing.assert_array_equal(_current_safety_contribution(env), 0)
    assert not env.termination_manager.get_term("robot_safety").any()


def test_production_real_body_collision_terminates_and_charges_safety_budget(env):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(ASSETS_ROOT_PATH / "robots/panthera/pace_scene.xml"))
    # The independently established paddle--table collision pose is deliberately
    # invalid; it verifies safety response, not policy reachability.
    pose = [
        0.12170698894531427,
        -0.22611553241632354,
        1.6820451147232143,
        1.287310486175325,
        -0.8762501848239858,
        0.04121362222412168,
        1.5133078190793063,
    ]
    physics = env.physics_backend.get_state(("qpos", "qvel"))
    for name, value in zip(JOINT_NAMES, pose, strict=True):
        joint = model.joint(name)
        physics["qpos"][0, int(joint.qposadr[0])] = value
        physics["qvel"][0, int(joint.dofadr[0])] = 0
    env.physics_backend.set_state(np.arange(2), physics["qpos"], physics["qvel"])
    state = env.step(np.zeros((2, 7), dtype=np.float32))
    assert env.robot_feedback.contact_seen[0].any()
    assert env.termination_manager.get_term("robot_safety")[0]
    assert state.terminated[0]
    np.testing.assert_allclose(_current_safety_contribution(env), [-20, 0])
    env.reset(np.asarray([0]))
    assert not env.robot_feedback.contact_seen[0].any()
    assert not env.robot_feedback.safety_latched[0]
    assert not env.robot_feedback.new_safety_failure[0]
