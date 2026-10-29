"""Real reward/prediction lifecycle integration, independent of local weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv
from unilab.tasks.manipulation.table_tennis.return_events import ReturnEvent

pytest.importorskip("unisim.backend.mujoco.backend")


@pytest.fixture
def env(monkeypatch, request):
    # Unit integration uses a fresh network; CLI validation separately uses final weights.
    monkeypatch.setattr(
        "unilab.tasks.manipulation.table_tennis.pace_training.load_apex_model",
        lambda _path: BallApexMLP(),
    )
    root = Path(__file__).resolve().parents[4]
    with initialize_config_dir(version_base=None, config_dir=str(root / "src/unilab/conf/ppo")):
        profile = getattr(request, "param", "mujoco")
        profile, extra = profile if isinstance(profile, tuple) else (profile, [])
        config = compose(config_name="config", overrides=[f"task=panthera_pace/{profile}", *extra])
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


@pytest.mark.parametrize("env", ["central_short"], indirect=True)
def test_central_course_launches_fixed_ball_and_partial_reset_preserves_peer(env):
    ball = env.scene["ball"].data
    np.testing.assert_allclose(ball.root_link_pos_w, [[1.35, 0, 1.03]] * 2)
    np.testing.assert_allclose(ball.root_link_lin_vel_w, [[-5.45, 0, 1.7]] * 2)
    assert env.obs_groups_spec == {"obs": 43, "critic": 68}
    env.step(np.zeros((2, 7), dtype=np.float32))
    peer_position = ball.root_link_pos_w[1].copy()
    peer_velocity = ball.root_link_lin_vel_w[1].copy()
    env.reset(np.array([0]))
    np.testing.assert_allclose(ball.root_link_pos_w[0], [1.35, 0, 1.03])
    np.testing.assert_allclose(ball.root_link_lin_vel_w[0], [-5.45, 0, 1.7])
    np.testing.assert_array_equal(ball.root_link_pos_w[1], peer_position)
    np.testing.assert_array_equal(ball.root_link_lin_vel_w[1], peer_velocity)


@pytest.mark.parametrize("env", ["forehand_short"], indirect=True)
def test_forehand_course_reset_targets_and_posture_reference_agree(env):
    nominal = np.asarray([-0.288262, 1.5708, 0.3, 0.3, 0, 0, 1.3])
    np.testing.assert_allclose(env.scene["robot"].data.joint_pos, [nominal] * 2)
    np.testing.assert_allclose(env.nominal_joint_position, nominal)
    np.testing.assert_allclose(env.action_manager.get_term("arm").target, [nominal[1:]] * 2)
    env.step(np.zeros((2, 7), dtype=np.float32))
    np.testing.assert_allclose(env.action_manager.get_term("arm").target, [nominal[1:]] * 2)
    assert not env.robot_feedback.safety_latched.any()


@pytest.mark.parametrize("env", ["forehand_short_targets"], indirect=True)
def test_command_memory_observes_issued_slew_target_and_preserves_actor_prefix(env):
    from unilab.tasks.manipulation.table_tennis.pace_env import (
        pace_actor_with_arm_targets,
        pace_critic_with_arm_targets,
    )

    assert env.obs_groups_spec == {"obs": 49, "critic": 74}
    arm = env.action_manager.get_term("arm")
    np.testing.assert_allclose(env.state.obs["obs"][:, -6:], arm.target)
    initial_target = arm.target.copy()
    action = np.zeros((2, 7), dtype=np.float32)
    action[:, 1:] = 1
    state = env.step(action)
    np.testing.assert_allclose(arm.target, initial_target + 0.08, atol=1e-6)
    assert not np.allclose(arm.target, arm.desired_target)
    np.testing.assert_allclose(state.obs["obs"][:, -6:], arm.target)
    np.testing.assert_array_equal(state.obs["critic"][:, :49], state.obs["obs"])
    base = env.pace_observations()
    np.testing.assert_array_equal(state.obs["obs"][:, :43], base["obs"])
    np.testing.assert_array_equal(state.obs["critic"][:, 49:], base["critic"][:, 43:])
    before = arm.target.copy()
    sensor_times = env.sensor.snapshot(env.physics_substeps * env.physics_dt).timestamps_s
    actor = pace_actor_with_arm_targets(env)
    env.reference_position += 0.2
    np.testing.assert_array_equal(pace_actor_with_arm_targets(env), actor)
    assert not np.array_equal(pace_critic_with_arm_targets(env), state.obs["critic"])
    np.testing.assert_array_equal(arm.target, before)
    np.testing.assert_array_equal(
        env.sensor.snapshot(env.physics_substeps * env.physics_dt).timestamps_s, sensor_times
    )
    peer = env.state.obs["obs"][1].copy()
    env.reset(np.array([0]))
    np.testing.assert_array_equal(env.state.obs["obs"][1], peer)
    np.testing.assert_allclose(env.state.obs["obs"][0, -6:], arm.target[0])
    np.testing.assert_allclose(arm.target[0], env.scene["robot"].data.joint_pos[0, 1:])


@pytest.mark.parametrize("env", ["forehand_short_targets"], indirect=True)
def test_command_memory_terminal_observation_precedes_autoreset(env):
    arm = env.action_manager.get_term("arm")
    initial = arm.target.copy()
    env.set_episode_length_buf(np.full(2, env.max_episode_length - 1, dtype=np.int64))
    action = np.zeros((2, 7), dtype=np.float32)
    action[:, 1:] = 1
    state = env.step(action)
    assert state.terminated.all()
    assert state.final_observation is not None
    np.testing.assert_allclose(state.final_observation["obs"][:, -6:], initial + 0.08, atol=1e-6)
    np.testing.assert_allclose(state.obs["obs"][:, -6:], initial, atol=1e-6)
    np.testing.assert_allclose(arm.target, initial, atol=1e-6)


@pytest.mark.parametrize("env", ["forehand_short_kinematics"], indirect=True)
def test_encoder_kinematics_observes_only_causal_feedback_and_preserves_critic_prefix(
    env, monkeypatch
):
    from unilab.tasks.manipulation.table_tennis.pace_env import (
        pace_actor_with_paddle_kinematics,
        pace_critic_with_paddle_kinematics,
    )

    assert env.obs_groups_spec == {"obs": 61, "critic": 86}
    base = env.pace_observations()
    actor = pace_actor_with_paddle_kinematics(env)
    np.testing.assert_array_equal(actor[:, :43], base["obs"])
    np.testing.assert_array_equal(actor[:, 43:49], env.action_manager.get_term("arm").target)
    np.testing.assert_array_equal(pace_critic_with_paddle_kinematics(env)[:, :61], actor)
    np.testing.assert_array_equal(
        pace_critic_with_paddle_kinematics(env)[:, 61:], base["critic"][:, 43:]
    )
    np.testing.assert_array_equal(
        actor[:, 49:], env.paddle_kinematics.features(actor[:, :7], actor[:, 7:14])
    )
    env.reference_position += 0.2
    np.testing.assert_array_equal(pace_actor_with_paddle_kinematics(env), actor)
    monkeypatch.setattr(
        env.physics_backend,
        "evaluate_body_poses",
        lambda *_: pytest.fail("online observation called the cold backend FK API"),
    )
    np.testing.assert_array_equal(pace_actor_with_paddle_kinematics(env), actor)
    env.step(np.full((2, 7), 0.4, dtype=np.float32))
    peer = env.state.obs["obs"][1].copy()
    env.reset(np.array([0]))
    np.testing.assert_array_equal(env.state.obs["obs"][1], peer)
    current = env.state.obs["obs"]
    np.testing.assert_array_equal(
        current[:, 49:], env.paddle_kinematics.features(current[:, :7], current[:, 7:14])
    )
    env.set_episode_length_buf(np.full(2, env.max_episode_length - 1, dtype=np.int64))
    state = env.step(np.full((2, 7), -0.3, dtype=np.float32))
    assert state.terminated.all()
    terminal = state.final_observation["obs"]
    np.testing.assert_array_equal(
        terminal[:, 49:], env.paddle_kinematics.features(terminal[:, :7], terminal[:, 7:14])
    )
    np.testing.assert_array_equal(state.final_observation["critic"][:, :61], terminal)


@pytest.mark.parametrize("env", ["forehand_short_slope"], indirect=True)
def test_ball_slope_uses_same_history_and_resets_without_privileged_phase(env):
    from unilab.tasks.manipulation.table_tennis.pace_env import pace_actor_with_ball_slope
    from unilab.tasks.manipulation.table_tennis.pace_observations import history_linear_slope

    assert env.obs_groups_spec == {"obs": 64, "critic": 89}
    for _ in range(5):
        env.step(np.zeros((2, 7), dtype=np.float32))
    actor = pace_actor_with_ball_slope(env)
    expected = history_linear_slope(actor[:, 21:36].reshape(2, 5, 3), actor[:, 40] > 0.5)
    np.testing.assert_array_equal(actor[:, 61:], expected)
    env.reference_position += 100
    np.testing.assert_array_equal(pace_actor_with_ball_slope(env), actor)
    np.testing.assert_array_equal(env.state.obs["critic"][:, :64], actor)
    peer = actor[1].copy()
    env.reset(np.array([0]))
    np.testing.assert_array_equal(env.state.obs["obs"][0, 61:], 0)
    np.testing.assert_array_equal(env.state.obs["obs"][1], peer)
    env.set_episode_length_buf(np.full(2, env.max_episode_length - 1, dtype=np.int64))
    state = env.step(np.zeros((2, 7), dtype=np.float32))
    terminal = state.final_observation["obs"]
    np.testing.assert_array_equal(state.final_observation["critic"][:, :64], terminal)
    np.testing.assert_array_equal(
        terminal[:, 61:],
        history_linear_slope(terminal[:, 21:36].reshape(2, 5, 3), terminal[:, 40] > 0.5),
    )


@pytest.mark.parametrize("env", ["forehand_short_tn24"], indirect=True)
def test_tn_total_effort_is_substep_bounded_and_command_memory_stays_physical(env):
    assert env.obs_groups_spec == {"obs": 64, "critic": 89}
    assert env.action_manager.total_action_dim == 7
    original_bounds = env._tn_envelope.bounds

    def tight_bounds(velocity, requested):
        lower, upper = original_bounds(velocity, requested)
        lower = np.maximum(lower, -0.2)
        upper = np.minimum(upper, 0.2)
        env._tn_envelope.last_lower = lower
        env._tn_envelope.last_upper = upper
        return lower, upper

    env._tn_envelope.bounds = tight_bounds
    original_post = env._observe_physics
    samples = []

    def observe(backend):
        original_post(backend)
        diagnostic = env.tn_diagnostic
        actual = env._effort_sensors.read()[:, 1:]
        assert np.all(actual <= diagnostic["upper"] + 2e-5)
        assert np.all(actual >= diagnostic["lower"] - 2e-5)
        np.testing.assert_allclose(actual, diagnostic["applied_effort"], atol=2e-5)
        samples.append(actual.copy())

    env.physics_backend.set_post_step_observer(observe)
    for _ in range(2):
        env.step(np.full((2, 7), 0.9, dtype=np.float32))
    assert len(samples) == 160
    np.testing.assert_array_equal(
        env.state.obs["obs"][:, 43:49], env.action_manager.get_term("arm").target
    )
    peer = {k: v[1].copy() for k, v in env.tn_diagnostic.items()}
    env.reset(np.array([0]))
    for key, value in env.tn_diagnostic.items():
        np.testing.assert_array_equal(value[0], 0)
        np.testing.assert_array_equal(value[1], peer[key])


def test_true_reference_affects_critic_and_reward_but_cannot_change_actor(env):
    assert env.obs_groups_spec == {"obs": 43, "critic": 68}
    assert env.reference_valid.all()
    old = env.pace_observations()
    env.reference_position += [0.0, 0.1, 0.2]
    new = env.pace_observations()
    np.testing.assert_array_equal(old["obs"], new["obs"])
    assert not np.array_equal(old["critic"], new["critic"])
    state = env.step(np.zeros((2, 7), dtype=np.float32))
    np.testing.assert_allclose(env.reward_contributions.sum(axis=1), state.reward)
    assert np.all(state.reward > 0)


def test_partial_reset_preserves_other_reference_and_reward_accounting(env):
    env.step(np.zeros((2, 7), dtype=np.float32))
    old_reference = env.reference_position[1].copy()
    old_reward = env.reward_contributions[1].copy()
    old_observation = env.state.obs["obs"][1].copy()
    env.reset(np.array([0]))
    np.testing.assert_array_equal(env.reference_position[1], old_reference)
    np.testing.assert_array_equal(env.reward_contributions[1], old_reward)
    np.testing.assert_array_equal(env.state.obs["obs"][1], old_observation)
    np.testing.assert_array_equal(env.reward_contributions[0], 0)
    np.testing.assert_array_equal(env.state.info["return"]["reward_contributions"][0], 0)
    np.testing.assert_array_equal(env.state.info["return"]["reward_contributions"][1], old_reward)
    assert env.reference_valid[0]


def test_outgoing_forecast_is_computed_once_and_is_cleared_on_reset(env):
    outgoing = ReturnEvent("outgoing_state", 0.001, (-0.7, 0, 1.1), (4, 0, 1))
    env.return_trackers[0].hit_time = 0.0005
    env.return_trackers[0].outgoing_state = outgoing
    env.step(np.zeros((2, 7), dtype=np.float32))
    assert env.predicted_net_valid[0] and env.predicted_landing_valid[0]
    first = env.predicted_landing_position[0].copy()
    # Changing a later outgoing buffer cannot reward/recompute the same contact again.
    env.return_trackers[0].outgoing_state = ReturnEvent(
        "outgoing_state", 0.002, (-0.7, 0, 1.1), (8, 0, 1)
    )
    env.step(np.zeros((2, 7), dtype=np.float32))
    np.testing.assert_array_equal(env.predicted_landing_position[0], first)
    env.reset(np.array([0]))
    assert not env.predicted_landing_valid[0] and not env.predicted_net_valid[0]
    assert set(env.state.info["return"]["prediction_reasons"][0]) == {"incoming"}
