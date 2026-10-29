"""Task reward conversion: phase, nominal geometry and real contact budgets."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.managers import RewardManager, RewardTermCfg
from unilab.tasks.manipulation.table_tennis import pace_rewards as rewards
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_feedback import JOINT_NAMES, contact_quality_score
from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv


def test_contact_quality_corrects_radius_and_thickness_without_detecting_contact():
    clearance = 0.02 + 0.00725
    # Both playable faces share the same centre-distance quality. This pure
    # geometric function deliberately has no authority to declare a collision.
    ball = np.array(
        [
            [0, 0, clearance],
            [0, 0, -clearance],
            [0, 0, clearance + 0.025],
            [0, 0, clearance + 0.05],
            [0, 0, clearance + 0.1],
            [0, 0, 0],
        ]
    )
    before = ball.copy()
    np.testing.assert_allclose(
        contact_quality_score(ball, np.zeros_like(ball), 0.02, 0.00725, 0.05),
        [1, 1, 0.5, 0, 0, 1],
        atol=1e-14,
    )
    np.testing.assert_array_equal(ball, before)


@pytest.mark.parametrize("length", [0, -0.01, np.nan, np.inf])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_invalid_quality_lengths_fail_closed(length, index):
    lengths = [0.02, 0.00725, 0.05]
    lengths[index] = length
    with pytest.raises(ValueError, match="finite and positive"):
        contact_quality_score(np.zeros((1, 3)), np.zeros((1, 3)), *lengths)


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04])
def test_quality_budget_requires_release_and_is_read_only_under_manager_dt(dt):
    env = SimpleNamespace(
        num_envs=3,
        step_dt=dt,
        contact_quality=np.array([0.25, 1.0, 0.75]),
        step_return_events=[
            [SimpleNamespace(kind="paddle_release")],
            [SimpleNamespace(kind="paddle_hit")],
            [],
        ],
    )
    manager = RewardManager(
        {"quality": RewardTermCfg(func=rewards.paddle_contact_quality, weight=1)}, env
    )
    before = env.contact_quality.copy()
    np.testing.assert_allclose(manager.compute(dt), [0.75, 0, 0])
    # Reading reward again must not consume the event or change physics state.
    np.testing.assert_allclose(manager.compute(dt), [0.75, 0, 0])
    np.testing.assert_array_equal(env.contact_quality, before)
    env.step_return_events = [[], [], []]
    np.testing.assert_array_equal(manager.compute(dt), 0)
    # The event owner clears pulses; a retained maximum is not a fresh reward.
    env.step_return_events[1] = [SimpleNamespace(kind="paddle_release")]
    np.testing.assert_allclose(manager.compute(dt), [0, 3, 0])


def _phase_env(velocity, bounced):
    count = len(velocity)
    return SimpleNamespace(
        reference_valid=np.ones(count, dtype=bool),
        # Deliberately unrelated to actual phase: some predictions are past,
        # and others still far in the future.
        reference_time=np.array([0.001, 100.0] * ((count + 1) // 2))[:count],
        physics_substeps=np.full(count, 1000),
        physics_dt=0.00025,
        scene={
            "ball": SimpleNamespace(
                data=SimpleNamespace(root_link_lin_vel_w=np.asarray(velocity, dtype=float))
            )
        },
        return_trackers=[
            SimpleNamespace(own_bounce_time=0.1 if bounce else None, hit_time=None, done=False)
            for bounce in bounced
        ],
    )


def test_reaching_phase_uses_actual_velocity_and_events_not_predicted_apex_time():
    env = _phase_env(
        [
            [-4, 0, -1],
            [-4, 0, 1],
            [-4, 0, 0],
            [-4, 0, -1],
            [4, 0, 1],
            [0, 0, 1],
            [-4, 0, 1],
            [-4, 0, 1],
            [-4, 0, 1],
        ],
        [False, True, True, True, True, False, True, True, True],
    )
    env.return_trackers[6].hit_time = 0.15
    env.return_trackers[7].done = True
    env.reference_valid[8] = False
    expected = [True, True, False, False, False, False, False, False, False]
    np.testing.assert_array_equal(rewards._reaching_mask(env), expected)
    env.reference_time[:] = -100
    np.testing.assert_array_equal(rewards._reaching_mask(env), expected)


def test_rail_position_and_velocity_share_projected_nominal_reference():
    env = _phase_env([[-4, 0, 1]] * 3, [True] * 3)
    env.reference_position = np.array([[0, 0.6, 1]] * 3, dtype=float)
    env.nominal_paddle_y_offset = 0.2
    env.reference_rail_position = np.array([0.4, 0.4, 0.4])
    env.scene["robot"] = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=np.array([[0.4], [0.3], [-0.5]]),
            joint_vel=np.array([[0.0], [0.4], [1.0]]),
        )
    )
    np.testing.assert_allclose(
        rewards.reaching_rail(env), np.exp(-np.array([0.05, 0.1, 0.9]) / 0.25)
    )
    # Desired rail speeds are [0, .4, 1] after the 1 m/s shaping cap.
    np.testing.assert_allclose(rewards.rail_velocity(env), np.exp(-0.1 / 1.2**2))
    # A cached nominal reference must not track subsequent actual arm motion.
    env.scene["robot"].data.joint_pos = np.column_stack(
        (env.scene["robot"].data.joint_pos[:, 0], np.full((3, 6), 0.8))
    )
    np.testing.assert_allclose(
        rewards.reaching_rail(env), np.exp(-np.array([0.05, 0.1, 0.9]) / 0.25)
    )


def _make_training_env(monkeypatch, overrides=()):
    pytest.importorskip("unisim.backend.mujoco.backend")
    monkeypatch.setattr(
        "unilab.tasks.manipulation.table_tennis.pace_training.load_apex_model",
        lambda _path: BallApexMLP(),
    )
    root = Path(__file__).resolve().parents[4]
    with initialize_config_dir(version_base=None, config_dir=str(root / "src/unilab/conf/ppo")):
        config = compose(
            config_name="config",
            overrides=["task=panthera_pace/mujoco", "env.auto_reset=false", *overrides],
        )
    registry.ensure_registries()
    env = registry.make(
        "PantheraPaceReturn",
        num_envs=2,
        sim_backend="mujoco",
        env_cfg_override=BackendAdapter(config, root_dir=root).build_task_env_cfg_override(),
    )
    assert isinstance(env, PaceReturnEnv)
    env.init_state()
    return env


def test_nominal_fk_offset_does_not_follow_actual_home_or_change_live_state(monkeypatch):
    env = _make_training_env(monkeypatch, ["env.actions.arm.nominal=[0.35,0.3,0.3,0.0,0.0,1.5]"])
    try:
        before = env.physics_backend.get_state(("qpos", "qvel", "ctrl"))
        poses, _ = env.physics_backend.evaluate_body_poses(
            JOINT_NAMES, env.nominal_joint_position[None], ["paddle_frame"]
        )
        for key, value in before.items():
            np.testing.assert_array_equal(env.physics_backend.get_state((key,))[key], value)
        expected_offset = poses[0, 0, 1] - env.nominal_joint_position[0]
        assert abs(expected_offset) > 0.01
        assert env.nominal_paddle_y_offset == pytest.approx(expected_offset)
        actual_paddle = env.physics_backend.get_body_pos_w(env.paddle_body_ids)[:, 0, 1]
        assert not np.allclose(actual_paddle, expected_offset)
        expected_rail = np.clip(
            env.reference_position[:, 1] - expected_offset, *env.rail_reference_limits
        )
        np.testing.assert_allclose(env.reference_rail_position, expected_rail)
        env.reset(np.array([0]))
        assert env.nominal_paddle_y_offset == pytest.approx(expected_offset)
        monkeypatch.setattr(
            env.reference_backend,
            "predict",
            lambda _position, _velocity: SimpleNamespace(
                apex_position=np.array([[0, 2, 1], [0, -2, 1]], dtype=float),
                apex_time=np.ones(2),
                valid=np.ones(2, dtype=bool),
                reason=[None, None],
            ),
        )
        env.reset()
        np.testing.assert_allclose(env.reference_rail_position, env.rail_reference_limits[[1, 0]])
    finally:
        env.close()


@pytest.mark.parametrize("case", ["before_bounce", "rim"])
def test_actual_unqualified_contact_never_accumulates_quality_or_emits_release(monkeypatch, case):
    env = _make_training_env(monkeypatch)
    try:
        backend = env.physics_backend
        centre = backend.get_body_pos_w(env.paddle_body_ids)[0, 0]
        w, x, y, z = backend.get_body_quat_w(env.paddle_body_ids)[0, 0]
        if case == "rim":
            direction = np.array(
                [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
            )
            distance = 0.12
            env.return_trackers[0].own_bounce_time = 0.0
        else:
            direction = np.array(
                [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
            )
            distance = 0.065
        physics = backend.get_state(("qpos", "qvel"))
        layout = backend.get_root_state_layout("ball")
        physics["qpos"][0, list(layout.qpos_indices[:3])] = centre + distance * direction
        physics["qvel"][0, list(layout.qvel_indices[:3])] = -2 * direction
        backend.set_state(np.array([0]), physics["qpos"][:1], physics["qvel"][:1])
        samples = []
        for _ in range(3):
            env.step(np.zeros((2, 7), dtype=np.float32))
            samples.extend(env.step_contact_samples[0])
            assert rewards.paddle_contact_quality(env)[0] == 0
            assert not any(item.kind == "paddle_release" for item in env.step_return_events[0])
            if env.return_trackers[0].done:
                break
        assert env.contact_quality[0] == 0
        assert env.return_trackers[0].done
        if case == "before_bounce":
            assert env.return_trackers[0].failure_reason == "paddle_before_own_bounce"
            assert any("paddle" in sample["contacts"] for sample in samples)
        else:
            assert env.return_trackers[0].failure_reason == "robot_contact"
            assert any(
                sample["paddle_alignment"]
                and max(sample["paddle_alignment"]) < env.pace_cfg.paddle_face_alignment
                for sample in samples
            )
    finally:
        env.close()


def test_real_contact_keeps_maximum_across_control_steps_and_partial_reset(monkeypatch):
    env = _make_training_env(monkeypatch)
    try:
        backend = env.physics_backend
        centre = backend.get_body_pos_w(env.paddle_body_ids)[0, 0]
        quaternion = backend.get_body_quat_w(env.paddle_body_ids)[0, 0]
        w, x, y, z = quaternion
        normal = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        physics = backend.get_state(("qpos", "qvel"))
        layout = backend.get_root_state_layout("ball")
        physics["qpos"][0, list(layout.qpos_indices[:3])] = centre + 0.065 * normal
        physics["qvel"][0, list(layout.qvel_indices[:3])] = -2 * normal
        backend.set_state(np.array([0]), physics["qpos"][:1], physics["qvel"][:1])
        # This controlled contact test preloads the task's own-bounce condition;
        # it tests an actual MuJoCo face collision, not a full incoming serve.
        env.return_trackers[0].own_bounce_time = 0.0
        contact_steps = 0
        pending_quality = []
        released_quality = None
        for _ in range(6):
            env.step(np.zeros((2, 7), dtype=np.float32))
            if any("paddle" in item["contacts"] for item in env.step_contact_samples[0]):
                contact_steps += 1
            tracker = env.return_trackers[0]
            if tracker.hit_time is not None and tracker.outgoing_state is None:
                pending_quality.append(env.contact_quality[0])
            pulse = any(item.kind == "paddle_release" for item in env.step_return_events[0])
            if pulse:
                assert released_quality is None
                released_quality = env.contact_quality[0]
                np.testing.assert_allclose(
                    rewards.paddle_contact_quality(env)[0] * env.step_dt, 3 * released_quality
                )
            else:
                assert rewards.paddle_contact_quality(env)[0] == 0
        assert contact_steps >= 2
        assert pending_quality and all(value > 0 for value in pending_quality)
        assert np.all(np.diff(pending_quality) >= 0)
        assert released_quality is not None and 0 < released_quality <= 1
        assert env.contact_quality[0] >= max(pending_quality)
        assert env.contact_quality[1] == 0
        # Resetting another ball cannot clear the retained first-contact score.
        env.reset(np.array([1]))
        assert env.contact_quality[0] == released_quality
        env.reset(np.array([0]))
        np.testing.assert_array_equal(env.contact_quality, 0)
    finally:
        env.close()
