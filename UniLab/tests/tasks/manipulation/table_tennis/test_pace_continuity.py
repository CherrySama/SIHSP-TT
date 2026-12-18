"""Native launch boundary and continuous 100%-return rally tests."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_continuity import (
    ContinuousFeedEnv,
    ContinuousRallyEnv,
)
from unilab.tasks.manipulation.table_tennis.return_events import ReturnEvent


def _make_env(monkeypatch, task_override: str, env_cls=None):
    pytest.importorskip("unisim.backend.mujoco.backend")
    from unilab.tasks.manipulation.table_tennis import pace_training

    monkeypatch.setattr(pace_training, "load_apex_model", lambda _: BallApexMLP())
    if env_cls is not None:
        monkeypatch.setattr(pace_training, "PaceReturnEnv", env_cls)
    root = Path(__file__).resolve().parents[4]
    with initialize_config_dir(version_base=None, config_dir=str(root / "src/unilab/conf/ppo")):
        config = compose(config_name="config", overrides=[f"task={task_override}"])
    registry.ensure_registries()
    return registry.make(
        "PantheraPaceReturn",
        num_envs=1,
        sim_backend="mujoco",
        env_cfg_override=BackendAdapter(config, root_dir=root).build_task_env_cfg_override(),
    )


def test_native_ball_launch_keeps_robot_state_and_safety(monkeypatch):
    env = _make_env(monkeypatch, "panthera_pace/forehand_short_tn24", ContinuousFeedEnv)
    try:
        env.init_state()
        env.step(np.full((1, 7), 0.25, dtype=np.float32))
        env.episode_length_buf[:] = 100
        env.reset_buf[:] = False
        env.robot_feedback.safety_latched[:] = True
        previous_velocity = env.robot_feedback.previous_velocity.copy()
        old_ball = env.scene["ball"].data.root_link_pos_w.copy()
        env.advance_feed()
        assert env.ball_number[0] == 1
        assert all(env.continuity_checks[-1]["equal"])
        np.testing.assert_array_equal(env.robot_feedback.previous_velocity, previous_velocity)
        assert env.robot_feedback.safety_latched.all()
        assert not np.array_equal(env.scene["ball"].data.root_link_pos_w, old_ball)
        assert env.sensor.snapshot(np.zeros(1)).timestamps_s[0, -1] == 0
    finally:
        env.close()


@pytest.mark.parametrize(
    "exit_position",
    [
        np.array([[1.36, 0.10, 1.05]], dtype=np.float32),  # strike-plane arrival
        np.array([[0.90, 0.78, 0.96]], dtype=np.float32),  # sideline exit
    ],
)
def test_continuous_rally_continues_with_pace_short_baseline(monkeypatch, exit_position):
    env = _make_env(monkeypatch, "panthera_pace/continuous_short_tn24")
    try:
        assert isinstance(env, ContinuousRallyEnv)
        assert env.ball_limit == 10
        obs, _ = env.reset()
        assert obs["obs"].shape == (1, 64)
        assert obs["critic"].shape == (1, 89)
        env.step(np.zeros((1, 7), dtype=np.float32))
        q_before = env.scene["robot"].data.joint_pos.copy()

        tracker = env.return_trackers[0]
        tracker.done = True
        tracker.success = True
        tracker.events.append(ReturnEvent("success", 0.5, (0.85, 0.0, 0.78), (4.0, 0.0, -2.0)))
        with env._reset_state.scoped(np.array([0])):
            states = env.scene["ball"].data.default_root_state[[0]].copy()
            states[0, :3] = exit_position[0]
            states[0, 7:10] = [0.0, 0.0, 0.0]
            env.scene["ball"].write_root_state_to_sim(states, env_ids=np.array([0]))
            env.scene["robot"].write_joint_state_to_sim(
                q_before, env.scene["robot"].data.joint_vel.copy(), env_ids=np.array([0])
            )
        env.scene._invalidate_state_reads()

        state = env.step(np.zeros((1, 7), dtype=np.float32))
        assert not state.terminated[0] and not state.truncated[0]
        assert env.ball_number[0] == 1
        assert len(env.ball_records[0]) == 1
        assert env.ball_records[0][0]["success"] is True
        assert all(env.continuity_checks[-1]["equal"])
        launched_pos = np.asarray(env.launches[0]["position"], dtype=np.float32)
        launched_vel = np.asarray(env.launches[0]["velocity"], dtype=np.float32)
        expected_arrival = np.asarray(exit_position[0], dtype=np.float32)
        # In-place zero-teleport return: x and y remain at the arrival point (z drops slightly under gravity during the 20 ms tick).
        assert np.isclose(launched_pos[0], expected_arrival[0], atol=0.02)
        assert np.isclose(launched_pos[1], expected_arrival[1], atol=0.02)
        assert np.isclose(launched_pos[2], expected_arrival[2], atol=0.05)
        assert launched_vel[0] < -3.0
        assert env.reference_valid[0]
    finally:
        env.close()


def test_continuous_rally_completes_at_ten_and_terminates_on_handle_failure(monkeypatch):
    env = _make_env(monkeypatch, "panthera_pace/continuous_short_tn24")
    try:
        env.set_autoreset(False)
        env.reset()
        # Pre-populate 9 legal returns, then complete the 10th.
        env.ball_records[0] = [{"ball": k, "success": True} for k in range(9)]
        env.ball_number[0] = 9
        tracker = env.return_trackers[0]
        tracker.done = True
        tracker.success = True
        state = env.step(np.zeros((1, 7), dtype=np.float32))
        assert state.terminated[0]
        assert state.info["return"]["rally_completed"][0]
        assert state.info["return"]["legal_returns"][0] == 10

        # Reset and verify handle_contact immediately terminates with -2.0 failure budget.
        env.reset()
        tracker = env.return_trackers[0]
        tracker._fail("handle_contact", 0.4, (-1.2, 0.0, 0.9), (-2.0, 0.0, 0.0))
        env.step_return_events[0].append(tracker.events[-1])
        # Verify one-shot event_budget failure term directly and via env.step.
        from unilab.tasks.manipulation.table_tennis import pace_rewards as rewards

        assert rewards.event_budget(env, "failure", 2.0)[0] * env.step_dt == pytest.approx(2.0)
        assert rewards.arm_posture(env, include_rail=True)[0] >= rewards.arm_posture(env)[0]
        assert rewards.arm_posture(
            env, include_rail=True, axis_weights=[2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
        )[0] == pytest.approx(2.0 * rewards.arm_posture(env, include_rail=True)[0])
        with pytest.raises(ValueError, match="axis_weights"):
            rewards.arm_posture(env, include_rail=True, axis_weights=[1.0, 1.0])
        state = env.step(np.zeros((1, 7), dtype=np.float32))
        assert state.terminated[0]
        assert not state.info["return"]["rally_completed"][0]
        assert state.info["return"]["failure_reason"][0] == "handle_contact"
    finally:
        env.close()
