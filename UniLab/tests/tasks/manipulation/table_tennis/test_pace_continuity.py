"""Native launch boundary must preserve robot and software command history."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_continuity import (
    ContinuousFeedEnv,
)


def test_native_ball_launch_keeps_robot_state_and_safety(monkeypatch):
    pytest.importorskip("unisim.backend.mujoco.backend")
    from unilab.tasks.manipulation.table_tennis import pace_training

    monkeypatch.setattr(pace_training, "load_apex_model", lambda _: BallApexMLP())
    monkeypatch.setattr(pace_training, "PaceReturnEnv", ContinuousFeedEnv)
    root = Path(__file__).resolve().parents[4]
    with initialize_config_dir(version_base=None, config_dir=str(root / "src/unilab/conf/ppo")):
        config = compose(config_name="config", overrides=["task=panthera_pace/forehand_short_tn24"])
    registry.ensure_registries()
    env = registry.make(
        "PantheraPaceReturn",
        num_envs=1,
        sim_backend="mujoco",
        env_cfg_override=BackendAdapter(config, root_dir=root).build_task_env_cfg_override(),
    )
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
