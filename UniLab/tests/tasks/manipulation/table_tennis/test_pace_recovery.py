"""Recovery shaping never drives actions or competes with a fresh feed."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_recovery import (
    RecoveryFeedEnv,
    release_speed_cost,
    soft_ready,
)


def test_release_speed_budget_and_gate():
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_vel=np.ones((2, 7))))},
        return_trackers=[SimpleNamespace(outgoing_state=None), SimpleNamespace(outgoing_state=1)],
        speed_cost_used=np.zeros(2),
        step_dt=0.02,
    )
    budget = np.zeros(2)
    for _ in range(60):
        budget += release_speed_cost(env) * env.step_dt
    np.testing.assert_allclose(budget, [0, -0.5])
    env.return_trackers[1].outgoing_state = None
    env.speed_cost_used[:] = 0
    np.testing.assert_array_equal(release_speed_cost(env), 0)


def test_incoming_attention_restores_from_observed_trend_and_keeps_commands():
    from unilab.tasks.manipulation.table_tennis.pace_attention import incoming_attention

    actor = np.ones((3, 64), dtype=np.float32)
    actor[:, 61] = [-4, 3, -3]
    critic = np.ones((3, 89), dtype=np.float32)
    output = incoming_attention({"obs": actor, "critic": critic})
    np.testing.assert_array_equal(output["obs"][[0, 2]], actor[[0, 2]])
    np.testing.assert_array_equal(output["obs"][1, :21], actor[1, :21])
    np.testing.assert_array_equal(output["obs"][1, 43:61], actor[1, 43:61])
    np.testing.assert_array_equal(output["obs"][1, 21:41], 0)
    np.testing.assert_array_equal(output["critic"][:, :64], output["obs"])
    np.testing.assert_array_equal(actor[:, 40], 1)


def test_consistent_window_rejects_mixed_direction_despite_negative_mean():
    from unilab.tasks.manipulation.table_tennis.pace_attention import incoming_attention

    actor = np.ones((2, 64), dtype=np.float32)
    positions = actor[:, 21:36].reshape(2, 5, 3)
    positions[0, :, 0] = [1.0, 1.02, 0.95, 0.85, 0.75]
    positions[1, :, 0] = [1.1, 1.0, 0.9, 0.8, 0.7]
    actor[:, 61] = -4
    output = incoming_attention({"obs": actor, "critic": np.ones((2, 89))}, consistent_window=True)
    np.testing.assert_array_equal(output["obs"][0, 21:41], 0)
    np.testing.assert_array_equal(output["obs"][1], actor[1])


def test_ready_gate_and_axis_units():
    q = np.zeros((4, 7))
    q[2, 0] = 0.75
    q[3, 1] = 0.5
    env = SimpleNamespace(
        training_cfg=SimpleNamespace(
            actions={"rail": SimpleNamespace(scale=0.75), "arm": SimpleNamespace(scale=0.5)}
        ),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos=q))},
        nominal_joint_position=np.zeros(7),
        return_trackers=[
            SimpleNamespace(outgoing_state=release)
            for release in (None, object(), object(), object())
        ],
    )
    before = q.copy()
    score = soft_ready(env)
    np.testing.assert_allclose(score, [0, 1, np.exp(-1 / 7), np.exp(-1 / 7)])
    np.testing.assert_array_equal(q, before)
    env.return_trackers[1].outgoing_state = None
    assert soft_ready(env)[1] == 0


def test_group_accounting_and_clock_survive_feed(monkeypatch):
    pytest.importorskip("unisim.backend.mujoco.backend")
    from unilab.tasks.manipulation.table_tennis import pace_training

    monkeypatch.setattr(pace_training, "load_apex_model", lambda _: BallApexMLP())
    monkeypatch.setattr(pace_training, "PaceReturnEnv", RecoveryFeedEnv)
    root = Path(__file__).resolve().parents[4]
    with initialize_config_dir(version_base=None, config_dir=str(root / "src/unilab/conf/ppo")):
        config = compose(config_name="config", overrides=["task=panthera_pace/forehand_short_tn24"])
    registry.ensure_registries()
    overrides = BackendAdapter(config, root_dir=root).build_task_env_cfg_override()
    overrides["max_episode_seconds"] = 10.0
    env = registry.make(
        "PantheraPaceReturn", num_envs=1, sim_backend="mujoco", env_cfg_override=overrides
    )
    try:
        env.init_state()
        env.step(np.zeros((1, 7), dtype=np.float32))
        env.episode_length_buf[:] = 100
        env.reset_buf[:] = False
        env.reward_contributions[:] = 7
        env.advance_feed()
        assert env.ball_number[0] == 1
        assert all(env.continuity_checks[-1]["equal"])
        np.testing.assert_array_equal(env.reward_contributions, 7)
        assert env.pace_observations()["critic"][0, 54] == 8
        assert soft_ready(env)[0] == 0
        env.reset()
        assert env.ball_number[0] == 0
        assert not env.ball_records[0]
        np.testing.assert_array_equal(env.reward_contributions, 0)
        env.state.info["steps"][:] = 499
        terminal = env.step(np.zeros((1, 7), dtype=np.float32))
        assert terminal.terminated[0]
        assert terminal.info["log"]["continuity/balls_issued"] == 1
        stats = env.drain_rollout_statistics()
        assert stats["environment_steps"] == 2
        assert len(stats["completed_groups"]) == 1
        assert len(stats["completed_groups"][0]["records"]) == 1
        assert all(np.isfinite(v) for v in stats["reward_budgets"].values())
        assert env.drain_rollout_statistics()["environment_steps"] == 0
        assert env.ball_number[0] == 0
        assert not env.ball_records[0]
    finally:
        env.close()
