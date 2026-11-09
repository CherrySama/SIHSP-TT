"""Sparse diagnostics with synthetic state only; no physics or policy execution."""

from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from unilab.tasks.manipulation.table_tennis.pace_opponent import (
    PhysicalRallyEnv,
    PhysicalRallyTrainingEnv,
)


@dataclass
class Event:
    kind: str
    timestamp: float


def make_env(scale_by_dt=True):
    env = object.__new__(PhysicalRallyTrainingEnv)
    env._num_envs = 2
    env._cfg = SimpleNamespace(scale_rewards_by_dt=scale_by_dt, sim_dt=0.001, ctrl_dt=0.02)
    env.physics_substeps = np.array([20, 40])
    env.release_records = [[], []]
    env.log_group_ids = np.array([3, 8])
    env.step_return_events = [[Event("paddle_release", 0.019)], []]
    env.reward_manager = SimpleNamespace(
        active_terms=["net", "power"],
        get_active_iterable_terms=lambda i: [("net", [10.0 + i]), ("power", [-2.0])],
    )
    env.predicted_net_position = np.array([[0.0, 0.0, 1.1], [0.0, 0.0, 0.8]])
    env.predicted_landing_position = env.predicted_net_position.copy()
    env.predicted_net_valid = np.array([True, False])
    env.predicted_landing_valid = np.array([True, False])
    scale = env.step_dt if scale_by_dt else 1
    env.reward_buf = np.array([8.0, 9.0]) * scale
    env.robot_sample = lambda i: {
        "policy_input_time": 0.02 * i,
        "policy_distribution": {"policy_version": 4},
        "q": [i],
    }
    env.rollout_steps = env.rollout_phase_steps = 0
    env.rollout_rewards = Counter()
    env.rollout_events = Counter()
    env.rollout_groups = []
    return env


@pytest.mark.parametrize("scale_by_dt", [True, False])
def test_release_frame_units_isolation_and_update_drain(scale_by_dt):
    env = make_env(scale_by_dt)
    env._record_releases()
    row = env.release_records[0][0]
    assert env.release_records[1] == []
    assert row["group_id"] == 3 and row["leg"] == 1
    assert sum(row["frame_reward_contributions"].values()) == pytest.approx(env.reward_buf[0])
    assert row["reward_rates"] == {"net": 10.0, "power": -2.0}
    env.drain_rollout_statistics()
    assert len(env.release_records[0]) == 1
    env.step_return_events = [[], [Event("paddle_release", 0.039)]]
    env._record_releases()
    assert len(env.release_records[0]) == len(env.release_records[1]) == 1
    assert env.release_records[1][0]["predicted_net_valid"] is False
    env.predicted_net_position[0, 2] = 99
    assert row["predicted_net_position"][2] == 1.1
    env.step_return_events = [[], []]
    env._record_releases()
    assert len(env.release_records[0]) == len(env.release_records[1]) == 1


def test_failed_hit_and_release_copies_survive_reset(monkeypatch):
    env = make_env()
    env.observed_return_phase = SimpleNamespace(return_seen=np.array([True, True]))
    env.rally_records = [[], []]
    env.opponent_events = [[], []]
    env.current_hit_sample = [{"q": [1.0]}, None]
    env.return_trackers = [SimpleNamespace(events=[], failure_reason="own_bounce_after_hit")] * 2
    env.robot_feedback = SimpleNamespace(safety_latched=np.array([False, False]))
    env.rally_failure_reason = ["", ""]
    env.termination_manager = SimpleNamespace(get_term=lambda _: np.array([False, False]))
    env.episode_length_buf = np.array([1, 1])
    env.reward_contributions = np.zeros((2, 2))
    state = SimpleNamespace(
        info={"log": {"reward/net": 10.5, "reward/power": -2.0}},
        terminated=np.array([True, False]),
        truncated=np.array([False, False]),
    )
    monkeypatch.setattr(PhysicalRallyEnv, "update_state", lambda self, state: state)
    env.update_state(state)
    saved = env.rollout_groups[0]
    env.current_hit_sample[0]["q"][0] = 7
    assert saved["current_hit_sample"]["q"] == [1.0]
    monkeypatch.setattr(PhysicalRallyEnv, "_on_reset_state_committed", lambda self, ids: None)
    env._on_reset_state_committed(np.array([0]))
    assert env.release_records[0] == [] and env.log_group_ids.tolist() == [4, 8]
    assert saved["release_records"][0]["group_id"] == 3
