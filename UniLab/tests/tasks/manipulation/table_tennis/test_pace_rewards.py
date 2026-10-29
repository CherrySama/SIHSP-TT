"""Reward accounting, graded failure feedback and privileged-state isolation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.managers import RewardManager, RewardTermCfg
from unilab.tasks.manipulation.table_tennis import pace_rewards as rewards
from unilab.tasks.manipulation.table_tennis.return_events import ReturnEpisodeTracker


def _event_env(dt):
    return SimpleNamespace(
        num_envs=2,
        step_dt=dt,
        step_return_events=[
            [SimpleNamespace(kind=kind) for kind in ("paddle_hit", "paddle_release", "success")],
            [],
        ],
        predicted_landing_position=np.array([[1.15, 0, 0.78], [0, 0, 0]]),
        predicted_net_position=np.array([[0, 0, 1.11], [0, 0, 0]]),
        predicted_landing_valid=np.array([True, False]),
        predicted_net_valid=np.array([True, False]),
    )


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04])
def test_event_budgets_are_invariant_to_manager_dt_and_never_repeat_without_pulse(dt):
    env = _event_env(dt)
    manager = RewardManager(
        {
            "hit": RewardTermCfg(
                func=rewards.event_budget, weight=1, params={"event": "paddle_hit", "budget": 3}
            ),
            "landing": RewardTermCfg(func=rewards.predicted_landing, weight=1),
            "net": RewardTermCfg(func=rewards.predicted_net, weight=1),
            "success": RewardTermCfg(
                func=rewards.event_budget, weight=1, params={"event": "success", "budget": 2}
            ),
        },
        env,
    )
    # 3 hit + 1.2*(3-0) landing + 2 net + 2 actual success = 10.6, not 530.
    np.testing.assert_allclose(manager.compute(dt), [10.6, 0], atol=1e-6)
    env.step_return_events = [[], []]
    np.testing.assert_array_equal(manager.compute(dt), 0)


def test_low_net_and_bad_landing_keep_graded_scores_but_actual_success_is_independent():
    env = _event_env(0.02)
    env.predicted_net_position[0, 2] = 0.85
    below = rewards.predicted_net(env)[0]
    env.predicted_net_position[0, 2] = 0.9
    higher = rewards.predicted_net(env)[0]
    assert 0 < below < higher < 2 / env.step_dt
    env.predicted_landing_position[0, 0] = -0.2
    first = rewards.predicted_landing(env)[0]
    env.predicted_landing_position[0, 0] = -0.3
    second = rewards.predicted_landing(env)[0]
    assert first > second > 0
    env.predicted_net_valid[:] = False
    env.predicted_landing_valid[:] = False
    np.testing.assert_array_equal(rewards.predicted_net(env), 0)
    np.testing.assert_array_equal(rewards.predicted_landing(env), 0)
    np.testing.assert_array_equal(rewards.event_budget(env, "success", 2) * env.step_dt, [2, 0])


def test_region_score_keeps_inside_and_uses_euclidean_distance_outside_all_edges():
    points = np.array(
        [
            [0.5, 0.0],
            [1.37, 0.7625],
            [-0.1, 0.0],
            [1.47, 0.0],
            [0.5, 0.8625],
            [0.5, -0.8625],
            [1.43, 0.8425],
        ]
    )
    env = SimpleNamespace(
        step_dt=0.02,
        predicted_landing_position=np.column_stack((points, np.full(len(points), 0.78))),
        predicted_landing_valid=np.ones(len(points), dtype=bool),
        step_return_events=[[SimpleNamespace(kind="paddle_release")] for _ in points],
        return_trackers=[ReturnEpisodeTracker() for _ in points],
    )
    before = env.predicted_landing_position.copy()
    difference = (
        rewards.predicted_landing(env) - rewards.predicted_landing_region(env)
    ) * env.step_dt
    # Last point is 6cm past the end and 8cm past the side: 10cm, not 14cm.
    np.testing.assert_allclose(difference, [0, 0, *([1.2 * (1 - np.exp(-1))] * 5)], atol=1e-12)
    np.testing.assert_array_equal(env.predicted_landing_position, before)
    # Geometry comes from the real event owner, not duplicated reward constants.
    env.return_trackers[0].table_half_width = 0.2
    env.predicted_landing_position[0, 1] = 0.3
    assert (
        rewards.predicted_landing(env)[0] - rewards.predicted_landing_region(env)[0]
    ) * env.step_dt == pytest.approx(1.2 * (1 - np.exp(-1)))


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04])
def test_region_score_keeps_release_pulse_validity_and_event_budget(dt):
    env = _event_env(dt)
    env.return_trackers = [ReturnEpisodeTracker(), ReturnEpisodeTracker()]
    env.predicted_landing_position[0, 1] = 0.8625
    expected = rewards.predicted_landing(env)[0] * dt - 1.2 * (1 - np.exp(-1))
    manager = RewardManager(
        {"landing": RewardTermCfg(func=rewards.predicted_landing_region, weight=1)}, env
    )
    np.testing.assert_allclose(manager.compute(dt), [expected, 0], atol=1e-6)
    env.predicted_landing_valid[:] = False
    np.testing.assert_array_equal(manager.compute(dt), 0)
    env.predicted_landing_valid[:] = True
    env.step_return_events = [[], []]
    np.testing.assert_array_equal(manager.compute(dt), 0)


@pytest.mark.parametrize("outside_scale", [0, -1, np.nan, np.inf])
def test_region_score_rejects_invalid_scales(outside_scale):
    with pytest.raises(ValueError, match="scale"):
        rewards.predicted_landing_region(_event_env(0.02), outside_scale=outside_scale)


def test_net_region_keeps_height_score_inside_and_uses_event_owner_lateral_geometry():
    y = np.array([0, -0.77, 0.77, -0.82, 0.82, -0.97, 0.97, 100.0])
    env = SimpleNamespace(
        step_dt=0.02,
        predicted_net_position=np.column_stack((np.zeros(len(y)), y, np.full(len(y), 1.11))),
        predicted_net_valid=np.ones(len(y), dtype=bool),
        step_return_events=[[SimpleNamespace(kind="paddle_release")] for _ in y],
        return_trackers=[ReturnEpisodeTracker() for _ in y],
    )
    before = env.predicted_net_position.copy()
    original = rewards.predicted_net(env) * env.step_dt
    actual = rewards.predicted_net_region(env) * env.step_dt
    np.testing.assert_array_equal(actual[:3], original[:3])
    assert actual[3] == actual[4] > actual[5] == actual[6] > actual[7]
    assert np.all(original - actual >= 0) and np.all(original - actual <= 2)
    # Width and radius both come from the event owner; no table-width constant.
    env.return_trackers[0].net_half_width = 0.2
    env.return_trackers[0].ball_radius = 0.03
    env.predicted_net_position[0, 1] = 0.18
    assert rewards.predicted_net_region(env)[0] < rewards.predicted_net(env)[0]
    np.testing.assert_array_equal(env.predicted_net_position[1:], before[1:])
    # No net-contact field is required to read the score. Actual brush legality
    # remains the independent event owner's responsibility.
    assert all(not tracker.done and not tracker.success for tracker in env.return_trackers)


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04])
def test_net_region_preserves_event_budget_masks_and_pure_reads(dt):
    env = _event_env(dt)
    env.return_trackers = [ReturnEpisodeTracker(), ReturnEpisodeTracker()]
    env.predicted_net_position[0] = [0, 0.87, 1.11]
    before = env.predicted_net_position.copy()
    manager = RewardManager(
        {"net": RewardTermCfg(func=rewards.predicted_net_region, weight=1)}, env
    )
    expected = 2 * np.exp(-1)
    np.testing.assert_allclose(manager.compute(dt), [expected, 0], atol=1e-6)
    np.testing.assert_allclose(manager.compute(dt), [expected, 0], atol=1e-6)
    np.testing.assert_array_equal(env.predicted_net_position, before)
    env.predicted_net_valid[:] = False
    np.testing.assert_array_equal(manager.compute(dt), 0)
    env.predicted_net_valid[:] = True
    env.step_return_events = [[], []]
    np.testing.assert_array_equal(manager.compute(dt), 0)


@pytest.mark.parametrize("outside_scale", [0, -1, np.nan, np.inf])
def test_net_region_rejects_invalid_scale(outside_scale):
    with pytest.raises(ValueError, match="scale"):
        rewards.predicted_net_region(_event_env(0.02), outside_scale=outside_scale)


def test_reaching_uses_actual_bounce_ascent_phase_and_stops_at_first_hit():
    env = SimpleNamespace(
        reference_valid=np.array([True, True, False, True, True, True]),
        reference_time=np.array([0.08] * 4),
        physics_substeps=np.array([79, 80, 1, 20]),
        physics_dt=0.001,
        scene={
            "ball": SimpleNamespace(
                data=SimpleNamespace(
                    root_link_lin_vel_w=np.array(
                        [[-1, 0, -1], [-1, 0, 1], [-1, 0, 1], [-1, 0, 1], [-1, 0, 0], [-1, 0, -1]]
                    )
                )
            )
        },
        return_trackers=[
            SimpleNamespace(own_bounce_time=None, hit_time=None, done=False),
            SimpleNamespace(own_bounce_time=0.01, hit_time=None, done=False),
            SimpleNamespace(own_bounce_time=0.01, hit_time=None, done=False),
            SimpleNamespace(own_bounce_time=0.01, hit_time=0.02, done=False),
            SimpleNamespace(own_bounce_time=0.01, hit_time=None, done=False),
            SimpleNamespace(own_bounce_time=0.01, hit_time=None, done=False),
        ],
    )
    np.testing.assert_array_equal(
        rewards._reaching_mask(env), [True, True, False, False, False, False]
    )
    # Exact PACE exponent uses distance, not squared distance.
    score = rewards._distance_score(np.array([0.0, 0.1, 0.15, 0.3]), 0.5, 0.15)
    assert score[0] == score[1] == score[2]
    assert score[3] == pytest.approx(np.exp(-1.2))


@pytest.mark.parametrize("std,tolerance", [(0, 0.1), (-1, 0.1), (0.5, -1), (np.nan, 0)])
def test_invalid_reaching_parameters_fail_closed(std, tolerance):
    with pytest.raises(ValueError):
        rewards._distance_score(np.array([0.1]), std, tolerance)
