"""Independent accounting cases for the training-only substep accumulator."""

from __future__ import annotations

import numpy as np
import pytest

from unilab.tasks.manipulation.table_tennis.pace_feedback import PaceRobotFeedback


def _feedback(*, limits=None, dt=0.01):
    if limits is None:
        limits = np.asarray([[-0.75, 0.75], *([[-2.0, 2.0]] * 6)])
    return PaceRobotFeedback(2, dt, limits)


def _sample(feedback, *, position=None, velocity=None, effort=None, force=None, active=None):
    shape = (2, 7)
    return {
        "position": np.zeros(shape) if position is None else position,
        "velocity": np.zeros(shape) if velocity is None else velocity,
        "effort": np.zeros(shape) if effort is None else effort,
        "forbidden_force": (
            np.zeros((*feedback.contact_seen.shape, 3)) if force is None else force
        ),
        "active": np.ones(2, dtype=np.bool_) if active is None else active,
    }


def test_power_uses_per_sample_vector_norm_before_mean_without_sign_cancellation():
    feedback = _feedback()
    velocity = np.ones((2, 7))
    feedback.reset(np.arange(2), velocity)
    effort = np.zeros((2, 7))
    effort[0, 0] = 10
    effort[1, :2] = [6, 8]
    feedback.observe(**_sample(feedback, velocity=velocity, effort=effort))
    feedback.observe(**_sample(feedback, velocity=velocity, effort=-effort))

    # Opposing work does not cancel; a 6/8 W vector has norm 10, not sum 14.
    np.testing.assert_allclose(feedback.mean(feedback.power_sum), [10, 10])
    np.testing.assert_array_equal(feedback.acceleration_sum, 0)
    np.testing.assert_array_equal(feedback.effort, -effort)


def test_transient_power_is_preserved_and_next_window_starts_empty():
    feedback = _feedback()
    velocity = np.ones((2, 7))
    feedback.reset(np.arange(2), velocity)
    effort = np.zeros((2, 7))
    effort[:, 0] = 12
    feedback.observe(**_sample(feedback, velocity=velocity, effort=effort))
    for _ in range(3):
        feedback.observe(**_sample(feedback, velocity=velocity))
    np.testing.assert_allclose(feedback.mean(feedback.power_sum), [3, 3])
    np.testing.assert_array_equal(feedback.effort, 0)

    feedback.begin_step()
    np.testing.assert_array_equal(feedback.sample_count, 0)
    np.testing.assert_array_equal(feedback.mean(feedback.power_sum), 0)
    np.testing.assert_array_equal(feedback.previous_velocity, velocity)


def test_zero_velocity_has_zero_power_even_with_nonzero_effort():
    feedback = _feedback()
    feedback.observe(**_sample(feedback, effort=np.full((2, 7), 36.0)))
    np.testing.assert_array_equal(feedback.mean(feedback.power_sum), 0)


def test_acceleration_is_squared_before_mean_and_continues_across_action_windows():
    feedback = _feedback(dt=0.01)
    # The numerical scales are 0.75 m for rail and 0.5 rad for each arm joint.
    # Each axis changes by twice its reference scale per second squared.
    ramp_velocity = np.tile([0.015, *([0.01] * 6)], (2, 1))
    feedback.observe(**_sample(feedback, velocity=ramp_velocity))
    feedback.observe(**_sample(feedback))
    np.testing.assert_allclose(feedback.mean(feedback.acceleration_sum), [28, 28])

    feedback.begin_step()
    feedback.observe(**_sample(feedback, velocity=ramp_velocity))
    np.testing.assert_allclose(feedback.mean(feedback.acceleration_sum), [28, 28])
    feedback.begin_step()
    feedback.observe(**_sample(feedback, velocity=ramp_velocity))
    np.testing.assert_array_equal(feedback.acceleration_sum, 0)


def test_partial_reset_seeds_committed_velocity_and_preserves_other_environment():
    feedback = _feedback()
    force = np.zeros((*feedback.contact_seen.shape, 3))
    force[:, 1, 2] = 2
    feedback.observe(
        **_sample(
            feedback,
            velocity=np.ones((2, 7)),
            effort=np.full((2, 7), 3.0),
            force=force,
        )
    )
    fields = (
        "previous_velocity",
        "effort",
        "sample_count",
        "power_sum",
        "acceleration_sum",
        "limit_sum",
        "contact_seen",
        "safety_latched",
        "new_safety_failure",
    )
    other = {name: getattr(feedback, name)[1].copy() for name in fields}
    reset_velocity = np.full((1, 7), -7.0)
    feedback.reset(np.asarray([0]), reset_velocity)

    np.testing.assert_array_equal(feedback.previous_velocity[0], reset_velocity[0])
    for name in fields:
        np.testing.assert_array_equal(getattr(feedback, name)[1], other[name])
        if name != "previous_velocity":
            np.testing.assert_array_equal(getattr(feedback, name)[0], 0)
    feedback.observe(
        **_sample(
            feedback,
            velocity=np.tile(reset_velocity, (2, 1)),
            active=np.asarray([True, False]),
        )
    )
    assert feedback.sample_count[0] == 1
    assert feedback.acceleration_sum[0] == 0
    for name in fields:
        np.testing.assert_array_equal(getattr(feedback, name)[1], other[name])


@pytest.mark.parametrize("asymmetric", [False, True])
def test_soft_limits_use_range_midpoint_and_have_zero_cost_inside_and_on_boundary(asymmetric):
    limits = np.asarray([[-0.75, 0.75], *([[-2.0, 2.0]] * 6)])
    if asymmetric:
        limits[0] = [-0.25, 1.25]
        limits[1:] = [0.0, 4.0]
    feedback = _feedback(limits=limits)
    midpoint = limits.mean(axis=1)
    np.testing.assert_allclose(feedback.soft_lower, midpoint - [0.675, *([1.8] * 6)])
    np.testing.assert_allclose(feedback.soft_upper, midpoint + [0.675, *([1.8] * 6)])

    for positions in (
        np.tile(midpoint, (2, 1)),
        np.stack((feedback.soft_lower, feedback.soft_upper)),
    ):
        feedback.observe(**_sample(feedback, position=positions))
    np.testing.assert_array_equal(feedback.mean(feedback.limit_sum), 0)


def test_same_fractional_rail_and_arm_soft_limit_excess_has_same_cost_and_is_monotonic():
    feedback = _feedback()
    positions = np.zeros((2, 7))
    positions[0, 0] = feedback.soft_upper[0] + 0.0375  # 5% of 0.75 m.
    positions[1, 1] = feedback.soft_lower[1] - 0.1  # 5% of 2 rad.
    feedback.observe(**_sample(feedback, position=positions))
    np.testing.assert_allclose(feedback.mean(feedback.limit_sum), [0.05, 0.05])

    feedback.begin_step()
    positions[0, 0] += 0.0375
    positions[1, 1] -= 0.1
    feedback.observe(**_sample(feedback, position=positions))
    np.testing.assert_allclose(feedback.mean(feedback.limit_sum), [0.1, 0.1])


def test_body_contacts_are_deduplicated_and_safety_pulse_occurs_once_until_reset():
    feedback = _feedback()
    force = np.zeros((*feedback.contact_seen.shape, 3))
    force[0, 1] = [0.8, 0.8, 0]  # Vector norm exceeds 1 N.
    force[0, 2, 2] = 1  # Exactly 1 N does not pass the strict threshold.
    for _ in range(3):
        feedback.observe(**_sample(feedback, force=force))
    feedback.observe(**_sample(feedback))
    np.testing.assert_array_equal(feedback.contact_seen.sum(axis=1), [1, 0])
    np.testing.assert_array_equal(feedback.new_safety_failure, [True, False])
    force[0, 2, 2] = 2
    feedback.observe(**_sample(feedback, force=force))
    np.testing.assert_array_equal(feedback.contact_seen.sum(axis=1), [2, 0])

    feedback.begin_step()
    feedback.observe(**_sample(feedback, force=force))
    np.testing.assert_array_equal(feedback.contact_seen.sum(axis=1), [2, 0])
    np.testing.assert_array_equal(feedback.new_safety_failure, False)
    np.testing.assert_array_equal(feedback.safety_latched, [True, False])

    feedback.reset(np.asarray([0]), np.zeros((1, 7)))
    feedback.observe(**_sample(feedback, force=force))
    np.testing.assert_array_equal(feedback.new_safety_failure, [True, False])


@pytest.mark.parametrize("field", ["position", "velocity", "effort", "forbidden_force"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_feedback_fails_before_mutating_accumulated_state(field, invalid):
    feedback = _feedback()
    sample = _sample(feedback)
    sample[field].flat[0] = invalid
    with pytest.raises(ValueError, match="finite"):
        feedback.observe(**sample)
    np.testing.assert_array_equal(feedback.sample_count, 0)
    np.testing.assert_array_equal(feedback.previous_velocity, 0)
    np.testing.assert_array_equal(feedback.effort, 0)
    np.testing.assert_array_equal(feedback.power_sum, 0)
    np.testing.assert_array_equal(feedback.acceleration_sum, 0)
    np.testing.assert_array_equal(feedback.limit_sum, 0)
    assert not feedback.contact_seen.any()
    assert not feedback.safety_latched.any()


@pytest.mark.parametrize("dt", [0, -0.01, np.nan, np.inf])
def test_invalid_physics_period_fails_closed(dt):
    with pytest.raises(ValueError, match="positive"):
        _feedback(dt=dt)


@pytest.mark.parametrize("case", ["wrong_shape", "nonfinite", "reversed", "zero_width"])
def test_invalid_hard_ranges_fail_closed(case):
    limits = np.tile([-2.0, 2.0], (7, 1))
    if case == "wrong_shape":
        limits = limits[:6]
    elif case == "nonfinite":
        limits[1, 1] = np.inf
    elif case == "reversed":
        limits[1] = [2.0, -2.0]
    else:
        limits[1] = [2.0, 2.0]
    with pytest.raises(ValueError, match="finite joint ranges|positive"):
        _feedback(limits=limits)
