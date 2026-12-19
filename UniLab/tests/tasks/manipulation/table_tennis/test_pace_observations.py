"""Sensor-clock and information-boundary tests, independent of a new PPO env."""

import numpy as np
import pytest
import torch

from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_observations import (
    PaceBallObservationState,
    build_pace_observations,
    history_linear_slope,
)


class RecordingPredictor(BallApexMLP):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, positions):
        assert not torch.is_grad_enabled()
        self.inputs.append(positions.clone())
        return positions[:, -1] + 2


def test_history_slope_matches_time_centred_quadratic_derivative_and_gates_padding():
    times = np.arange(5, dtype=np.float32) * 0.02
    velocity = np.array([[-5.4, -0.28, 1.7]], dtype=np.float32)
    acceleration = np.array([[0.7, 0.1, -9.81]], dtype=np.float32)
    positions = 2 + times[None, :, None] * velocity[:, None, :]
    positions += 0.5 * times[None, :, None] ** 2 * acceleration[:, None, :]
    np.testing.assert_allclose(
        history_linear_slope(positions, np.array([True])),
        velocity + 0.04 * acceleration,
        atol=3e-6,
    )
    np.testing.assert_array_equal(history_linear_slope(positions, np.array([False])), 0)
    # A bounce is treated as data, without a truth-based gate or reset.
    positions[0, -2:, 2] += [0.04, 0.08]
    fit = np.polyfit(times.astype(float), positions[0].astype(float), 1)[0]
    np.testing.assert_allclose(history_linear_slope(positions, np.array([True]))[0], fit, atol=3e-6)


def _fill(state, steps=5):
    for step in range(steps):
        state.sample(np.full((state.num_envs, 3), step), step * 0.02)


def test_first_prediction_requires_five_real_samples_at_80ms():
    model = RecordingPredictor()
    state = PaceBallObservationState(1, model, noise_std=0)
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    empty = state.snapshot(0)
    assert empty.sample_age_s[0] == -1
    assert empty.prediction_age_s[0] == -1
    for step in range(4):
        state.sample(np.full((1, 3), step + 1), step * 0.02)
        snapshot = state.snapshot(step * 0.02)
        assert snapshot.sample_count[0] == step + 1
        assert not snapshot.history_ready[0]
        assert len(model.inputs) == 0
        np.testing.assert_array_equal(snapshot.positions[0, : 4 - step], 0)
        np.testing.assert_array_equal(snapshot.apex_prediction, 0)
    state.sample(np.full((1, 3), 5), 0.08)
    snapshot = state.snapshot(0.08)
    assert snapshot.history_ready[0]
    np.testing.assert_allclose(snapshot.timestamps_s[0], [0, 0.02, 0.04, 0.06, 0.08])
    np.testing.assert_array_equal(snapshot.apex_prediction, [[7, 7, 7]])
    np.testing.assert_array_equal(model.inputs[0].numpy(), snapshot.positions)


def test_sensor_noise_is_shared_with_mlp_and_reads_do_not_advance_history():
    model = RecordingPredictor()
    state = PaceBallObservationState(2, model, noise_std=0.005, seed=41)
    _fill(state)
    snapshot = state.snapshot(0.08)
    assert not np.array_equal(snapshot.positions[:, -1], np.full((2, 3), 4))
    np.testing.assert_array_equal(model.inputs[0].numpy(), snapshot.positions)
    later = state.snapshot(0.09)
    assert len(model.inputs) == 1
    np.testing.assert_array_equal(later.positions, snapshot.positions)
    np.testing.assert_allclose(later.sample_age_s, 0.01)
    np.testing.assert_allclose(later.prediction_age_s, 0.01)
    state.sample(np.full((2, 3), 5), 0.1)
    next_snapshot = state.snapshot(0.1)
    np.testing.assert_array_equal(snapshot.positions[:, 1:], next_snapshot.positions[:, :-1])
    snapshot.positions[:] = 999
    assert not np.any(state.snapshot(0.1).positions == 999)


def test_real_mlp_inference_keeps_weights_and_normalisation_frozen():
    model = BallApexMLP()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    state = PaceBallObservationState(2, model, seed=92)
    _fill(state)
    snapshot = state.snapshot(0.08)
    with torch.no_grad():
        expected = model(torch.from_numpy(snapshot.positions)).numpy()
    np.testing.assert_array_equal(snapshot.apex_prediction, expected)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_partial_reset_preserves_other_history_predictions_and_noise_stream():
    state = PaceBallObservationState(2, RecordingPredictor(), seed=31)
    control = PaceBallObservationState(2, RecordingPredictor(), seed=31)
    _fill(state)
    _fill(control)
    before = state.snapshot(0.08)
    state.reset(np.array([0]))
    state.sample(np.full((1, 3), -20), 0, env_ids=np.array([0]))
    after = state.snapshot(np.array([0, 0.08]))
    assert after.sample_count[0] == 1 and not after.history_ready[0]
    np.testing.assert_array_equal(after.positions[0, :4], 0)
    np.testing.assert_array_equal(after.apex_prediction[0], 0)
    np.testing.assert_array_equal(after.positions[1], before.positions[1])
    np.testing.assert_array_equal(after.apex_prediction[1], before.apex_prediction[1])
    for current in (state, control):
        current.sample(np.full((1, 3), 5), 0.1, env_ids=np.array([1]))
    np.testing.assert_array_equal(
        state.snapshot(np.array([0, 0.1])).positions[1], control.snapshot(0.1).positions[1]
    )


def test_explicit_reseed_reproduces_noise_but_ordinary_reset_keeps_fresh_noise():
    state = PaceBallObservationState(2, RecordingPredictor(), seed=31)
    state.reseed(99)
    _fill(state)
    first = state.snapshot(0.08)
    state.reset()
    _fill(state)
    assert not np.array_equal(state.snapshot(0.08).positions, first.positions)
    state.reset()
    state.reseed(99)
    _fill(state)
    np.testing.assert_array_equal(state.snapshot(0.08).positions, first.positions)


def test_partial_reseed_preserves_history_and_other_rng_streams():
    state = PaceBallObservationState(3, RecordingPredictor(), seed=31)
    control = PaceBallObservationState(3, RecordingPredictor(), seed=31)
    for current in (state, control):
        _fill(current)
    before = state.snapshot(0.08)
    state.reseed(99, np.array([1]))
    unchanged = state.snapshot(0.08)
    np.testing.assert_array_equal(unchanged.positions, before.positions)
    np.testing.assert_array_equal(unchanged.apex_prediction, before.apex_prediction)
    np.testing.assert_array_equal(unchanged.sample_count, before.sample_count)
    for current in (state, control):
        current.sample(np.full((3, 3), 5), 0.1)
    actual = state.snapshot(0.1)
    reference = control.snapshot(0.1)
    np.testing.assert_array_equal(actual.positions[[0, 2]], reference.positions[[0, 2]])
    assert not np.array_equal(actual.positions[1, -1], reference.positions[1, -1])
    # A subset must use global row 1's child stream, not the first child seed.
    fresh = PaceBallObservationState(3, RecordingPredictor(), seed=99)
    fresh.sample(np.full((1, 3), 5), 0, env_ids=np.array([1]))
    np.testing.assert_array_equal(actual.positions[1, -1], fresh.snapshot(0).positions[1, -1])


@pytest.mark.parametrize("bad_time", [0.0, 0.01, 0.04, np.nan])
def test_duplicate_fast_or_missing_sensor_ticks_fail_closed(bad_time):
    state = PaceBallObservationState(1, RecordingPredictor())
    state.sample(np.zeros((1, 3)), 0)
    with pytest.raises(ValueError):
        state.sample(np.zeros((1, 3)), bad_time)
    assert state.snapshot(0).sample_count[0] == 1


def test_separate_serve_clocks_and_fixed_interval_tolerance():
    state = PaceBallObservationState(2, RecordingPredictor(), noise_std=0)
    state.sample(np.zeros((1, 3)), 0, env_ids=np.array([0]))
    state.sample(np.zeros((2, 3)), np.array([0.02, 0.0]))
    state.sample(np.zeros((2, 3)), np.array([0.04 + 1e-10, 0.02]))
    np.testing.assert_array_equal(state.snapshot(np.array([0.04, 0.02])).sample_count, [3, 2])
    with pytest.raises(ValueError, match="precede"):
        state.snapshot(np.array([0.01, 0.02]))


def test_actor_uses_same_history_and_is_independent_of_privileged_values():
    state = PaceBallObservationState(2, RecordingPredictor())
    _fill(state, steps=8)
    snapshot = state.snapshot(0.14)
    robot = np.arange(14, dtype=np.float32).reshape(2, 7)
    first = build_pace_observations(robot, robot, robot, snapshot, np.zeros((2, 11)))
    second = build_pace_observations(robot, robot, robot, snapshot, np.ones((2, 11)) * 100)
    assert first["obs"].shape == (2, 43)
    assert first["critic"].shape == (2, 54)
    np.testing.assert_array_equal(first["obs"], second["obs"])
    np.testing.assert_array_equal(first["obs"][:, 21:36], snapshot.positions.reshape(2, 15))
    np.testing.assert_array_equal(first["critic"][:, :43], first["obs"])
    assert not np.array_equal(first["critic"], second["critic"])
    # Internal actual count keeps growing; the Actor receives a bounded fraction.
    np.testing.assert_array_equal(snapshot.sample_count, [8, 8])
    np.testing.assert_array_equal(first["obs"][:, 39], 1)


def test_sampling_continues_without_hidden_physical_phase_gates():
    model = RecordingPredictor()
    state = PaceBallObservationState(1, model)
    _fill(state, steps=10)
    assert state.snapshot(0.18).history_ready[0]
    assert len(model.inputs) == 6
    # There is intentionally no contact/apex truth argument. This is readiness,
    # not a claim that the frozen MLP is validated on these later windows.


def test_malformed_positions_and_ids_do_not_modify_observations():
    state = PaceBallObservationState(2, RecordingPredictor())
    with pytest.raises(ValueError, match="positions"):
        state.sample(np.full((2, 3), np.nan), 0)
    with pytest.raises(ValueError, match="env_ids"):
        state.reset(np.array([1, 1]))
    with pytest.raises(ValueError, match="t=0"):
        state.sample(np.zeros((2, 3)), 0.02)
    np.testing.assert_array_equal(state.snapshot(0).sample_count, 0)


def test_vision_delay_and_structured_noise_ring_buffer():
    state = PaceBallObservationState(
        4,
        RecordingPredictor(),
        noise_std=0.0,
        vision_delay_max_steps=2,
        bias_std=0.005,
        ou_std=0.002,
        seed=42,
    )
    state.reset()
    # Force exact delays [0, 1, 2, 2] to verify FIFO readout deterministically.
    state._vision_delay[:] = [0, 1, 2, 2]
    state._bias[:] = 0.0
    state._ou[:] = 0.0
    state.bias_std = 0.0
    state.ou_std = 0.0
    for step in range(4):
        pos = np.full((4, 3), float(step), dtype=np.float32)
        state.sample(pos, step * 0.02)
    snap = state.snapshot(0.06)
    # At step 3, env 0 sees 3, env 1 sees 2, env 2 & 3 see 1.
    np.testing.assert_allclose(snap.positions[:, -1, 0], [3.0, 2.0, 1.0, 1.0])
