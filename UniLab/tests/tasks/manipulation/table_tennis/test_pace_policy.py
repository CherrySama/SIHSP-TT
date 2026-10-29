"""Conditional issued-command expectation against the actual action processor."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from unilab.tasks.manipulation.table_tennis.pace_actions import (
    PaceArmPositionAction,
    PaceRailPositionAction,
)
from unilab.tasks.manipulation.table_tennis.pace_policy import PaceIssuedPositionReadout


def _terms(target, size):
    # Isolate the real processor from binding/physics, already tested separately.
    terms = []
    for cls, count, scale, limit in (
        (PaceRailPositionAction, 1, 0.75, 0.75),
        (PaceArmPositionAction, 6, 0.5, 1.5),
    ):
        term = object.__new__(cls)
        term._nominal = np.zeros(count, dtype=np.float64)
        term._scale = np.full(count, scale)
        term._lower, term._upper = np.full(count, -limit), np.full(count, limit)
        term._raw_action = np.zeros((size, count))
        term._desired_target = np.zeros((size, count))
        term._target = np.full((size, count), target if count == 6 else 0.0)
        if count == 6:
            term._max_target_step = 0.08
        terms.append(term)
    return terms


@pytest.mark.parametrize("target", [-1.5, 0.0, 1.5])
def test_issued_expectation_matches_native_processor_monte_carlo(target):
    rail, arm = _terms(target, 1)
    readout = PaceIssuedPositionReadout.from_action_terms(rail, arm)
    mean = torch.tensor([[0.4, -0.6, 0.4, 1.3, -1.2, 0.1, 0.7]], dtype=torch.float64)
    std = torch.full((7,), 0.304, dtype=torch.float64)
    memory = torch.as_tensor(arm.target.copy())
    before = [x.clone() for x in (mean, std, memory)]
    raw = readout(mean, std, memory).numpy()
    rail.process_actions(raw[:, :1])
    arm.process_actions(raw[:, 1:])
    prediction = np.concatenate((rail.target, arm.target), axis=1)[0]
    rng = np.random.default_rng(73321)
    draws = rng.normal(mean.numpy(), std.numpy(), size=(200000, 7))
    rail_mc, arm_mc = _terms(target, len(draws))
    rail_mc.process_actions(draws[:, :1])
    arm_mc.process_actions(draws[:, 1:])
    realized = np.concatenate((rail_mc.target, arm_mc.target), axis=1)
    error = abs(realized.mean(axis=0) - prediction)
    tolerance = 6 * realized.std(axis=0) / np.sqrt(len(draws)) + 1e-5
    assert np.all(error < tolerance)
    for value, old in zip((mean, std, memory), before, strict=True):
        torch.testing.assert_close(value, old, rtol=0, atol=0)


def test_readout_state_contains_command_step_and_roundtrips():
    rail, arm = _terms(0.0, 2)
    first = PaceIssuedPositionReadout.from_action_terms(rail, arm)
    second = PaceIssuedPositionReadout(
        np.zeros(7), np.ones(7), -np.ones(7) * 2, np.ones(7) * 2, 0.01
    )
    second.load_state_dict(first.state_dict())
    mean = torch.zeros((2, 7), dtype=torch.float32)
    std = torch.full((7,), 0.3)
    target = torch.zeros((2, 6))
    torch.testing.assert_close(first(mean, std, target), second(mean, std, target), rtol=0, atol=0)
    assert first(mean, std, target).dtype == mean.dtype
    assert "arm_target_step" in first.state_dict()


@pytest.mark.parametrize("invalid", [0.0, -1.0, float("nan")])
def test_readout_rejects_invalid_gaussian_std(invalid):
    readout = PaceIssuedPositionReadout.from_action_terms(*_terms(0.0, 1))
    with pytest.raises(ValueError, match="Gaussian"):
        readout(torch.zeros((1, 7)), torch.full((7,), invalid), torch.zeros((1, 6)))


def test_readout_rejects_unknown_action_semantics():
    with pytest.raises(TypeError, match="position terms"):
        PaceIssuedPositionReadout.from_action_terms(SimpleNamespace(), SimpleNamespace())


def test_readout_rejects_unbounded_command_memory():
    readout = PaceIssuedPositionReadout.from_action_terms(*_terms(0.0, 1))
    with pytest.raises(ValueError, match="command memory"):
        readout(torch.zeros((1, 7)), torch.ones(7), torch.full((1, 6), 2.0))
