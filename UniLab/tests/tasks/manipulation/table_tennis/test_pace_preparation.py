"""Sensor-history-only preparation memory, with no physics backend."""

from types import SimpleNamespace

import numpy as np

from unilab.tasks.manipulation.table_tennis.pace_preparation import ObservedPreparationPhase


def test_observed_preparation_requires_order_and_is_interrupted_by_return():
    phase = ObservedPreparationPhase(2)

    def observe(direction, latest):
        x = latest + direction * np.arange(-4, 1) * 0.08
        positions = np.zeros((2, 5, 3), np.float32)
        positions[:, :, 0] = x
        phase.observe(SimpleNamespace(positions=positions, history_ready=np.ones(2, bool)))

    observe(1, -0.8)
    observe(1, -0.7)
    assert not phase.preparation_active.any()  # No previously seen incoming ball.
    observe(-1, -0.8)
    observe(1, -0.7)
    assert not phase.preparation_active.any()
    observe(1, -0.6)
    assert phase.preparation_active.all()
    observe(1, 0.8)
    observe(-1, 0.9)
    assert phase.return_seen.all()
    assert not phase.preparation_active.any()
    phase.reset(np.array([0]))
    assert not phase.preparation_seen[0] and not phase.incoming_seen[0]
    assert phase.return_seen[1]
