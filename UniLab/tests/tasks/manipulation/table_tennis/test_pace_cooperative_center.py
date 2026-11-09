"""Center curriculum changes aim alone; no physics rollout required."""

import numpy as np
import pytest

from unilab.tasks.manipulation.table_tennis.pace_opponent import PhysicalRallyEnv


def test_original_draw_and_center_profile_preserve_rng_consumption():
    random = object.__new__(PhysicalRallyEnv)
    center = object.__new__(PhysicalRallyEnv)
    oracle = np.random.default_rng(71)
    for env, profile in [(random, "random"), (center, "center")]:
        env.aim_profile = profile
        env.opponent_rng = np.random.default_rng(71)
    for size in [16, None, 3, None]:
        expected = oracle.uniform(-0.5, 0.5, size)
        np.testing.assert_array_equal(random._draw_opponent_aim(size), expected)
        np.testing.assert_array_equal(center._draw_opponent_aim(size), np.zeros_like(expected))
        assert random.opponent_rng.bit_generator.state == center.opponent_rng.bit_generator.state
        assert center.opponent_rng.bit_generator.state == oracle.bit_generator.state


def test_center_requires_explicit_lateral_profile():
    with pytest.raises(ValueError, match="Aim profile"):
        PhysicalRallyEnv(None, None, 1, None, aim_profile="center")
