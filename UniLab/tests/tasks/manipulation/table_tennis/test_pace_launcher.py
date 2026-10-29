"""Independent-feed RNG and row isolation for retained checkpoint metadata."""

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.managers import ManagerTermBaseCfg
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    launch_random_ball,
    load_pace_short_feed,
)
from unilab.tasks.manipulation.table_tennis.pace_training import PaceBallLauncher


def _env():
    class Scene(dict):
        env_origins = np.zeros((3, 3))

    default = np.zeros((3, 13))
    default[:, 3] = 1
    live = np.full_like(default, 99)

    def write(states, env_ids):
        live[env_ids] = states

    return SimpleNamespace(
        num_envs=3,
        rng=np.random.default_rng(19),
        live=live,
        scene=Scene(
            ball=SimpleNamespace(
                data=SimpleNamespace(default_root_state=default), write_root_state_to_sim=write
            )
        ),
    )


@pytest.mark.parametrize("params", [{}, {"focus_probability": 0.0}])
def test_retained_feed_matches_direct_sampler_without_extra_rng_draw(params):
    trial, control = _env(), _env()
    cfg = load_pace_short_feed()[0]
    term = PaceBallLauncher(ManagerTermBaseCfg(func=PaceBallLauncher, params=params), trial)
    ids = np.array([2, 0], dtype=np.int32)
    term(trial, ids, **params)
    launch_random_ball(control, ids, cfg, SceneEntityCfg("ball"))
    np.testing.assert_array_equal(trial.live, control.live)
    np.testing.assert_array_equal(trial.live[1], 99)
    assert trial.rng.bit_generator.state == control.rng.bit_generator.state


@pytest.mark.parametrize("probability", [-1, 0.5, 1, np.nan, np.inf, True, "0"])
def test_removed_focus_mode_is_rejected_before_sampling(probability):
    env = _env()
    before = env.rng.bit_generator.state
    with pytest.raises(ValueError, match="focus_probability=0"):
        PaceBallLauncher(
            ManagerTermBaseCfg(func=PaceBallLauncher, params={"focus_probability": probability}),
            env,
        )
    assert env.rng.bit_generator.state == before
