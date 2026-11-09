"""Frozen plane cues cannot alter the parent prefix or zero-increment actions."""

import hashlib

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from unilab.tasks.manipulation.table_tennis import pace_plane_observations as plane
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP, load_apex_model
from unilab.tasks.manipulation.table_tennis.ball_plane_predictor import KIND, load_plane_predictor
from unilab.tasks.manipulation.table_tennis.pace_phase_policy import ObservedReturnResidualActor


def constant_predictor(histories):
    return torch.tensor([0.2, 1.0, 0.12]).expand(len(histories), 3)


def test_cues_use_frozen_arrival_and_observable_validity_only():
    x = np.zeros((4, 64), dtype=np.float32)
    x[:, 40] = 1
    x[:, 61] = -4
    x[:, 33] = -1.0
    x[:, 50:52] = [0.1, 0.9]
    x[:, 56:58] = [0.2, 0.3]
    x[1, 40] = 0
    x[2, 61] = 1
    x[3, 33] = -1.6
    cues = plane.plane_arrival_cues(x, constant_predictor)
    np.testing.assert_allclose(cues[0], [0.2, 0.152, 0.128, 1], atol=1e-6)
    np.testing.assert_array_equal(cues[1:], 0)
    x[:, 36:39] = 100  # The old highest point must not feed these cues.
    np.testing.assert_array_equal(plane.plane_arrival_cues(x, constant_predictor), cues)
    assert plane.plane_arrival_cues(np.empty((0, 64)), constant_predictor).shape == (0, 4)


def test_original_prefix_critic_tail_and_zero_increment_action_distribution(monkeypatch):
    rng = np.random.default_rng(7)
    obs = rng.normal(size=(3, 65)).astype(np.float32)
    obs[:, 40] = 1
    obs[:, 61] = -4
    obs[:, 33] = -1
    obs[:, -1] = 1
    critic = np.concatenate((obs, rng.normal(size=(3, 25)).astype(np.float32)), axis=1)
    monkeypatch.setattr(plane, "phase_observations", lambda _: {"obs": obs, "critic": critic})
    monkeypatch.setattr(plane, "frozen_plane_predictor", lambda: constant_predictor)
    result = plane.plane_arrival_observations(None)
    np.testing.assert_array_equal(result["obs"][:, :64], obs[:, :64])
    np.testing.assert_array_equal(result["critic"][:, 69:], critic[:, 65:])
    assert result["obs"].shape == (3, 69) and result["critic"].shape == (3, 94)
    policy = TensorDict({"policy": torch.from_numpy(result["obs"])}, batch_size=[3])
    actor = ObservedReturnResidualActor(
        policy,
        {"actor": ["policy"]},
        "actor",
        7,
        hidden_dims=[8],
        intercept_features=4,
        geometry_path=True,
        distribution_cfg={
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": 0.3,
        },
    )
    other = policy.clone()
    other["policy"][:, 64:68] = 0
    first = actor(policy)
    actor.distribution.update(first)
    std = actor.output_std.clone()
    second = actor(other)
    actor.distribution.update(second)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(std, actor.output_std, rtol=0, atol=0)


def test_cold_load_pins_model_and_preserves_rng(monkeypatch, tmp_path):
    path = tmp_path / "plane.pt"
    m = BallApexMLP()
    torch.save(
        {
            "prediction_kind": KIND,
            "plane_x": plane.PLANE_X,
            "model_config": {"history_len": 5, "hidden_sizes": (128, 128)},
            "plane_model_state_dict": m.state_dict(),
        },
        path,
    )
    monkeypatch.setattr(plane, "PREDICTOR_PATH", path)
    monkeypatch.setattr(plane, "PREDICTOR_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    plane.frozen_plane_predictor.cache_clear()
    try:
        before = torch.get_rng_state()
        loaded = plane.frozen_plane_predictor()
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
        assert all(not p.requires_grad for p in loaded.parameters())
        monkeypatch.setattr(plane, "PREDICTOR_PATH", tmp_path / "missing.pt")
        assert plane.frozen_plane_predictor() is loaded
        plane.frozen_plane_predictor.cache_clear()
        monkeypatch.setattr(plane, "PREDICTOR_PATH", path)
        monkeypatch.setattr(plane, "PREDICTOR_SHA256", "wrong")
        with pytest.raises(ValueError):
            plane.frozen_plane_predictor()
    finally:
        plane.frozen_plane_predictor.cache_clear()


def test_plane_checkpoint_cannot_be_misread_as_apex(tmp_path):
    model = BallApexMLP()
    plane = tmp_path / "plane.pt"
    torch.save(
        {
            "prediction_kind": KIND,
            "plane_x": -1.53,
            "model_config": {"history_len": 5, "hidden_sizes": (128, 128)},
            "plane_model_state_dict": model.state_dict(),
        },
        plane,
    )
    loaded, x = load_plane_predictor(plane)
    assert x == -1.53
    torch.testing.assert_close(loaded(torch.zeros(1, 5, 3)), model(torch.zeros(1, 5, 3)))
    with pytest.raises(KeyError):
        load_apex_model(plane)
    wrong = tmp_path / "apex.pt"
    torch.save({"model_config": {}, "model_state_dict": {}}, wrong)
    with pytest.raises(ValueError):
        load_plane_predictor(wrong)
