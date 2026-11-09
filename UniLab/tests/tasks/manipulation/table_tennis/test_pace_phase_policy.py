"""Observed phase and protected first-ball mapping invariants."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

pytest.importorskip("rsl_rl.models")
from rsl_rl.models import MLPModel

from unilab.tasks.manipulation.table_tennis.pace_phase import ObservedReturnPhase
from unilab.tasks.manipulation.table_tennis.pace_phase_policy import (
    ObservedPhaseLearnedGaussian,
    ObservedPhaseScaledGaussian,
    ObservedReturnResidualActor,
    match_intercept_initial_residual,
    migrate_phase_parent,
)


def test_observed_gaussian_preserves_initial_distribution_and_reports_effective_std():
    distribution = ObservedPhaseScaledGaussian(7, init_std=0.3, return_scale=0.5)
    mean = torch.zeros(2, 7)
    distribution.set_phase(torch.tensor([[0.0], [1.0]]))
    distribution.update(mean)
    torch.testing.assert_close(distribution.std[0], torch.full((7,), 0.3))
    torch.testing.assert_close(distribution.std[1], torch.full((7,), 0.15))
    expected = torch.distributions.Normal(mean, distribution.std).log_prob(mean).sum(-1)
    torch.testing.assert_close(distribution.log_prob(mean), expected)


def test_phase_requires_observed_outgoing_then_incoming():
    phase = ObservedReturnPhase(2)
    positions = np.zeros((2, 5, 3))
    positions[:, :, 0] = 1.5 - np.arange(5)[None, :] * 0.1
    snapshot = SimpleNamespace(positions=positions, history_ready=np.ones(2, dtype=bool))
    phase.observe(snapshot)
    assert not phase.return_seen.any()
    positions[0, :, 0] = 1.0 + np.arange(5) * 0.1
    phase.observe(snapshot)
    positions[0, :, 0] = 1.5 - np.arange(5) * 0.1
    phase.observe(snapshot)
    np.testing.assert_array_equal(phase.return_seen, [True, False])
    phase.reset(np.array([0]))
    assert not phase.return_seen.any()


def test_learned_return_std_gates_gradients_and_reports_effective_distribution():
    distribution = ObservedPhaseLearnedGaussian(7, init_std=0.3)
    distribution.std_param.requires_grad_(False)
    mean = torch.zeros(2, 7)
    phase = torch.tensor([[0.0], [1.0]])
    distribution.set_phase(phase)
    distribution.update(mean)
    torch.testing.assert_close(distribution.std, torch.full((2, 7), 0.3), rtol=0, atol=0)
    distribution.log_prob(torch.ones_like(mean))[0].backward()
    assert torch.count_nonzero(distribution.return_log_scale.grad) == 0
    distribution.return_log_scale.grad = None
    distribution.update(mean)
    distribution.log_prob(torch.ones_like(mean))[1].backward()
    assert torch.all(distribution.return_log_scale.grad != 0)
    with torch.no_grad():
        distribution.return_log_scale.fill_(np.log(0.7))
    distribution.update(mean)
    torch.testing.assert_close(distribution.std[0], torch.full((7,), 0.3), rtol=0, atol=0)
    torch.testing.assert_close(distribution.std[1], torch.full((7,), 0.21))
    expected = torch.distributions.Normal(mean, distribution.std)
    torch.testing.assert_close(distribution.log_prob(mean), expected.log_prob(mean).sum(-1))
    torch.testing.assert_close(distribution.entropy, expected.entropy().sum(-1))


@pytest.mark.parametrize("intercept_features,geometry_path", [(0, False), (4, False), (4, True)])
def test_residual_learning_preserves_parent_phase_zero_and_migration(
    intercept_features, geometry_path
):
    torch.manual_seed(7)
    groups = {"actor": ["policy"], "critic": ["critic"]}
    old_obs = TensorDict(
        {"policy": torch.randn(8, 64), "critic": torch.randn(8, 89)}, batch_size=[8]
    )
    new_obs = TensorDict(
        {
            "policy": torch.cat((old_obs["policy"], torch.zeros(8, intercept_features + 1)), dim=1),
            "critic": torch.cat(
                (
                    old_obs["critic"][:, :64],
                    torch.zeros(8, intercept_features + 1),
                    old_obs["critic"][:, 64:],
                ),
                dim=1,
            ),
        },
        batch_size=[8],
    )

    def distribution():
        return {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": 0.3,
            "std_type": "scalar",
        }

    parent = MLPModel(
        old_obs, groups, "actor", 7, hidden_dims=[32, 32], distribution_cfg=distribution()
    )
    old_critic = MLPModel(old_obs, groups, "critic", 1, hidden_dims=[32, 32])
    actor = ObservedReturnResidualActor(
        new_obs,
        groups,
        "actor",
        7,
        hidden_dims=[32, 32],
        distribution_cfg=distribution(),
        intercept_features=intercept_features,
        geometry_path=geometry_path,
    )
    critic = MLPModel(new_obs, groups, "critic", 1, hidden_dims=[32, 32])
    migrate_phase_parent(
        actor,
        critic,
        {"actor_state_dict": parent.state_dict(), "critic_state_dict": old_critic.state_dict()},
    )
    if intercept_features:
        control_obs = TensorDict({"policy": new_obs["policy"][:, :65]}, batch_size=[8])
        control = ObservedReturnResidualActor(
            control_obs,
            {"actor": ["policy"]},
            "actor",
            7,
            hidden_dims=[32, 32],
            distribution_cfg=distribution(),
        )
        control.mlp.load_state_dict(parent.mlp.state_dict())
        control.distribution.load_state_dict(parent.distribution.state_dict())
        match_intercept_initial_residual(actor, {"actor_state_dict": control.state_dict()})
        torch.testing.assert_close(
            actor.residual[0].weight[:, :64], control.residual[0].weight, rtol=0, atol=0
        )
        assert torch.count_nonzero(actor.residual[0].weight[:, 64:]) == 0
    expected = parent(old_obs).detach()
    torch.testing.assert_close(actor(new_obs), expected, rtol=0, atol=0)
    torch.testing.assert_close(critic(new_obs), old_critic(old_obs), atol=1e-6, rtol=1e-6)
    later = new_obs.clone()
    later["policy"][:, -1] = 1
    optimizer = torch.optim.Adam([p for p in actor.parameters() if p.requires_grad], lr=0.01)
    for _ in range(3):
        optimizer.zero_grad()
        loss = (actor(later) - (expected + 0.25)).square().mean()
        loss.backward()
        optimizer.step()
    assert not torch.equal(actor(later), expected)
    torch.testing.assert_close(actor(new_obs), expected, rtol=0, atol=0)
    assert all(not p.requires_grad for p in actor.mlp.parameters())
    assert all(not p.requires_grad for p in actor.distribution.parameters())


def test_geometry_path_preserves_rng_and_validity_alone_has_no_direct_bias():
    obs = TensorDict({"policy": torch.zeros(2, 69)}, batch_size=[2])

    def make(path):
        return ObservedReturnResidualActor(
            obs,
            {"actor": ["policy"]},
            "actor",
            7,
            hidden_dims=[8],
            distribution_cfg={
                "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
                "init_std": 0.3,
            },
            intercept_features=4,
            geometry_path=path,
        )

    torch.manual_seed(7)
    control = make(False)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(7)
    actor = make(True)
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    for key, value in control.state_dict().items():
        torch.testing.assert_close(actor.state_dict()[key], value, rtol=0, atol=0)
    obs["policy"][:, -1] = 1
    obs["policy"][0, 64:68] = torch.tensor([0.2, -0.3, 0.1, 1])
    loss = (actor(obs) - (control(obs).detach() + 0.1)).square().mean()
    loss.backward()
    assert actor.geometry_path.weight.grad.abs().sum() > 0
    assert torch.count_nonzero(actor.residual[0].weight.grad[:, 64:68]) == 0
    with torch.no_grad():
        actor.geometry_path.weight.fill_(0.1)
        obs["policy"][:, 64:67] = 0
        obs["policy"][:, 67] = torch.tensor([1, 0])
        torch.testing.assert_close(actor(obs), control(obs), rtol=0, atol=0)
