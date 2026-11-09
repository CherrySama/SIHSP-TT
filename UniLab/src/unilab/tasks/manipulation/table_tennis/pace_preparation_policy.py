"""Explicit70 Actor: frozen existing hitter plus first-preparation authority."""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.utils import unpad_trajectories

from unilab.tasks.manipulation.table_tennis.pace_phase_policy import (
    ObservedFrozenStartGaussian,
    ObservedReturnResidualActor,
)


class PreparationResidualActor(ObservedReturnResidualActor):
    """Fields0:69 retain the old contract; field69 is observed preparation memory."""

    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        hidden_dims=(512, 512, 128),
        activation="elu",
        obs_normalization=False,
        distribution_cfg=None,
        intercept_features=4,
        geometry_path=True,
    ):
        if (
            output_dim != 7
            or obs_normalization
            or distribution_cfg is None
            or intercept_features != 4
        ):
            raise ValueError("Preparation profile requires explicit70 and frozen Gaussian")
        # Parent constructor intentionally validates69; initialize its public base
        # directly so the new profile never disguises70 observations as69.
        MLPModel.__init__(
            self,
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            dict(distribution_cfg),
        )
        if self.obs_dim != 70 or type(self.distribution) not in (
            GaussianDistribution,
            ObservedFrozenStartGaussian,
        ):
            raise ValueError("Expected explicit70 and a supported frozen-scale distribution")
        self.intercept_features = 4
        self.mlp = MLP(64, 7, hidden_dims, activation)
        self.residual = MLP(68, 7, (128, 128), activation)
        self.geometry_path = torch.nn.Linear(3, 7, bias=False) if geometry_path else None
        self.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            self.preparation = torch.nn.Linear(64, 7)
        torch.nn.init.zeros_(self.preparation.weight)
        torch.nn.init.zeros_(self.preparation.bias)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        if masks is not None:
            obs = unpad_trajectories(obs, masks)
        latent = self.get_latent(obs, masks, hidden_state)
        state = latent[:, :64].contiguous()
        phase, preparation = latent[:, 68:69], latent[:, 69:70]
        context = latent[:, :68].contiguous()
        if self.geometry_path is None:
            increment = self.residual(context)
        else:
            neutral = torch.cat((state, torch.zeros_like(context[:, 64:68])), dim=1)
            increment = self.residual(neutral)
            increment = increment + context[:, 67:68] * self.geometry_path(context[:, 64:67])
        mean = self.mlp(state) + phase * 0.5 * torch.tanh(increment)
        active = preparation * (1 - phase)
        mean = mean + active * 0.5 * torch.tanh(self.preparation(state))
        if isinstance(self.distribution, ObservedFrozenStartGaussian):
            self.distribution.set_phase(active)
            self.distribution.set_previous_target(state[:, 43:49])
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return self.distribution.deterministic_output(mean)


def migrate_preparation_parent(actor, critic, checkpoint):
    """Exact69/94 parent migration, adding only zero preparation and Critic column."""
    if not isinstance(actor, PreparationResidualActor):
        raise TypeError("Migration requires PreparationResidualActor")
    source = checkpoint["actor_state_dict"]
    expected_new = {"preparation.weight", "preparation.bias"}
    expected_old = set(actor.state_dict()) - expected_new
    if set(source) != expected_old:
        raise ValueError("Actor parent keys differ from explicit69 frozen contract")
    result = actor.load_state_dict(source, strict=False)
    if set(result.missing_keys) != expected_new or result.unexpected_keys:
        raise ValueError("Unexpected preparation migration keys")
    if any(torch.count_nonzero(actor.state_dict()[key]) for key in expected_new):
        raise ValueError("Preparation migration requires zero initialization")
    exact = [key for key in source if torch.equal(actor.state_dict()[key], source[key])]
    if set(exact) != expected_old:
        raise ValueError("Frozen Actor parent changed during migration")
    value = dict(checkpoint["critic_state_dict"])
    weight = value["mlp.0.weight"]
    target = critic.state_dict()["mlp.0.weight"]
    if weight.shape[1] != 94 or target.shape != (weight.shape[0], 95):
        raise ValueError("Expected explicit94-to95 Critic migration")
    value["mlp.0.weight"] = torch.cat(
        (weight[:, :69], torch.zeros_like(weight[:, :1]), weight[:, 69:]), dim=1
    )
    critic.load_state_dict(value, strict=True)
    return {
        "actor_exact_keys": sorted(exact),
        "actor_missing_keys": sorted(result.missing_keys),
        "actor_unexpected_keys": list(result.unexpected_keys),
        "critic_exact_keys": sorted(k for k in value if k != "mlp.0.weight"),
        "critic_inserted_zero_column": 69,
    }
