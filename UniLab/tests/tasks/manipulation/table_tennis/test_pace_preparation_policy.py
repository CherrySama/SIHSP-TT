"""Pure tensor migration, phase authority and gradient boundaries; no physics."""

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from unilab.tasks.manipulation.table_tennis.pace_phase_policy import ObservedReturnResidualActor
from unilab.tasks.manipulation.table_tennis.pace_preparation_policy import (
    PreparationResidualActor,
    migrate_preparation_parent,
)


def test_exact_migration_and_preparation_authority():
    torch.manual_seed(7)
    groups = {"actor": ["policy"], "critic": ["critic"]}
    old = TensorDict({"policy": torch.randn(8, 69), "critic": torch.randn(8, 94)}, [8])
    old["policy"][:, 68] = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    prep = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]).reshape(8, 1)
    new = TensorDict(
        {
            "policy": torch.cat((old["policy"], prep), 1),
            "critic": torch.cat((old["critic"][:, :69], prep, old["critic"][:, 69:]), 1),
        },
        [8],
    )

    def distribution():
        return {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": 0.3,
            "std_type": "scalar",
        }

    parent = ObservedReturnResidualActor(
        old,
        groups,
        "actor",
        7,
        hidden_dims=(8,),
        distribution_cfg=distribution(),
        intercept_features=4,
        geometry_path=True,
    )
    with torch.no_grad():
        parent.residual[-1].weight.normal_()
        parent.geometry_path.weight.normal_()
    old_critic = MLPModel(old, groups, "critic", 1, hidden_dims=(8,))
    actor = PreparationResidualActor(
        new, groups, "actor", 7, hidden_dims=(8,), distribution_cfg=distribution()
    )
    critic = MLPModel(new, groups, "critic", 1, hidden_dims=(8,))
    report = migrate_preparation_parent(
        actor,
        critic,
        {"actor_state_dict": parent.state_dict(), "critic_state_dict": old_critic.state_dict()},
    )
    assert report["actor_missing_keys"] == ["preparation.bias", "preparation.weight"]
    assert len(report["actor_exact_keys"]) == len(parent.state_dict())
    assert sum(p.numel() for p in actor.parameters() if p.requires_grad) == 455
    torch.testing.assert_close(actor(new), parent(old), rtol=0, atol=0)
    torch.testing.assert_close(critic(new), old_critic(old), atol=1e-7, rtol=1e-6)
    assert torch.count_nonzero(critic.mlp[0].weight[:, 69]) == 0
    # Only preparation-without-return rows may influence the new parameters.
    for row in (0, 2, 3):
        actor.zero_grad(set_to_none=True)
        actor(new)[row].sum().backward()
        assert torch.count_nonzero(actor.preparation.weight.grad) == 0
    actor.zero_grad(set_to_none=True)
    actor(new)[1].sum().backward()
    assert torch.count_nonzero(actor.preparation.weight.grad) > 0
    assert all(
        p.grad is None for n, p in actor.named_parameters() if not n.startswith("preparation.")
    )
    with torch.no_grad():
        actor.preparation.bias.fill_(0.2)
    difference = actor(new) - parent(old)
    assert torch.count_nonzero(difference[[0, 2, 3, 4, 6, 7]]) == 0
    assert torch.count_nonzero(difference[[1, 5]]) > 0
