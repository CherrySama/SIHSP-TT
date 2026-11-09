"""Sampling provenance checks without training or physics stepping."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from unilab.tasks.manipulation.table_tennis.pace_opponent import PhysicalRallyEnv
from unilab.tasks.manipulation.table_tennis.pace_sampling_log import (
    SamplingLog,
    frozen_return_sample,
    frozen_start_sample,
    install_sampling_log,
)


def test_actual_ppo_act_preserves_rng_actions_and_versions():
    torch.manual_seed(17)
    obs = TensorDict({"policy": torch.randn(2, 65)}, batch_size=[2])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(
        obs,
        groups,
        "actor",
        7,
        hidden_dims=[8],
        distribution_cfg={
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": 0.3,
        },
    )
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8])
    algorithm = PPO(actor, critic, storage=None)
    parameters = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    before = torch.get_rng_state()
    with torch.inference_mode():
        expected = algorithm.act(obs).clone()
    expected_rng = torch.get_rng_state()
    result = {"unchanged": True}
    calls = []

    def update():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated failed update")
        return result

    algorithm.update = update
    env = SimpleNamespace(num_envs=2, sampling_log=None)
    log = install_sampling_log(algorithm, env, "a" * 64)
    torch.set_rng_state(before)
    with torch.inference_mode():
        actual = algorithm.act(obs)
    assert actual.data_ptr() == algorithm.transition.actions.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    log.consume(actual.numpy(), obs["policy"].numpy(), np.array([0.1, 0.2]))
    np.testing.assert_array_equal(
        log.sample(0)["mean"], algorithm.transition.distribution_params[0][0]
    )
    np.testing.assert_array_equal(
        log.sample(1)["std"], algorithm.transition.distribution_params[1][1]
    )
    assert log.sample(0)["policy_version"] == 0
    assert algorithm.update() is result
    assert log.policy_version == 1
    with pytest.raises(RuntimeError, match="simulated failed"):
        algorithm.update()
    assert log.policy_version == 1
    assert log.sample(0)["policy_version"] == 0
    for k, v in actor.state_dict().items():
        torch.testing.assert_close(v, parameters[k], rtol=0, atol=0)
    with torch.inference_mode():
        next_actions = algorithm.act(obs)
    log.consume(next_actions.numpy(), obs["policy"].numpy(), np.array([0.12, 0.22]))
    assert log.sample(0)["policy_version"] == 1


def test_batches_are_copied_single_use_checked_and_reset_per_row():
    log = SamplingLog(2, "b" * 64)
    mean, std, actions, inputs = (
        np.zeros((2, 7)),
        np.ones((2, 7)),
        np.zeros((2, 7)),
        np.zeros((2, 65)),
    )
    log.stage(mean, std, actions, inputs)
    mean[:] = 3
    with pytest.raises(RuntimeError, match="not consumed"):
        log.stage(mean, std, actions, inputs)
    with pytest.raises(RuntimeError, match="does not match"):
        log.consume(actions + 1, inputs, [0, 0])
    with pytest.raises(RuntimeError, match="does not match"):
        log.consume(actions, inputs + 1, [0, 0])
    log.consume(actions, inputs, [0, 0])
    assert log.sample(0)["mean"] == [0] * 7
    copied = log.sample(0)
    copied["std"][0] = 5
    assert log.sample(0)["std"] == [1] * 7
    log.reset([0])
    assert log.sample(0) is None
    assert log.sample(1) is not None
    with pytest.raises(RuntimeError, match="No new"):
        log.consume(actions, inputs, [0, 0])
    log.stage(mean, std, actions, inputs)
    log.reset([1])
    assert log.sample(1) is None
    with pytest.raises(RuntimeError, match="No new"):
        log.consume(actions, inputs, [0, 0])


def test_robot_sample_explicitly_reports_missing_or_bound_distribution():
    robot = SimpleNamespace(joint_pos=np.zeros((1, 7)), joint_vel=np.zeros((1, 7)))
    terms = {
        "rail": SimpleNamespace(target=np.zeros((1, 1))),
        "arm": SimpleNamespace(target=np.zeros((1, 6))),
    }
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=robot)},
        physics_substeps=np.array([80]),
        physics_dt=0.00025,
        last_policy_time=np.array([0.0]),
        last_policy_input=np.zeros((1, 65)),
        sampling_log=None,
        action_manager=SimpleNamespace(action=np.zeros((1, 7)), get_term=terms.__getitem__),
    )
    assert PhysicalRallyEnv.robot_sample(env, 0)["policy_distribution"] is None
    env.sampling_log = SamplingLog(1, "c" * 64)
    env.sampling_log.stage(
        np.zeros((1, 7)), np.ones((1, 7)), np.zeros((1, 7)), env.last_policy_input
    )
    env.sampling_log.consume(env.action_manager.action, env.last_policy_input, env.last_policy_time)
    sample = PhysicalRallyEnv.robot_sample(env, 0)
    assert sample["policy_distribution"]["policy_input_time"] == sample["policy_input_time"]
    assert sample["policy_distribution"]["parent_sha256"] == "c" * 64
    env.sampling_log.reset([0])
    assert PhysicalRallyEnv.robot_sample(env, 0)["policy_distribution"] is None


def test_frozen_probe_preserves_prefix_rng_and_samples_only_observed_return():
    obs = TensorDict({"policy": torch.zeros(1, 65)}, batch_size=[1])
    actor = MLPModel(
        obs,
        {"actor": ["policy"]},
        "actor",
        7,
        hidden_dims=[8],
        distribution_cfg={
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": 0.3,
        },
    )
    log = SamplingLog(1, "d" * 64)

    def issued(mean, std, targets):
        return torch.full_like(mean, 0.17)

    targets = torch.zeros(1, 6)
    with torch.inference_mode():
        before = torch.get_rng_state()
        action, expected = frozen_return_sample(actor, obs, issued, targets, log)
        torch.testing.assert_close(action, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
        log.consume(action.numpy(), obs["policy"].numpy(), [0])
        assert log.sample(0)["readout"] == "issued_mean"
        obs["policy"][0, -1] = 1
        actor.distribution.update(actor(obs))
        before = torch.get_rng_state()
        oracle = actor.distribution.sample()
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        action, expected = frozen_return_sample(actor, obs, issued, targets, log)
        torch.testing.assert_close(action, oracle, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), after, rtol=0, atol=0)
        log.consume(action.numpy(), obs["policy"].numpy(), [0.02])
        assert log.sample(0)["readout"] == "sampled_gaussian"


@pytest.mark.parametrize("phase", [0.0, 1.0])
def test_frozen_start_probe_one_forward_correct_rng_and_declared_readout(phase, monkeypatch):
    torch.manual_seed(315)
    obs = TensorDict({"policy": torch.zeros(1, 69)}, batch_size=[1])
    obs["policy"][0, -1] = phase
    actor = MLPModel(
        obs,
        {"actor": ["policy"]},
        "actor",
        7,
        hidden_dims=[8],
        distribution_cfg={
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": 0.3,
        },
    )
    parameters = {name: value.clone() for name, value in actor.state_dict().items()}
    targets = torch.zeros(1, 6)
    calls = {"forward": 0, "update": 0, "sample": 0, "issued": 0}

    def issued(mean, std, target):
        calls["issued"] += 1
        torch.testing.assert_close(target, targets, rtol=0, atol=0)
        assert mean.shape == std.shape == (1, 7)
        return torch.full_like(mean, 0.17)

    with torch.inference_mode():
        oracle_mean = actor(obs)
        actor.distribution.update(oracle_mean)
        oracle_std = actor.output_std.clone()
        before = torch.get_rng_state()
        oracle_action = (
            actor.distribution.sample() if phase == 0 else torch.full_like(oracle_mean, 0.17)
        )
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(before)

        def before_forward(*_):
            calls["forward"] += 1

        original_update, original_sample = actor.distribution.update, actor.distribution.sample

        def update(mean):
            calls["update"] += 1
            return original_update(mean)

        def sample():
            calls["sample"] += 1
            return original_sample()

        hook = actor.register_forward_pre_hook(before_forward)
        monkeypatch.setattr(actor.distribution, "update", update)
        monkeypatch.setattr(actor.distribution, "sample", sample)
        log = SamplingLog(1, "e" * 64)
        action, expected = frozen_start_sample(actor, obs, issued, targets, log)
        hook.remove()
        torch.testing.assert_close(action, oracle_action, rtol=0, atol=0)
        torch.testing.assert_close(expected, torch.full_like(expected, 0.17), rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
        assert calls == {"forward": 1, "update": 1, "sample": int(phase == 0), "issued": 1}
        log.consume(action.numpy(), obs["policy"].numpy(), [0.02])
        saved = log.sample(0)
        np.testing.assert_array_equal(saved["mean"], oracle_mean[0].numpy())
        np.testing.assert_array_equal(saved["std"], oracle_std[0].numpy())
        assert all(value > 0 for value in saved["std"])
        assert saved["readout"] == ("sampled_gaussian" if phase == 0 else "issued_mean")
        for name, value in actor.state_dict().items():
            torch.testing.assert_close(value, parameters[name], rtol=0, atol=0)


@pytest.mark.parametrize("shape,phase", [((1, 65), 0), ((2, 69), 0), ((1, 69), 0.5)])
def test_frozen_start_probe_rejects_out_of_scope_inputs_before_actor_call(shape, phase):
    inputs = torch.zeros(shape)
    inputs[:, -1] = phase
    obs = TensorDict({"policy": inputs}, batch_size=[shape[0]])
    with pytest.raises(ValueError, match="explicit69-field"):
        frozen_start_sample(None, obs, None, None, SamplingLog(1, "f" * 64))
