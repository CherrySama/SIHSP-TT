"""Read-only provenance for the Gaussian that actually sampled a PPO action."""

from __future__ import annotations

from copy import deepcopy

import numpy as np


class SamplingLog:
    """One pending batch, consumed once by the corresponding environment step."""

    def __init__(self, num_envs, parent_sha256):
        self.num_envs = num_envs
        self.parent_sha256 = parent_sha256
        self.policy_version = 0
        self.pending = None
        self.active = [None for _ in range(num_envs)]

    def stage(self, mean, std, actions, inputs, *, readout="sampled_gaussian"):
        if self.pending is not None:
            raise RuntimeError("Sampling log batch was not consumed before the next act")
        if isinstance(readout, str):
            readout = (readout,) * self.num_envs
        else:
            readout = tuple(readout)
        if len(readout) != self.num_envs or any(
            name not in ("sampled_gaussian", "issued_mean", "diagnostic_override")
            for name in readout
        ):
            raise ValueError("Unknown sampling log readout")
        arrays = [np.asarray(x).copy() for x in (mean, std, actions, inputs)]
        if any(x.shape != (self.num_envs, 7) for x in arrays[:3]):
            raise ValueError("Sampling log requires batched seven-axis Gaussian/actions")
        if arrays[3].ndim != 2 or len(arrays[3]) != self.num_envs:
            raise ValueError("Sampling log requires the batched policy input")
        if not all(np.isfinite(x).all() for x in arrays) or np.any(arrays[1] <= 0):
            raise ValueError("Sampling log requires finite values and positive std")
        self.pending = (*arrays, self.policy_version, readout)

    def consume(self, actions, inputs, times):
        if self.pending is None:
            raise RuntimeError("No new sampling log batch for this environment step")
        mean, std, sampled, observed, version, readout = self.pending
        if not np.array_equal(sampled, actions) or not np.array_equal(observed, inputs):
            raise RuntimeError("Sampling log does not match the applied action and policy input")
        times = np.asarray(times)
        if times.shape != (self.num_envs,) or not np.isfinite(times).all():
            raise ValueError("Sampling log requires one finite input time per environment")
        self.active = [
            {
                "mean": mean[i].tolist(),
                "std": std[i].tolist(),
                "policy_version": version,
                "parent_sha256": self.parent_sha256,
                "policy_input_time": float(times[i]),
                "readout": readout[i],
            }
            for i in range(self.num_envs)
        ]
        self.pending = None

    def reset(self, env_ids):
        for i in env_ids:
            self.active[i] = None
        # A reset between act and step invalidates the unconsumed whole batch.
        self.pending = None

    def sample(self, i):
        return deepcopy(self.active[i])


def install_sampling_log(algorithm, env, parent_sha256):
    """Wrap task-local runner calls; never invoke the Actor or RNG again.

    The installed Gaussian PPO exposes the exact sampling (mean, std) through
    transition.distribution_params. Copy before process_env_step clears it.
    Install after any task update guard so a version includes that whole update.
    """
    if env.sampling_log is not None:
        raise RuntimeError("Sampling log is already installed")
    log = SamplingLog(env.num_envs, parent_sha256)
    original_act, original_update = algorithm.act, algorithm.update

    def recorded_act(obs):
        actions = original_act(obs)
        mean, std = algorithm.transition.distribution_params
        distribution = algorithm.actor.distribution
        if hasattr(distribution, "reference_params"):
            mean, std = distribution.reference_params
            readout = distribution.readout_names
        else:
            readout = "sampled_gaussian"
        log.stage(
            mean.detach().cpu().numpy(),
            std.detach().cpu().numpy(),
            actions.detach().cpu().numpy(),
            obs["policy"].detach().cpu().numpy(),
            readout=readout,
        )
        return actions

    def recorded_update(*args, **kwargs):
        if log.pending is not None:
            raise RuntimeError("Cannot update with an unconsumed sampling log batch")
        result = original_update(*args, **kwargs)
        log.policy_version += 1
        return result

    algorithm.act = recorded_act
    algorithm.update = recorded_update
    env.sampling_log = log
    return log


def frozen_return_sample(actor, obs, issued, arm_target, log):
    """Single-case diagnostic: issued_mean until the observed return, then sample.

    This is a declared diagnostic readout of the same Gaussian, not a control
    fallback. The caller owns the independent Torch seed and inference context.
    """
    inputs = obs["policy"]
    if inputs.shape != (1, 65) or float(inputs[0, -1]) not in (0.0, 1.0):
        raise ValueError("Frozen return probe requires one explicit65-field phase observation")
    mean = actor(obs, stochastic_output=False)
    actor.distribution.update(mean)
    expected = issued(mean, actor.output_std, arm_target)
    sampling = bool(inputs[0, -1])
    action = actor.distribution.sample() if sampling else expected
    log.stage(
        mean.detach().cpu().numpy(),
        actor.output_std.detach().cpu().numpy(),
        action.detach().cpu().numpy(),
        inputs.detach().cpu().numpy(),
        readout="sampled_gaussian" if sampling else "issued_mean",
    )
    return action, expected


def frozen_start_sample(actor, obs, issued, arm_target, log):
    """One69-field case: sample before observed return, then use issued_mean.

    This zero-training diagnostic uses the unchanged Gaussian Actor. It does
    not use the training-only deterministic/Gaussian distribution draft or
    alter PPO probabilities/storage. The caller owns the fixed Torch RNG.
    """
    from rsl_rl.modules.distribution import GaussianDistribution

    inputs = obs["policy"]
    if inputs.shape != (1, 69) or float(inputs[0, -1]) not in (0.0, 1.0):
        raise ValueError("Frozen-start probe requires one explicit69-field phase observation")
    if type(actor.distribution) is not GaussianDistribution:
        raise TypeError("Frozen-start probe requires the unchanged Gaussian distribution")
    mean = actor(obs, stochastic_output=False)
    actor.distribution.update(mean)
    expected = issued(mean, actor.output_std, arm_target)
    sampling = float(inputs[0, -1]) == 0.0
    action = actor.distribution.sample() if sampling else expected
    log.stage(
        mean.detach().cpu().numpy(),
        actor.output_std.detach().cpu().numpy(),
        action.detach().cpu().numpy(),
        inputs.detach().cpu().numpy(),
        readout="sampled_gaussian" if sampling else "issued_mean",
    )
    return action, expected
