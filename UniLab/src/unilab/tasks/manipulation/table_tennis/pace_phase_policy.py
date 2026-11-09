"""Single PPO Actor with a protected learned base and observed-return residual.

Task design: SIHSP-TT/docs/phase_policy_design.md. No runtime action controller
is added. Parent migration is explicit; this profile is not trained from scratch.
"""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.utils import unpad_trajectories

from unilab.tasks.manipulation.table_tennis.pace_policy import PaceIssuedPositionReadout


class ObservedPhaseScaledGaussian(GaussianDistribution):
    """One Gaussian policy with a declared fixed scale after the observed return."""

    def __init__(self, output_dim, init_std=1.0, std_type="scalar", return_scale=0.5):
        super().__init__(output_dim, init_std, std_type)
        if not 0 < return_scale <= 1:
            raise ValueError("Return standard-deviation scale must lie in (0,1]")
        self.return_scale = float(return_scale)
        self.phase = None

    def set_phase(self, phase):
        self.phase = phase

    def update(self, mlp_output):
        if self.phase is None or self.phase.shape != (len(mlp_output), 1):
            raise ValueError("Observed phase must be supplied for the current Gaussian batch")
        super().update(mlp_output)
        scale = 1 + self.phase * (self.return_scale - 1)
        self._distribution = torch.distributions.Normal(self.mean, self.std * scale)


class ObservedPhaseLearnedGaussian(ObservedPhaseScaledGaussian):
    """Learn seven return-only log scales; preserve the parent's first-ball std."""

    def __init__(self, output_dim, init_std=1.0, std_type="scalar"):
        super().__init__(output_dim, init_std, std_type, return_scale=1.0)
        self.return_log_scale = torch.nn.Parameter(torch.zeros(output_dim))

    def update(self, mlp_output):
        super().update(mlp_output)
        std = self.std * torch.exp(self.phase * self.return_log_scale)
        if not torch.isfinite(std).all() or not (std > 0).all():
            raise RuntimeError("Non-finite or non-positive return std; stop this trial")
        self._distribution = torch.distributions.Normal(self.mean, std)


class ObservedFrozenStartGaussian(ObservedPhaseScaledGaussian):
    """CPU training behavior: frozen issued_mean atom, then the parent Gaussian.

    `params` encodes the actual behavior: zero std identifies the deterministic
    atom. `mean/std` remain the underlying Gaussian for the issued readout and
    diagnostics. No trainable parameters or deployment state keys are added.
    """

    def __init__(self, output_dim, issued_config, init_std=1.0, std_type="scalar"):
        super().__init__(output_dim, init_std, std_type, return_scale=1.0)
        # A bound helper keeps CPU-only static action metadata outside the
        # Actor state_dict; saved weights retain the original deployment schema.
        readout = PaceIssuedPositionReadout(**issued_config)
        self._issued_forward = readout.forward
        self.previous_target = None
        self.point = None

    def set_previous_target(self, target):
        self.previous_target = target

    def update(self, mlp_output):
        super().update(mlp_output)
        if self.previous_target is None or self.previous_target.shape != (len(mlp_output), 6):
            raise ValueError("Frozen-start behavior requires actual command memory")
        if not torch.all((self.phase == 0) | (self.phase == 1)):
            raise ValueError("Frozen-start phase must be binary")
        self.point = self._issued_forward(self.mean, self.std, self.previous_target).detach()

    def sample(self):
        sampled = super().sample()  # Preserve the original Gaussian RNG consumption.
        return torch.where(self.phase == 0, self.point, sampled)

    @property
    def params(self):
        return (
            torch.where(self.phase == 0, self.point, self.mean),
            torch.where(self.phase == 0, torch.zeros_like(self.std), self.std),
        )

    @property
    def reference_params(self):
        return self.mean, self.std

    @property
    def readout_names(self):
        return [
            "issued_mean" if value == 0 else "sampled_gaussian"
            for value in self.phase[:, 0].detach().cpu().tolist()
        ]

    def log_prob(self, outputs):
        frozen = self.phase[:, 0] == 0
        if not torch.allclose(outputs[frozen], self.point[frozen], rtol=0, atol=2e-6):
            raise RuntimeError("Frozen-start action differs from its deterministic behavior point")
        normal = super().log_prob(outputs)
        return torch.where(frozen, torch.zeros_like(normal), normal)

    @property
    def entropy(self):
        normal = super().entropy
        return torch.where(self.phase[:, 0] == 0, torch.zeros_like(normal), normal)

    def kl_divergence(self, old_params, new_params):
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        old_atom, new_atom = (old_std == 0).all(dim=1), (new_std == 0).all(dim=1)
        if not torch.equal(old_atom, new_atom):
            raise RuntimeError("Frozen-start probability measure changed")
        if not torch.allclose(old_mean[old_atom], new_mean[old_atom], rtol=0, atol=2e-6):
            raise RuntimeError("Frozen-start deterministic point changed")
        gaussian = ~old_atom
        kl = torch.zeros(len(old_mean), device=old_mean.device, dtype=old_mean.dtype)
        if gaussian.any():
            if torch.any(old_std[gaussian] <= 0) or torch.any(new_std[gaussian] <= 0):
                raise ValueError("Return Gaussian std must be positive")
            kl[gaussian] = super().kl_divergence(
                (old_mean[gaussian], old_std[gaussian]),
                (new_mean[gaussian], new_std[gaussian]),
            )
        return kl


class ObservedReturnResidualActor(MLPModel):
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
        intercept_features=0,
        geometry_path=False,
        rail_arrival_head=False,
    ):
        if intercept_features not in (0, 4):
            raise ValueError("Only the explicit phase65 or intercept69 profiles are supported")
        self.intercept_features = intercept_features
        if geometry_path and intercept_features != 4:
            raise ValueError("Geometry path requires the explicit four-cue profile")
        if output_dim != 7 or obs_normalization or distribution_cfg is None:
            raise ValueError(
                "Phase residual requires seven Gaussian actions and unnormalized inputs"
            )
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )
        if self.obs_dim != 65 + intercept_features:
            raise ValueError("Observation width differs from the explicit protected Actor profile")
        self.mlp = MLP(64, 7, hidden_dims, activation)
        self.mlp.requires_grad_(False)
        self.distribution.requires_grad_(False)
        if isinstance(self.distribution, ObservedPhaseLearnedGaussian):
            self.distribution.return_log_scale.requires_grad_(True)
        self.residual = MLP(64 + intercept_features, 7, (128, 128), activation)
        torch.nn.init.zeros_(self.residual[-1].weight)
        torch.nn.init.zeros_(self.residual[-1].bias)
        self.geometry_path = None
        if geometry_path:
            # Extra zero parameters must not shift the control's sampling RNG.
            with torch.random.fork_rng(devices=[]):
                self.geometry_path = torch.nn.Linear(3, 7, bias=False)
                torch.nn.init.zeros_(self.geometry_path.weight)
        self.rail_arrival_head = None
        if rail_arrival_head:
            if intercept_features != 4:
                raise ValueError("Rail arrival head requires plane cues")
            self.residual.requires_grad_(False)
            if self.geometry_path is not None:
                self.geometry_path.requires_grad_(False)
            with torch.random.fork_rng(devices=[]):
                self.rail_arrival_head = torch.nn.Linear(2, 1, bias=False)
                torch.nn.init.zeros_(self.rail_arrival_head.weight)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        if masks is not None:
            obs = unpad_trajectories(obs, masks)
        latent = self.get_latent(obs, masks, hidden_state)
        state, phase = latent[:, :64].contiguous(), latent[:, -1:]
        if isinstance(self.distribution, ObservedPhaseScaledGaussian):
            self.distribution.set_phase(phase)
        if isinstance(self.distribution, ObservedFrozenStartGaussian):
            self.distribution.set_previous_target(state[:, 43:49])
        context = latent[:, :-1].contiguous()
        if self.geometry_path is None:
            increment = self.residual(context)
        else:
            # Keep the shared layout; cues only enter the learned no-bias path.
            neutral = torch.cat((state, torch.zeros_like(context[:, 64:68])), dim=1)
            increment = self.residual(neutral)
            increment = increment + context[:, 67:68] * self.geometry_path(context[:, 64:67])
        mean = self.mlp(state) + phase * 0.5 * torch.tanh(increment)
        if self.rail_arrival_head is not None:
            lead, lateral = context[:, 64:65], context[:, 65:66]
            features = torch.cat((lateral, lateral * (1 - lead)), dim=1)
            rail_delta = (
                1.5 * phase * context[:, 67:68] * torch.tanh(self.rail_arrival_head(features))
            )
            mean = torch.cat((mean[:, :1] + rail_delta, mean[:, 1:]), dim=1)
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return self.distribution.deterministic_output(mean)


def migrate_phase_parent(actor, critic, checkpoint):
    """Copy parent weights; preserve no optimizer state across the new layout."""
    if not isinstance(actor, ObservedReturnResidualActor):
        raise TypeError("Explicit phase migration requires the protected residual Actor")
    result = actor.load_state_dict(checkpoint["actor_state_dict"], strict=False)
    expected_missing = {
        key for key in actor.state_dict() if key.startswith(("residual.", "geometry_path."))
    }
    if isinstance(actor.distribution, ObservedPhaseLearnedGaussian):
        expected_missing.add("distribution.return_log_scale")
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise ValueError("Parent Actor layout is incompatible with phase migration")
    state = dict(checkpoint["critic_state_dict"])
    old = state["mlp.0.weight"]
    extra = 1 + actor.intercept_features
    if old.shape[1] != 89 or critic.state_dict()["mlp.0.weight"].shape[1] != 89 + extra:
        raise ValueError("Expected the explicit89-to90/94 Critic migration")
    state["mlp.0.weight"] = torch.cat(
        (old[:, :64], torch.zeros_like(old[:, :extra]), old[:, 64:]), dim=1
    )
    critic.load_state_dict(state, strict=True)


def match_intercept_initial_residual(actor, phase_checkpoint):
    """Keep the control's common initialization; start only four new columns at0."""
    if actor.intercept_features != 4:
        raise ValueError("Initialization matching requires the explicit intercept profile")
    parent = phase_checkpoint["actor_state_dict"]
    for key, value in actor.state_dict().items():
        if key == "distribution.return_log_scale":
            if torch.count_nonzero(value):
                raise ValueError("Return log scales must start at zero")
            continue
        if not key.startswith(("residual.", "geometry_path.")) and not torch.equal(
            value, parent[key]
        ):
            raise ValueError("Control base/std differs from the migrated parent")
    residual = {
        k.removeprefix("residual."): v for k, v in parent.items() if k.startswith("residual.")
    }
    if residual["0.weight"].shape[1] != 64:
        raise ValueError("Control residual must have64 input fields")
    final_keys = list(actor.residual.state_dict())[-2:]
    if any(torch.count_nonzero(residual[k]) for k in final_keys):
        raise ValueError("Matched control must be a zero-increment initialization")
    first = residual["0.weight"]
    residual["0.weight"] = torch.cat((first, torch.zeros_like(first[:, :4])), dim=1)
    actor.residual.load_state_dict(residual, strict=True)
