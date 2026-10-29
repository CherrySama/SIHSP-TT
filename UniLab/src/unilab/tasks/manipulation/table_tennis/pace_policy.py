"""Optional deterministic readout of PACE's issued position commands.

This computes a conditional first moment of the existing position action map,
not an equivalent rollout of the stochastic policy. PPO sampling/logprob and
the physical action terms remain unchanged. All online inputs are deployable:
Gaussian parameters and the six previously issued arm position targets.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from unilab.tasks.manipulation.table_tennis.pace_actions import (
    PaceArmPositionAction,
    PaceRailPositionAction,
)


class PaceIssuedPositionReadout(nn.Module):
    """Seven-axis position-only readout with explicit command memory input.

    Bounds and scales are compiled once. This module neither reads a simulator
    nor owns an integrator; the caller supplies the actual previous arm targets.
    The returned raw command must still pass through the original action terms.
    """

    def __init__(self, nominal, scale, lower, upper, arm_target_step: float):
        super().__init__()
        arrays = [
            torch.as_tensor(x, dtype=torch.float64).clone() for x in (nominal, scale, lower, upper)
        ]
        if any(x.shape != (7,) or not torch.isfinite(x).all() for x in arrays):
            raise ValueError("Position readout requires four finite seven-axis vectors")
        n, s, lo, hi = arrays
        if torch.any(s <= 0) or torch.any(lo >= hi) or torch.any((n < lo) | (n > hi)):
            raise ValueError("Readout requires positive scales and an in-range nominal")
        if not np.isfinite(arm_target_step) or arm_target_step <= 0:
            raise ValueError("Arm target step must be finite and positive")
        for name, value in zip(("nominal", "scale", "lower", "upper"), arrays, strict=True):
            self.register_buffer(name, value)
        self.register_buffer(
            "arm_target_step", torch.tensor(float(arm_target_step), dtype=torch.float64)
        )

    @classmethod
    def from_action_terms(cls, rail, arm) -> PaceIssuedPositionReadout:
        """Cold path: compile the bound, task-owned position action parameters.

        Exact types deliberately reject the integrated velocity subclass. These
        cached fields belong to the same task package; no backend metadata or
        simulator state is read. Command memory is a separate forward input.
        """
        if type(rail) is not PaceRailPositionAction or type(arm) is not PaceArmPositionAction:
            raise TypeError("Issued-position readout requires the original rail/arm position terms")
        vectors = [
            np.concatenate((getattr(rail, key), getattr(arm, key)))
            for key in ("_nominal", "_scale", "_lower", "_upper")
        ]
        return cls(*vectors, arm_target_step=arm._max_target_step)

    def forward(
        self, mean: torch.Tensor, std: torch.Tensor, arm_target: torch.Tensor
    ) -> torch.Tensor:
        """Return raw positions for E[issued target | current command memory]."""
        if mean.ndim != 2 or mean.shape[1] != 7 or arm_target.shape != (mean.shape[0], 6):
            raise ValueError("Expected mean [N,7] and issued arm target [N,6]")
        if mean.device != self.nominal.device or arm_target.device != mean.device:
            raise ValueError("Readout, Gaussian and command memory must share a device")
        if mean.dtype not in (torch.float32, torch.float64):
            raise TypeError("Readout requires float32 or float64 policy output")
        std = torch.broadcast_to(std, mean.shape)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or torch.any(std <= 0):
            raise ValueError("Gaussian mean/std must be finite with positive std")
        target = arm_target.double()
        if (
            not torch.isfinite(target).all()
            or torch.any(target < self.lower[1:])
            or torch.any(target > self.upper[1:])
        ):
            raise ValueError("Issued arm command memory must be within position limits")
        nominal, scale = self.nominal, self.scale
        minimum = torch.clamp(nominal - scale, self.lower, self.upper)
        maximum = torch.clamp(nominal + scale, self.lower, self.upper)
        h = self.arm_target_step
        arm_min = torch.clamp(
            target + (minimum[1:] - target).clamp(-h, h), self.lower[1:], self.upper[1:]
        )
        arm_max = torch.clamp(
            target + (maximum[1:] - target).clamp(-h, h), self.lower[1:], self.upper[1:]
        )
        minimum = torch.cat((minimum[:1].expand(mean.shape[0], 1), arm_min), dim=1)
        maximum = torch.cat((maximum[:1].expand(mean.shape[0], 1), arm_max), dim=1)
        lo, hi = (minimum - nominal) / scale, (maximum - nominal) / scale
        mu, sigma = mean.double(), std.double()
        a, b = (lo - mu) / sigma, (hi - mu) / sigma
        cdf_a, cdf_b = 0.5 * (1 + torch.erf(a / (2**0.5))), 0.5 * (1 + torch.erf(b / (2**0.5)))
        pdf_a = torch.exp(-0.5 * a.square()) / ((2 * np.pi) ** 0.5)
        pdf_b = torch.exp(-0.5 * b.square()) / ((2 * np.pi) ** 0.5)
        clipped_mean = (
            lo * cdf_a + mu * (cdf_b - cdf_a) + sigma * (pdf_a - pdf_b) + hi * (1 - cdf_b)
        )
        expected = nominal + scale * clipped_mean
        return ((expected - nominal) / scale).clamp(-1, 1).to(mean.dtype)
