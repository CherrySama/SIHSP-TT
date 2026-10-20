"""Position-only MLP and causal windows for independent apex regression.

All positions are ball-centre coordinates in the fixed table frame, in metres.
Times, contacts and true velocities may define offline labels/evaluation groups;
only five past/present positions enter the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class ApexWindows:
    positions: np.ndarray
    targets: np.ndarray
    serve_ids: np.ndarray
    query_times: np.ndarray
    lead_times: np.ndarray
    before_bounce: np.ndarray

    def __len__(self) -> int:
        return len(self.positions)


def build_apex_windows(
    records: list[dict[str, Any]],
    *,
    history_len: int = 5,
    observation_dt: float = 0.02,
    noise_std: float = 0.0,
    noise_seed: int = 0,
    vary_noise_by_serve: bool = False,
) -> ApexWindows:
    """Build each serve separately; noise belongs to observations, not windows.

    Assign an entire record to one split before calling this function. The
    caller supplies globally unique integer trajectory_id values. Resetting the
    history at record boundaries prevents windows spanning two serves.
    """
    if history_len < 2 or observation_dt <= 0 or not np.isfinite(observation_dt):
        raise ValueError("History needs at least two frames at a finite positive interval")
    if noise_std < 0 or not np.isfinite(noise_std):
        raise ValueError("Observation noise must be finite and non-negative")
    rng = np.random.default_rng(noise_seed)
    features, labels, ids, queries, leads, phases = [], [], [], [], [], []
    seen: set[int] = set()
    for row in records:
        serve_id = int(row["trajectory_id"])
        if serve_id in seen:
            raise ValueError("Duplicate trajectory_id within a data split")
        seen.add(serve_id)
        if not row["apex_label_valid"]:
            continue
        times = np.asarray(row["observation_times"], dtype=float)
        positions = np.asarray(row["observed_positions"], dtype=float)
        target = np.asarray(row["rebound_apex_position"], dtype=float)
        apex_time = float(row["rebound_apex_time"])
        bounce_time = float(row["receiver_bounce_time"])
        if (
            positions.shape != (len(times), 3)
            or target.shape != (3,)
            or not np.isfinite(positions).all()
            or not np.isfinite(target).all()
            or not np.isfinite(times).all()
            or not np.isfinite(apex_time)
            or not 0 <= bounce_time < apex_time
        ):
            raise ValueError("Malformed position trace or physical apex label")
        if not np.allclose(np.diff(times), observation_dt, rtol=0, atol=1e-9):
            raise ValueError("Position history must use the declared fixed sampling interval")
        # One level per trajectory, with independent noise at each observation.
        # Rebuilding once per training epoch provides fresh, overlap-consistent noise.
        level = rng.uniform(0, noise_std) if vary_noise_by_serve else noise_std
        noisy_positions = positions + rng.normal(0, level, positions.shape)
        for end in range(history_len - 1, len(times)):
            if times[end] >= apex_time:
                break
            features.append(noisy_positions[end - history_len + 1 : end + 1])
            labels.append(target)
            ids.append(serve_id)
            queries.append(times[end])
            leads.append(apex_time - times[end])
            phases.append(times[end] < bounce_time)
    return ApexWindows(
        positions=np.asarray(features, dtype=np.float32).reshape(-1, history_len, 3),
        targets=np.asarray(labels, dtype=np.float32).reshape(-1, 3),
        serve_ids=np.asarray(ids, dtype=np.int64),
        query_times=np.asarray(queries, dtype=np.float64),
        lead_times=np.asarray(leads, dtype=np.float64),
        before_bounce=np.asarray(phases, dtype=bool),
    )


class BallApexMLP(nn.Module):
    """Position MLP; normalisation is fit once on training windows only.

    Input scale/mean and output centre are checkpointed buffers. Output and MSE
    remain in metres, so axis weighting is not changed by target normalisation.
    Frame order is oldest to newest; five 20 ms frames span 80 ms.
    """

    input_mean: torch.Tensor
    input_scale: torch.Tensor
    output_mean: torch.Tensor

    def __init__(
        self,
        history_len: int = 5,
        hidden_sizes: tuple[int, int] = (128, 128),
    ):
        super().__init__()
        if history_len < 2 or len(hidden_sizes) != 2 or min(hidden_sizes) <= 0:
            raise ValueError("Invalid history or hidden-layer dimensions")
        self.history_len = history_len
        self.hidden_sizes = hidden_sizes
        self.register_buffer("input_mean", torch.zeros(history_len * 3))
        self.register_buffer("input_scale", torch.ones(history_len * 3))
        self.register_buffer("output_mean", torch.zeros(3))
        self.network = nn.Sequential(
            nn.Linear(history_len * 3, hidden_sizes[0]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], 3),
        )

    @torch.no_grad()
    def fit_normalisation(self, training_positions: torch.Tensor, targets: torch.Tensor) -> None:
        values = self.encode_positions(training_positions)
        self.input_mean.copy_(values.mean(0))
        self.input_scale.copy_(values.std(0, unbiased=False).clamp_min(1e-4))
        self.output_mean.copy_(targets.mean(0))

    def encode_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Flatten raw positions, oldest to newest, without derived features."""
        if positions.ndim != 3 or tuple(positions.shape[1:]) != (self.history_len, 3):
            raise ValueError("Input must be [batch, history_len, 3] positions")
        return positions.flatten(1)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        values = (self.encode_positions(positions) - self.input_mean) / self.input_scale
        return cast(torch.Tensor, self.network(values)) + self.output_mean


def load_apex_model(path: Path) -> BallApexMLP:
    """Load network dimensions and training-only normalisation from a checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    dimensions = checkpoint["model_config"]
    model = BallApexMLP(dimensions["history_len"], tuple(dimensions["hidden_sizes"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model
