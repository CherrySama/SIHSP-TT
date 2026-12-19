"""Causal, serve-local ball observations for the PACE-style task.

The sensor owns one noisy position stream shared by Actor and frozen MLP.
Readiness means five real 50 Hz samples, not physical validity of the apex:
the predictor remains unvalidated after the apex or a paddle hit. Neither
contact truth nor future trajectory information controls these observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP

HISTORY_LENGTH = 5
OBSERVATION_DT = 0.02


def history_linear_slope(positions: np.ndarray, ready: np.ndarray) -> np.ndarray:
    """Fit the existing five 50 Hz measurements; return zero until all are real.

    This is a window-centred slope (40 ms behind the latest frame under
    constant acceleration), not instantaneous velocity. A window crossing a
    bounce mixes both flights; no hidden event is used to reset or gate it.
    """
    positions = np.asarray(positions, dtype=np.float32)
    ready = np.asarray(ready, dtype=bool)
    if positions.shape != (len(ready), HISTORY_LENGTH, 3):
        raise ValueError("Slope requires [num_envs, 5, 3] position history")
    if not np.isfinite(positions).all():
        raise ValueError("Slope positions must be finite")
    centred_time = (np.arange(HISTORY_LENGTH) - (HISTORY_LENGTH - 1) / 2) * OBSERVATION_DT
    coefficients = (centred_time / np.sum(centred_time**2)).astype(np.float32)
    slope = np.sum(positions * coefficients[None, :, None], axis=1)
    return np.where(ready[:, None], slope, 0).astype(np.float32)


@dataclass(frozen=True)
class PaceBallObservation:
    """Copied sensor snapshot; -1 ages/timestamps mean no sample/prediction yet."""

    positions: np.ndarray
    timestamps_s: np.ndarray
    sample_count: np.ndarray
    history_ready: np.ndarray
    sample_age_s: np.ndarray
    apex_prediction: np.ndarray
    prediction_age_s: np.ndarray


class PaceBallObservationState:
    """Explicit sensor ticks, independent of policy reads or physics substeps.

    Times are seconds since each serve reset. The first sample must be at zero;
    subsequent samples must be 20 ms apart. Partial histories are right-aligned
    with zero position padding and -1 timestamp padding. A snapshot never
    advances history, draws noise, or runs inference.
    """

    def __init__(
        self,
        num_envs: int,
        predictor: BallApexMLP,
        *,
        noise_std: float = 0.005,
        vision_delay_max_steps: int = 0,
        bias_std: float = 0.0,
        ou_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        if num_envs < 1 or int(num_envs) != num_envs:
            raise ValueError("num_envs must be a positive integer")
        if noise_std < 0 or not np.isfinite(noise_std):
            raise ValueError("noise_std must be finite and non-negative")
        if (
            isinstance(vision_delay_max_steps, bool)
            or not isinstance(vision_delay_max_steps, int)
            or vision_delay_max_steps < 0
        ):
            raise ValueError("vision_delay_max_steps must be a non-negative integer")
        if bias_std < 0 or not np.isfinite(bias_std) or ou_std < 0 or not np.isfinite(ou_std):
            raise ValueError("bias_std and ou_std must be finite and non-negative")
        if predictor.history_len != HISTORY_LENGTH:
            raise ValueError("Frozen predictor must use five position frames")
        if any(parameter.device.type != "cpu" for parameter in predictor.parameters()):
            raise ValueError("PACE observation predictor must be on CPU")
        self.num_envs = int(num_envs)
        self.predictor = predictor.eval().requires_grad_(False)
        self.noise_std = noise_std
        self.vision_delay_max_steps = int(vision_delay_max_steps)
        self.bias_std = float(bias_std)
        self.ou_std = float(ou_std)
        self._ou_decay = float(np.exp(-1.0 / 60.0))
        self._ou_scale = float(np.sqrt(1.0 - self._ou_decay**2))
        self._rngs = [
            np.random.default_rng(child)
            for child in np.random.SeedSequence(seed).spawn(self.num_envs)
        ]
        self._positions = np.zeros((self.num_envs, HISTORY_LENGTH, 3), dtype=np.float32)
        self._times = np.full((self.num_envs, HISTORY_LENGTH), -1.0)
        self._count = np.zeros(self.num_envs, dtype=np.int64)
        self._apex = np.zeros((self.num_envs, 3), dtype=np.float32)
        self._prediction_time = np.full(self.num_envs, -1.0)
        self._bias = np.zeros((self.num_envs, 3), dtype=np.float32)
        self._ou = np.zeros((self.num_envs, 3), dtype=np.float32)
        self._vision_delay = np.zeros(self.num_envs, dtype=np.int64)
        self._raw_delay_buf = np.zeros(
            (self.num_envs, self.vision_delay_max_steps + 1, 3), dtype=np.float32
        )
        self._delay_filled = np.zeros(self.num_envs, dtype=bool)

    def _ids(self, env_ids: np.ndarray | None) -> np.ndarray:
        if env_ids is None:
            return np.arange(self.num_envs)
        ids = np.asarray(env_ids)
        if (
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0)
            or np.any(ids >= self.num_envs)
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("env_ids must contain unique in-range integer indices")
        return ids

    @staticmethod
    def _time_rows(time_s: float | np.ndarray, rows: int) -> np.ndarray:
        times = np.asarray(time_s, dtype=np.float64)
        if times.ndim == 0:
            times = np.full(rows, float(times))
        if times.shape != (rows,) or not np.isfinite(times).all() or np.any(times < 0):
            raise ValueError("time_s must be finite non-negative serve-local seconds")
        return times

    def reset(self, env_ids: np.ndarray | None = None) -> None:
        """Clear only selected serves; keep RNG streams advancing across serves."""
        ids = self._ids(env_ids)
        self._positions[ids] = 0
        self._times[ids] = -1
        self._count[ids] = 0
        self._apex[ids] = 0
        self._prediction_time[ids] = -1
        if self.bias_std > 0.0:
            self._bias[ids] = np.array(
                [self._rngs[index].normal(0.0, self.bias_std, 3) for index in ids],
                dtype=np.float32,
            ).reshape(-1, 3)
        else:
            self._bias[ids] = 0.0
        if self.ou_std > 0.0:
            self._ou[ids] = np.array(
                [self._rngs[index].normal(0.0, self.ou_std, 3) for index in ids],
                dtype=np.float32,
            ).reshape(-1, 3)
        else:
            self._ou[ids] = 0.0
        if self.vision_delay_max_steps > 0:
            self._vision_delay[ids] = np.array(
                [
                    int(self._rngs[index].integers(0, self.vision_delay_max_steps + 1))
                    for index in ids
                ],
                dtype=np.int64,
            )
            self._raw_delay_buf[ids] = 0.0
            self._delay_filled[ids] = False

    def reseed(self, seed: int, env_ids: np.ndarray | None = None) -> None:
        """Replace selected sensor RNG streams without changing any observations.

        Spawn by the full environment index, so a row's seed is independent of
        the size/order of the selected subset. Ordinary reset deliberately does
        not call this: consecutive serves otherwise repeat their sensor noise.
        """
        ids = self._ids(env_ids)
        streams = np.random.SeedSequence(seed).spawn(self.num_envs)
        for index in ids:
            self._rngs[index] = np.random.default_rng(streams[index])

    def sample(
        self,
        positions: np.ndarray,
        time_s: float | np.ndarray,
        *,
        env_ids: np.ndarray | None = None,
    ) -> None:
        """Append one real measurement per selected row, once per sensor tick."""
        ids = self._ids(env_ids)
        values = np.asarray(positions, dtype=np.float32)
        times = self._time_rows(time_s, len(ids))
        if values.shape != (len(ids), 3) or not np.isfinite(values).all():
            raise ValueError("positions must be finite [selected_envs, 3] metres")
        expected = np.where(self._count[ids] == 0, 0.0, self._times[ids, -1] + OBSERVATION_DT)
        if not np.allclose(times, expected, rtol=0, atol=1e-7):
            raise ValueError("Samples must start at t=0 and follow the fixed 50 Hz clock")
        history = self._positions[ids].copy()
        history[:, :-1] = history[:, 1:]
        noise = np.array(
            [self._rngs[index].normal(0, self.noise_std, 3) for index in ids],
            dtype=np.float32,
        ).reshape(-1, 3)
        measured = values + noise
        if self.bias_std > 0.0:
            measured = measured + self._bias[ids]
        if self.ou_std > 0.0:
            step_ou = np.array(
                [self._rngs[index].normal(0.0, self.ou_std, 3) for index in ids],
                dtype=np.float32,
            ).reshape(-1, 3)
            self._ou[ids] = self._ou_decay * self._ou[ids] + self._ou_scale * step_ou
            measured = measured + self._ou[ids]
        if self.vision_delay_max_steps > 0:
            unfilled = ~self._delay_filled[ids]
            if np.any(unfilled):
                self._raw_delay_buf[ids[unfilled]] = measured[unfilled][:, None, :]
                self._delay_filled[ids[unfilled]] = True
            filled = ~unfilled
            if np.any(filled):
                f_ids = ids[filled]
                self._raw_delay_buf[f_ids, :-1] = self._raw_delay_buf[f_ids, 1:]
                self._raw_delay_buf[f_ids, -1] = measured[filled]
            delayed = self._raw_delay_buf[ids, -1 - self._vision_delay[ids]]
            history[:, -1] = delayed
        else:
            history[:, -1] = measured
        ready = self._count[ids] + 1 >= HISTORY_LENGTH
        predictions = self._apex[ids].copy()
        if np.any(ready):
            with torch.inference_mode():
                result = self.predictor(torch.from_numpy(history[ready]))
            predicted = result.detach().cpu().numpy()
            if predicted.shape != (np.count_nonzero(ready), 3) or not np.isfinite(predicted).all():
                raise ValueError("Frozen predictor returned malformed or non-finite positions")
            predictions[ready] = predicted
        self._positions[ids] = history
        self._times[ids, :-1] = self._times[ids, 1:]
        self._times[ids, -1] = times
        self._count[ids] += 1
        self._apex[ids] = predictions
        self._prediction_time[ids[ready]] = times[ready]

    def snapshot(self, time_s: float | np.ndarray) -> PaceBallObservation:
        """Read observations at the current serve-local clock, without updates."""
        times = self._time_rows(time_s, self.num_envs)
        sampled = self._count > 0
        if np.any(times[sampled] < self._times[sampled, -1] - 1e-7):
            raise ValueError("Snapshot time cannot precede the latest sample")
        ready = self._count >= HISTORY_LENGTH
        sample_age = np.where(sampled, np.maximum(0, times - self._times[:, -1]), -1)
        prediction_age = np.where(ready, np.maximum(0, times - self._prediction_time), -1)
        return PaceBallObservation(
            self._positions.copy(),
            self._times.copy(),
            self._count.copy(),
            ready,
            sample_age.astype(np.float32),
            self._apex.copy(),
            prediction_age.astype(np.float32),
        )


def build_pace_observations(
    joint_positions: np.ndarray,
    joint_velocities: np.ndarray,
    previous_actions: np.ndarray,
    ball: PaceBallObservation,
    privileged: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble 43 Actor fields and separate task-selected Critic privileges.

    Actor order: q[7], dq[7], previous raw policy action[7], oldest-to-newest
    noisy positions[15], apex[3], capped sample fraction, history_ready,
    sample_age_s, prediction_age_s. q uses metres for the rail and radians for
    arm joints; all positions are in the fixed table frame. No privileged
    value changes Actor fields. The Critic contains this exact Actor condition
    followed by the caller's privileged fields; their schema belongs to the
    task, not the sensor. This does not change PPO itself.
    """
    rows = len(ball.sample_count)
    robot_fields = [
        np.asarray(values, dtype=np.float32)
        for values in (joint_positions, joint_velocities, previous_actions)
    ]
    if any(values.shape != (rows, 7) for values in robot_fields):
        raise ValueError("Robot fields must each have seven controlled joints/actions")
    privilege = np.asarray(privileged, dtype=np.float32)
    if privilege.ndim != 2 or privilege.shape[0] != rows:
        raise ValueError("privileged must be [num_envs, privileged_dim]")
    actor = np.concatenate(
        [
            *robot_fields,
            ball.positions.reshape(rows, HISTORY_LENGTH * 3),
            ball.apex_prediction,
            (np.minimum(ball.sample_count, HISTORY_LENGTH) / HISTORY_LENGTH)[:, None],
            ball.history_ready[:, None],
            ball.sample_age_s[:, None],
            ball.prediction_age_s[:, None],
        ],
        axis=1,
    ).astype(np.float32)
    if not np.isfinite(actor).all() or not np.isfinite(privilege).all():
        raise ValueError("Actor and Critic observations must be finite")
    return {"obs": actor, "critic": np.concatenate([actor, privilege], axis=1)}
