"""Explicit69/94 profile: frozen plane predictions for the learned increment."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from unilab.tasks.manipulation.table_tennis.ball_plane_predictor import load_plane_predictor
from unilab.tasks.manipulation.table_tennis.pace_phase import phase_observations

PLANE_X = -1.5300010442733765
PREDICTOR_SHA256 = "bd3d7a6357ff43bda23653f352e0df498473233a816d4b7804e31b1a8a362269"
PREDICTOR_PATH = (
    Path(__file__).resolve().parents[6] / "runs/ball_plane_predictor_20261030/ball_plane_mlp.pt"
)


@lru_cache(maxsize=1)
def frozen_plane_predictor():
    """Load once during observation-manager initialization, preserving PPO RNG."""
    if hashlib.sha256(PREDICTOR_PATH.read_bytes()).hexdigest() != PREDICTOR_SHA256:
        raise ValueError("Plane predictor SHA differs from this explicit observation profile")
    with torch.random.fork_rng(devices=[]):
        model, plane = load_plane_predictor(PREDICTOR_PATH)
    if abs(plane - PLANE_X) > 1e-9:
        raise ValueError("Plane coordinate differs from this observation profile")
    return model.requires_grad_(False)


def plane_arrival_cues(inputs, predictor):
    """Return time and relative y/z at the fixed plane, not actual contact truth."""
    x = np.asarray(inputs, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 64:
        raise ValueError("Plane cues require the unchanged64-field prefix")
    result = np.zeros((len(x), 4), dtype=np.float32)
    eligible = (
        np.isfinite(x).all(axis=1) & (x[:, 40] > 0.5) & (x[:, 61] < -0.5) & (x[:, 33] > PLANE_X)
    )
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return result
    histories = x[ids, 21:36].reshape(-1, 5, 3)
    with torch.inference_mode():
        predicted = predictor(torch.from_numpy(histories)).cpu().numpy()
    if predicted.shape != (len(ids), 3) or not np.isfinite(predicted).all():
        raise RuntimeError("Invalid frozen plane-predictor output")
    time = predicted[:, 2]
    valid = (time > 0) & (time <= 0.6)
    gap = predicted[:, :2] - (x[ids, 50:52] + x[ids, 56:58] * time[:, None])
    values = np.column_stack((time / 0.6, gap / 0.5))
    result[ids[valid], :3] = np.clip(values[valid], -1, 1)
    result[ids[valid], 3] = 1
    return result


def plane_arrival_observations(env):
    base = phase_observations(env)
    prefix = base["obs"][:, :64]
    cues = plane_arrival_cues(prefix, frozen_plane_predictor())
    actor = np.concatenate((prefix, cues, base["obs"][:, 64:65]), axis=1)
    return {"obs": actor, "critic": np.concatenate((actor, base["critic"][:, 65:]), axis=1)}


def pace_plane_arrival_actor(env):
    return plane_arrival_observations(env)["obs"]


def pace_plane_arrival_critic(env):
    return plane_arrival_observations(env)["critic"]
