"""Observed incoming-ball attention; all seven actions remain PPO-owned."""

from __future__ import annotations

import numpy as np

from unilab.tasks.manipulation.table_tennis.pace_env import _observations_with_ball_slope


def incoming_attention(
    observations: dict[str, np.ndarray], *, consistent_window: bool = False
) -> dict[str, np.ndarray]:
    """Withdraw ball hints when the five-frame observed trend is not incoming.

    The -0.5 m/s threshold separates the current 3-5 m/s incoming trajectories
    from stationary/outgoing tracks, well above the 5 mm window noise scale.
    No contact, success, simulator velocity, launch clock or hidden phase is used.
    Sampling continues, so a subsequent incoming trend immediately restores hints.
    """
    actor = observations["obs"].copy()
    withdraw = (actor[:, 40] > 0.5) & (actor[:, 61] >= -0.5)
    if consistent_window:
        positions = actor[:, 21:36].reshape(-1, 5, 3)
        incoming_segments = np.all(np.diff(positions[:, :, 0], axis=1) < -0.5 * 0.02, axis=1)
        withdraw = (actor[:, 40] > 0.5) & ~incoming_segments
    actor[withdraw, 21:43] = 0.0
    actor[withdraw, 41:43] = -1.0
    actor[withdraw, 61:64] = 0.0
    critic = observations["critic"].copy()
    critic[:, :64] = actor
    return {"obs": actor, "critic": critic}


def pace_attention_actor(env) -> np.ndarray:
    return incoming_attention(_observations_with_ball_slope(env))["obs"]


def pace_attention_critic(env) -> np.ndarray:
    return incoming_attention(_observations_with_ball_slope(env))["critic"]


def pace_consistent_actor(env) -> np.ndarray:
    return incoming_attention(_observations_with_ball_slope(env), consistent_window=True)["obs"]


def pace_consistent_critic(env) -> np.ndarray:
    return incoming_attention(_observations_with_ball_slope(env), consistent_window=True)["critic"]
