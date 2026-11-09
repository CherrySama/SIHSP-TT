"""Observed direction-order memory; no contact truth or action generation."""

from __future__ import annotations

import numpy as np

from unilab.tasks.manipulation.table_tennis.pace_observations import history_linear_slope


class ObservedReturnPhase:
    def __init__(self, num_envs):
        self.outgoing_seen = np.zeros(num_envs, dtype=bool)
        self.return_seen = np.zeros(num_envs, dtype=bool)

    def reset(self, env_ids):
        self.outgoing_seen[env_ids] = False
        self.return_seen[env_ids] = False

    def observe(self, snapshot):
        vx = history_linear_slope(snapshot.positions, snapshot.history_ready)[:, 0]
        # A net reflection must not be mistaken for an opponent-side return.
        opponent_side = snapshot.positions[:, -1, 0] > 0.5
        self.return_seen |= (
            self.outgoing_seen & snapshot.history_ready & opponent_side & (vx < -0.5)
        )
        self.outgoing_seen |= snapshot.history_ready & opponent_side & (vx > 0.5)


def phase_observations(env):
    from unilab.tasks.manipulation.table_tennis.pace_attention import incoming_attention
    from unilab.tasks.manipulation.table_tennis.pace_env import _observations_with_ball_slope

    base = incoming_attention(_observations_with_ball_slope(env))
    flag = env.observed_return_phase.return_seen.astype(np.float32)[:, None]
    actor = np.concatenate((base["obs"], flag), axis=1)
    return {"obs": actor, "critic": np.concatenate((actor, base["critic"][:, 64:]), axis=1)}


def pace_phase_actor(env):
    return phase_observations(env)["obs"]


def pace_phase_critic(env):
    return phase_observations(env)["critic"]
