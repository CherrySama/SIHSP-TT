"""Explicit first-preparation observation profile; all seven commands are PPO-owned."""

import numpy as np

from unilab.tasks.manipulation.table_tennis.pace_observations import history_linear_slope
from unilab.tasks.manipulation.table_tennis.pace_opponent import PhysicalRallyTrainingEnv
from unilab.tasks.manipulation.table_tennis.pace_phase import ObservedReturnPhase
from unilab.tasks.manipulation.table_tennis.pace_plane_observations import (
    plane_arrival_observations,
)
from unilab.tasks.manipulation.table_tennis.pace_recovery import ready_pose_score


class ObservedPreparationPhase(ObservedReturnPhase):
    def __init__(self, num_envs):
        super().__init__(num_envs)
        self.incoming_seen = np.zeros(num_envs, dtype=bool)
        self.outgoing_count = np.zeros(num_envs, dtype=np.int64)
        self.preparation_seen = np.zeros(num_envs, dtype=bool)

    def reset(self, env_ids):
        super().reset(env_ids)
        self.incoming_seen[env_ids] = False
        self.outgoing_count[env_ids] = 0
        self.preparation_seen[env_ids] = False

    def observe(self, snapshot):
        vx = history_linear_slope(snapshot.positions, snapshot.history_ready)[:, 0]
        self.incoming_seen |= snapshot.history_ready & (vx < -0.5)
        outward = (
            self.incoming_seen
            & snapshot.history_ready
            & (vx > 0.5)
            & (snapshot.positions[:, -1, 0] < 0)
        )
        self.outgoing_count = np.where(outward, self.outgoing_count + 1, 0)
        self.preparation_seen |= self.outgoing_count >= 2
        super().observe(snapshot)

    @property
    def preparation_active(self):
        return self.preparation_seen & ~self.return_seen


def preparation_observations(env):
    original = plane_arrival_observations(env)
    flag = env.observed_return_phase.preparation_active.astype(np.float32)[:, None]
    actor = np.concatenate((original["obs"], flag), axis=1)
    return {"obs": actor, "critic": np.concatenate((actor, original["critic"][:, 69:]), axis=1)}


def pace_preparation_actor(env):
    return preparation_observations(env)["obs"]


def pace_preparation_critic(env):
    return preparation_observations(env)["critic"]


def preparation_soft_ready(env):
    """Reward nominal arm posture and the rail midpoint during preparation."""
    return ready_pose_score(env, rail_target=0.0) * env.observed_return_phase.preparation_active


class PreparationTrainingEnv(PhysicalRallyTrainingEnv):
    observed_phase_type = ObservedPreparationPhase

    def __init__(self, *args, stop_on_safety=False, **kwargs):
        self.preparation_steps = 0
        self.stop_on_safety = stop_on_safety
        super().__init__(*args, **kwargs)

    def apply_action(self, actions, state):
        self.preparation_steps += int(np.count_nonzero(state.obs["obs"][:, 69]))
        return super().apply_action(actions, state)

    def drain_rollout_statistics(self):
        result = super().drain_rollout_statistics()
        result["preparation_steps"] = self.preparation_steps
        self.preparation_steps = 0
        return result

    def update_state(self, state):
        result = super().update_state(state)
        if self.stop_on_safety and any(g["safety"] for g in self.rollout_groups):
            raise RuntimeError("Safety termination: stop preparation pilot without replacement")
        return result
