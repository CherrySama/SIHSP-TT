"""Bounded continuous-feed research with PPO-owned post-strike recovery."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import cast

import numpy as np

from unilab.tasks.manipulation.table_tennis.pace_actions import (
    PaceArmPositionActionCfg,
    PaceRailPositionActionCfg,
)
from unilab.tasks.manipulation.table_tennis.pace_continuity import ContinuousFeedEnv


def release_speed_cost(env: RecoveryFeedEnv) -> np.ndarray:
    """Bounded post-release cost; reference units are m/s and rad/s, not ratings."""
    scale = np.asarray([0.75, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    velocity = env.scene["robot"].data.joint_vel
    released = np.asarray([t.outgoing_state is not None for t in env.return_trackers])
    rate = np.mean(np.minimum((velocity / scale) ** 2, 1.0), axis=1) * released
    budget = np.minimum(rate * env.step_dt, np.maximum(0.0, 0.5 - env.speed_cost_used))
    env.speed_cost_used += budget
    return -budget / env.step_dt


def ready_pose_score(env, rail_target: float | None = None) -> np.ndarray:
    """Compare all seven axes in units of their respective action scales."""
    rail = cast(PaceRailPositionActionCfg, env.training_cfg.actions["rail"])
    arm = cast(PaceArmPositionActionCfg, env.training_cfg.actions["arm"])
    scale = np.asarray([rail.scale, *np.broadcast_to(arm.scale, (6,))])
    target = env.nominal_joint_position.copy()
    if rail_target is not None:
        target[0] = rail_target
    error = (env.scene["robot"].data.joint_pos - target) / scale
    return np.exp(-np.mean(error**2, axis=1))


def soft_ready(env: ContinuousFeedEnv) -> np.ndarray:
    """A bounded posture rate after real release; a new feed removes the gate."""
    released = np.asarray([t.outgoing_state is not None for t in env.return_trackers])
    return ready_pose_score(env) * released


class RecoveryFeedEnv(ContinuousFeedEnv):
    """Training variant: bounded evidence and group-wide reward accounting."""

    ball_limit = 5

    def __init__(self, cfg, backend, num_envs, predictor):
        self.speed_cost_used = np.zeros(num_envs)
        self.rollout_steps = 0
        self.rollout_rewards = Counter()
        self.rollout_events = Counter()
        self.rollout_groups = []
        super().__init__(cfg, backend, num_envs, predictor)

    def _reset_ball_return_state(self, env_ids):
        super()._reset_ball_return_state(env_ids)
        self.speed_cost_used[env_ids] = 0.0

    def drain_rollout_statistics(self):
        """Drain only update totals; ongoing group budgets survive this boundary."""
        result = {
            "environment_steps": self.rollout_steps,
            "reward_budgets": dict(self.rollout_rewards),
            "event_counts": dict(self.rollout_events),
            "completed_groups": self.rollout_groups,
        }
        self.rollout_steps = 0
        self.rollout_rewards = Counter()
        self.rollout_events = Counter()
        self.rollout_groups = []
        return result

    def advance_feed(self):
        totals = self.reward_contributions.copy()
        numbers = self.ball_number.copy()
        super().advance_feed()
        changed = self.ball_number != numbers
        # The independent-ball reset clears ball diagnostics; reward budgets
        # for training/logging belong to the whole group instead.
        self.reward_contributions[changed] = totals[changed]
        del self.continuity_checks[: -self.num_envs]

    def pace_observations(self):
        observations = super().pace_observations()
        # The 43-field base Actor precedes 12 base privileges; remaining time
        # is privilege 11. FK/target/slope wrappers subsequently insert fields.
        observations["critic"][:, 43 + 11] = np.maximum(
            0.0, self.max_episode_length_s - self.episode_length_buf * self.step_dt
        )
        return observations

    def update_state(self, state):
        state = super().update_state(state)
        self.rollout_steps += self.num_envs
        for name in self.reward_manager.active_terms:
            self.rollout_rewards[name] += (
                state.info["log"][f"reward/{name}"] * self.num_envs * self.step_dt
            )
        self.rollout_events.update(
            event.kind for events in self.step_return_events for event in events
        )
        finished = np.flatnonzero(state.terminated | state.truncated)
        if len(finished):
            for i in finished:
                if not self.ball_recorded[i]:
                    self.record_ball(i, deadline=True)
                    if self.robot_feedback.safety_latched[i]:
                        self.ball_records[i][-1]["failure"] = "robot_safety"
            rows = [self.ball_records[i] for i in finished]
            for i in finished:
                streak = longest = 0
                for record in self.ball_records[i]:
                    streak = streak + 1 if record["success"] else 0
                    longest = max(longest, streak)
                self.rollout_groups.append(
                    {
                        "records": deepcopy(self.ball_records[i]),
                        "longest_streak": longest,
                        "safety": bool(self.robot_feedback.safety_latched[i]),
                        "timeout": bool(self.termination_manager.get_term("deadline")[i]),
                        "steps": int(self.episode_length_buf[i]),
                        "reward_budgets": dict(
                            zip(
                                self.reward_manager.active_terms,
                                self.reward_contributions[i].tolist(),
                                strict=True,
                            )
                        ),
                    }
                )
            state.info["log"]["continuity/legal_returns"] = float(
                np.mean([sum(r["success"] for r in group) for group in rows])
            )
            state.info["log"]["continuity/balls_issued"] = float(np.mean([len(g) for g in rows]))
            state.info["log"]["continuity/safety"] = float(
                np.mean(self.robot_feedback.safety_latched[finished])
            )
        return state
