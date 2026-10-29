"""Frozen-policy continuous-feed probe; never used by the training registry.

Only a newly issued independent ball is reset. Robot state, action targets,
previous raw actions, and accumulated safety feedback survive between balls.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from unilab.tasks.manipulation.table_tennis.pace_env import PaceReturnInterfaceEnv
from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv


def continuity_done(env: ContinuousFeedEnv) -> np.ndarray:
    return np.asarray([len(rows) >= env.ball_limit for rows in env.ball_records])


def feed_clock(env: ContinuousFeedEnv, env_ids=None) -> None:
    del env_ids
    env.advance_feed()


class ContinuousFeedEnv(PaceReturnEnv):
    """Keep the robot running across fixed two-second independent feeds."""

    ball_limit = 10
    feed_steps = 100

    def __init__(self, cfg, backend, num_envs, predictor):
        self.ball_records = [[] for _ in range(num_envs)]
        self.ball_number = np.zeros(num_envs, dtype=int)
        self.ball_recorded = np.zeros(num_envs, dtype=bool)
        self.launches = [{} for _ in range(num_envs)]
        self.continuity_checks = []
        super().__init__(cfg, backend, num_envs, predictor)

    def _capture_launch(self, ids):
        position = self.scene["ball"].data.root_link_pos_w
        velocity = self.scene["ball"].data.root_link_lin_vel_w
        for i in ids:
            self.launches[i] = {"position": position[i].tolist(), "velocity": velocity[i].tolist()}

    def _on_reset_state_committed(self, env_ids):
        super()._on_reset_state_committed(env_ids)
        for i in env_ids:
            self.ball_records[i] = []
        self.ball_number[env_ids] = 0
        self.ball_recorded[env_ids] = False
        self._capture_launch(env_ids)

    def record_ball(self, i, deadline=False):
        if self.ball_recorded[i]:
            return
        tracker = self.return_trackers[i]
        self.ball_records[i].append(
            {
                "ball": int(self.ball_number[i]),
                "launch": self.launches[i],
                "success": bool(tracker.success),
                "failure": "feed_deadline" if deadline else tracker.failure_reason,
                "events": [asdict(event) for event in tracker.events],
                "robot_q": self.scene["robot"].data.joint_pos[i].tolist(),
                "robot_dq": self.scene["robot"].data.joint_vel[i].tolist(),
            }
        )
        self.ball_recorded[i] = True

    def _observe_physics(self, backend):
        super()._observe_physics(backend)
        for i, tracker in enumerate(self.return_trackers):
            if tracker.done:
                self.record_ball(i)

    def advance_feed(self):
        due = np.flatnonzero(
            (self.episode_length_buf > 0)
            & (self.episode_length_buf % self.feed_steps == 0)
            & (self.ball_number < self.ball_limit - 1)
            & ~self.reset_buf
        )
        if not len(due):
            return
        for i in due:
            if not self.ball_recorded[i]:
                self.record_ball(i, deadline=True)
        robot = self.scene["robot"].data
        before = [
            robot.joint_pos.copy(),
            robot.joint_vel.copy(),
            self.action_manager.action.copy(),
            self.action_manager.get_term("arm").target.copy(),
            self.robot_feedback.sample_count.copy(),
            self.robot_feedback.safety_latched.copy(),
        ]
        # Do not apply the reset event mode: it also resets the entire scene.
        launch = self.event_manager.get_term_cfg("launch")
        with self._reset_state.scoped(due):
            launch.func(self, due, **launch.params)
            # Legacy transactions initialize unspecified columns from defaults.
            # Stage the measured state unchanged, so issuing a ball cannot
            # restore the robot's home pose. No integration occurs here.
            self.scene["robot"].write_joint_state_to_sim(
                before[0][due], before[1][due], env_ids=due
            )
        self.scene._invalidate_state_reads()
        PaceReturnInterfaceEnv._on_reset_state_committed(self, due)
        self._reset_ball_return_state(due)
        self.ball_number[due] += 1
        self.ball_recorded[due] = False
        self._capture_launch(due)
        after = [
            robot.joint_pos.copy(),
            robot.joint_vel.copy(),
            self.action_manager.action.copy(),
            self.action_manager.get_term("arm").target.copy(),
            self.robot_feedback.sample_count.copy(),
            self.robot_feedback.safety_latched.copy(),
        ]
        equal = [bool(np.array_equal(a, b)) for a, b in zip(before, after, strict=True)]
        self.continuity_checks.append({"step": int(self.episode_length_buf[0]), "equal": equal})
        if not all(equal):
            differences = [
                float(np.max(np.abs(a.astype(float) - b.astype(float))))
                for a, b in zip(before, after, strict=True)
            ]
            raise RuntimeError(
                f"Independent-ball launch changed robot or control memory: equal={equal}, differences={differences}"
            )
