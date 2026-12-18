"""Continuous multi-ball feed environments preserving robot and command state.

Only newly issued balls are staged. Robot joint state, action targets,
previous raw actions, and accumulated safety feedback survive between balls.
"""

from __future__ import annotations

from dataclasses import asdict
from numbers import Real
from typing import TYPE_CHECKING, cast

import numpy as np

from unilab.managers import ManagerTermBase, ManagerTermBaseCfg
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    BallLaunch,
    BallLauncherCfg,
    DirectFeedLauncherCfg,
    load_pace_short_feed,
    resolve_env_ids,
    sample_ball_launch,
)
from unilab.tasks.manipulation.table_tennis.pace_env import PaceReturnInterfaceEnv
from unilab.tasks.manipulation.table_tennis.pace_reference import (
    FastIncomingReference,
    PaceIncomingReference,
)
from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv, PaceReturnEnvCfg

if TYPE_CHECKING:
    from unisim.backend.base import SimBackend

    from unilab.base.entity import Entity
    from unilab.base.np_env import NpEnvState


class LegalFeedExhaustedError(RuntimeError):
    """The allowed draws did not produce a legal incoming ball."""


def sample_legal_pace_short_launch(
    rng: np.random.Generator,
    launcher_cfg: DirectFeedLauncherCfg,
    reference: PaceIncomingReference,
    *,
    max_attempts: int = 32,
) -> BallLaunch:
    """Select the first physically legal PACE Short draw without conditioning on the robot."""
    if not isinstance(launcher_cfg, DirectFeedLauncherCfg):
        raise TypeError("Legal PACE Short sampling requires a DirectFeedLauncherCfg")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")
    reasons: set[str] = set()
    for _ in range(max_attempts):
        launch = sample_ball_launch(rng, launcher_cfg)
        x, y, _ = launch.position
        vx, vy, _ = launch.linear_velocity
        crossing_y = y - x * vy / vx
        if x <= 0 or abs(crossing_y) > (
            BallLauncherCfg.table_half_width - BallLauncherCfg.ball_radius
        ):
            reasons.add("outside_net_span")
            continue
        result = reference.predict(
            np.asarray([launch.position], dtype=np.float64),
            np.asarray([launch.linear_velocity], dtype=np.float64),
        )
        if result.valid[0]:
            return launch
        reasons.add(result.reason[0] or "invalid_reference")
    raise LegalFeedExhaustedError(
        f"No legal PACE Short feed in {max_attempts} draws ({', '.join(sorted(reasons))})"
    )


def sample_in_place_opponent_return(
    rng: np.random.Generator,
    origin_position: np.ndarray,
    launcher_cfg: DirectFeedLauncherCfg,
    reference: PaceIncomingReference | FastIncomingReference,
    *,
    max_attempts: int = 32,
) -> BallLaunch:
    """Return the ball in-place from its exact arrival position without teleportation.

    Solves a drag-compensated legal return velocity from ``origin_position`` toward
    the robot's half-table bounce zone and validates it through ``reference``.
    Falls back to ``sample_legal_pace_short_launch`` only if the arrival point is
    physically unable to clear the net.
    """
    pos0 = np.asarray(origin_position, dtype=np.float64).reshape(3)
    x0, y0, z0 = float(pos0[0]), float(pos0[1]), float(pos0[2])
    if x0 > 0.05 and z0 > 0.2:
        max_y = BallLauncherCfg.table_half_width - BallLauncherCfg.ball_radius
        z_bounce = 0.76 + BallLauncherCfg.ball_radius
        for attempt in range(max_attempts):
            xb = float(rng.uniform(-1.02, -0.58))
            yb = float(rng.uniform(-0.48, 0.48))
            t_low, t_high = (0.40, 0.50) if attempt < 16 else (0.36, 0.58)
            flight_t = float(rng.uniform(t_low, t_high))
            vx = 1.13 * (xb - x0) / flight_t
            vy = 1.13 * (yb - y0) / flight_t
            vz = 1.08 * (z_bounce - z0 + 0.5 * 9.81 * flight_t * flight_t) / flight_t
            crossing_y = y0 - x0 * vy / vx
            if abs(crossing_y) > max_y:
                continue
            result = reference.predict(
                np.asarray([[x0, y0, z0]], dtype=np.float64),
                np.asarray([[vx, vy, vz]], dtype=np.float64),
            )
            if result.valid[0]:
                bp = result.bounce_position[0]
                return BallLaunch(
                    position=(x0, y0, z0),
                    linear_velocity=(vx, vy, vz),
                    bounce_position=(float(bp[0]), float(bp[1]), float(bp[2])),
                    bounce_time=float(result.bounce_time[0]),
                )
    return sample_legal_pace_short_launch(rng, launcher_cfg, reference, max_attempts=max_attempts)


class PaceLegalBallLauncher(ManagerTermBase):
    """Launch physically validated PACE Short balls (100% legal incoming distribution)."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: PaceReturnEnv):
        super().__init__(env)
        if set(cfg.params) - {"launcher_cfg", "focus_probability"}:
            raise ValueError("Unsupported PaceLegalBallLauncher parameter")
        probability = cfg.params.get("focus_probability", 0.0)
        if (
            isinstance(probability, bool)
            or not isinstance(probability, Real)
            or not np.isfinite(probability)
            or probability != 0
        ):
            raise ValueError("Only the independent feed (focus_probability=0) is supported")
        launcher = cfg.params.get("launcher_cfg")
        if launcher is None:
            launcher, _ = load_pace_short_feed()
        if not isinstance(launcher, DirectFeedLauncherCfg):
            raise TypeError("PaceLegalBallLauncher launcher_cfg must be DirectFeedLauncherCfg")
        self._launcher = launcher
        self._ball = SceneEntityCfg("ball")

    def __call__(
        self,
        env: PaceReturnEnv,
        env_ids: np.ndarray | None,
        launcher_cfg: DirectFeedLauncherCfg | None = None,
        focus_probability: float = 0.0,
    ) -> None:
        del launcher_cfg, focus_probability
        assert env.reference_backend is not None
        ids = resolve_env_ids(env, env_ids)
        asset = cast("Entity", env.scene[self._ball.name])
        root_states = np.array(asset.data.default_root_state[ids], copy=True)
        if isinstance(env.reference_backend, FastIncomingReference) and len(ids) > 1:
            n = len(ids)
            pending = np.arange(n, dtype=np.intp)
            positions = np.empty((n, 3), dtype=np.float64)
            velocities = np.empty((n, 3), dtype=np.float64)
            max_y = BallLauncherCfg.table_half_width - BallLauncherCfg.ball_radius
            for _ in range(32):
                if not len(pending):
                    break
                cand_p = np.empty((len(pending), 3), dtype=np.float64)
                cand_v = np.empty((len(pending), 3), dtype=np.float64)
                for k in range(len(pending)):
                    draw = sample_ball_launch(env.rng, self._launcher)
                    cand_p[k] = draw.position
                    cand_v[k] = draw.linear_velocity
                crossing_y = cand_p[:, 1] - cand_p[:, 0] * cand_v[:, 1] / cand_v[:, 0]
                span_ok = (cand_p[:, 0] > 0.0) & (np.abs(crossing_y) <= max_y)
                ref = env.reference_backend.predict(cand_p, cand_v)
                ok = span_ok & ref.valid
                if np.any(ok):
                    accepted = pending[ok]
                    positions[accepted] = cand_p[ok]
                    velocities[accepted] = cand_v[ok]
                pending = pending[~ok]
            if len(pending):
                raise LegalFeedExhaustedError(
                    f"No legal PACE Short feed in 32 batched draws ({len(pending)} remaining)"
                )
            root_states[:, :3] = positions + env.scene.env_origins[ids]
            root_states[:, 7:10] = velocities
            root_states[:, 10:13] = 0.0
        else:
            for row, env_id in enumerate(ids):
                launch = sample_legal_pace_short_launch(
                    env.rng, self._launcher, env.reference_backend
                )
                root_states[row, :3] = launch.position
                root_states[row, :3] += env.scene.env_origins[env_id]
                root_states[row, 7:10] = launch.linear_velocity
                root_states[row, 10:13] = 0.0
        asset.write_root_state_to_sim(root_states, env_ids=ids)


def continuity_done(env: ContinuousFeedEnv) -> np.ndarray:
    return np.asarray([len(rows) >= env.ball_limit for rows in env.ball_records])


def rally_done(env: ContinuousRallyEnv) -> np.ndarray:
    return np.asarray(
        [
            (tracker.done and not tracker.success)
            or bool(env.serve_timeout[i])
            or len(env.ball_records[i]) >= env.ball_limit
            for i, tracker in enumerate(env.return_trackers)
        ],
        dtype=bool,
    )


def feed_clock(env: ContinuousFeedEnv, env_ids=None) -> None:
    del env_ids
    env.advance_feed()


class ContinuousFeedEnv(PaceReturnEnv):
    """Keep the robot running across fixed two-second independent feeds."""

    ball_limit = 10
    feed_steps = 100

    def __init__(self, cfg: PaceReturnEnvCfg, backend: SimBackend, num_envs: int, predictor):
        self.ball_records: list[list[dict]] = [[] for _ in range(num_envs)]
        self.ball_number = np.zeros(num_envs, dtype=int)
        self.ball_recorded = np.zeros(num_envs, dtype=bool)
        self.launches: list[dict] = [{} for _ in range(num_envs)]
        self.continuity_checks: list[dict] = []
        super().__init__(cfg, backend, num_envs, predictor)

    def _capture_launch(self, ids: np.ndarray) -> None:
        position = self.scene["ball"].data.root_link_pos_w
        velocity = self.scene["ball"].data.root_link_lin_vel_w
        for i in ids:
            self.launches[i] = {"position": position[i].tolist(), "velocity": velocity[i].tolist()}

    def _on_reset_state_committed(self, env_ids: np.ndarray) -> None:
        super()._on_reset_state_committed(env_ids)
        for i in env_ids:
            self.ball_records[i] = []
        self.ball_number[env_ids] = 0
        self.ball_recorded[env_ids] = False
        self._capture_launch(env_ids)

    def record_ball(self, i: int, deadline: bool = False) -> None:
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

    def _observe_physics(self, backend: SimBackend, *, substeps: int = 1) -> None:
        super()._observe_physics(backend, substeps=substeps)
        for i, tracker in enumerate(self.return_trackers):
            if tracker.done and not self.ball_recorded[i]:
                self.record_ball(i)

    def advance_feed(self) -> None:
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
        launch = self.event_manager.get_term_cfg("launch")
        self._replace_ball(due, lambda: launch.func(self, due, **launch.params))
        PaceReturnInterfaceEnv._on_reset_state_committed(self, due)
        self._start_next_ball(due)

    def _replace_ball(self, due: np.ndarray, stage_ball) -> None:
        robot = self.scene["robot"].data
        before = [
            robot.joint_pos.copy(),
            robot.joint_vel.copy(),
            self.action_manager.action.copy(),
            self.action_manager.get_term("arm").target.copy(),
            self.action_manager.get_term("rail").target.copy(),
            self.robot_feedback.sample_count.copy(),
            self.robot_feedback.safety_latched.copy(),
            self.action_manager.prev_action.copy(),
            self.robot_feedback.previous_velocity.copy(),
        ]
        # Do not apply the reset event mode: it also resets the entire scene.
        with self._reset_state.scoped(due):
            stage_ball()
            # Legacy transactions initialize unspecified columns from defaults.
            # Stage the measured state unchanged, so issuing a ball cannot
            # restore the robot's home pose. No integration occurs here.
            self.scene["robot"].write_joint_state_to_sim(
                before[0][due], before[1][due], env_ids=due
            )
        self.scene._invalidate_state_reads()
        after = [
            robot.joint_pos.copy(),
            robot.joint_vel.copy(),
            self.action_manager.action.copy(),
            self.action_manager.get_term("arm").target.copy(),
            self.action_manager.get_term("rail").target.copy(),
            self.robot_feedback.sample_count.copy(),
            self.robot_feedback.safety_latched.copy(),
            self.action_manager.prev_action.copy(),
            self.robot_feedback.previous_velocity.copy(),
        ]
        equal = [bool(np.array_equal(a, b)) for a, b in zip(before, after, strict=True)]
        if len(self.continuity_checks) >= 64:
            del self.continuity_checks[:-63]
        self.continuity_checks.append({"step": int(self.episode_length_buf[0]), "equal": equal})
        if not all(equal):
            differences = [
                float(np.max(np.abs(a.astype(float) - b.astype(float))))
                for a, b in zip(before, after, strict=True)
            ]
            raise RuntimeError(
                f"Independent-ball launch changed robot or control memory: equal={equal}, differences={differences}"
            )

    def _start_next_ball(self, due: np.ndarray) -> None:
        self._reset_ball_return_state(due)
        self.ball_number[due] += 1
        self.ball_recorded[due] = False
        self._capture_launch(due)


class ContinuousRallyEnv(ContinuousFeedEnv):
    """Event-driven 100%-return rally using the calibrated PACE Short feed baseline.

    After a legal bounce on the opponent's half-table, the ball continues its real
    rebound until it reaches the opponent strike plane (``x >= 1.35 m``) or exits
    the sideline (or reaches ``post_bounce_dwell_cap_s``). At the next control
    boundary, the feeder launches the next validated PACE Short ball while
    preserving all robot joint states, targets, and safety history.
    """

    opponent_strike_x = 1.35
    post_bounce_dwell_cap_s = 0.35

    def __init__(self, cfg: PaceReturnEnvCfg, backend: SimBackend, num_envs: int, predictor):
        self.ball_limit = int(cfg.ball_limit)
        self.pending_feed = np.zeros(num_envs, dtype=bool)
        self.serve_timeout = np.zeros(num_envs, dtype=bool)
        self.step_rally_completed = np.zeros(num_envs, dtype=bool)
        self._completion_awarded = np.zeros(num_envs, dtype=bool)
        self._opponent_bounce_time = np.full(num_envs, -1.0)
        self._fallback_launcher_cfg: DirectFeedLauncherCfg | None = None
        self._recent_legal_returns: list[int] = []
        self._recent_completed: list[bool] = []
        super().__init__(cfg, backend, num_envs, predictor)

    def _on_reset_state_committed(self, env_ids: np.ndarray) -> None:
        super()._on_reset_state_committed(env_ids)
        self.pending_feed[env_ids] = False
        self.serve_timeout[env_ids] = False
        self.step_rally_completed[env_ids] = False
        self._completion_awarded[env_ids] = False
        self._opponent_bounce_time[env_ids] = -1.0

    def apply_action(self, actions: np.ndarray, state: NpEnvState) -> np.ndarray:
        self.step_rally_completed[:] = False
        return super().apply_action(actions, state)

    def _observe_physics(self, backend: SimBackend, *, substeps: int = 1) -> None:
        super()._observe_physics(backend, substeps=substeps)
        now_all = self.physics_substeps * self.physics_dt
        serve_limit = (self._cfg.serve_horizon_s or 2.0) + 0.5
        succeeded = [
            i
            for i, tracker in enumerate(self.return_trackers)
            if tracker.success and not self.pending_feed[i]
        ]
        over_limit = np.flatnonzero(~self.serve_timeout & (now_all >= serve_limit))
        timed_out = [int(i) for i in over_limit if not self.return_trackers[int(i)].done]
        if not succeeded and not timed_out:
            return
        positions = self.scene["ball"].data.root_link_pos_w
        origins = self.scene.env_origins
        for i in succeeded:
            now = float(now_all[i])
            if self._opponent_bounce_time[i] < 0.0:
                self._opponent_bounce_time[i] = now
            if len(self.ball_records[i]) >= self.ball_limit:
                if not self._completion_awarded[i]:
                    self.step_rally_completed[i] = True
                    self._completion_awarded[i] = True
                continue
            tracker = self.return_trackers[i]
            pos = positions[i] - origins[i]
            rebounded = pos[2] >= tracker.table_z + tracker.ball_radius + 0.02
            reached_strike_zone = rebounded and (
                pos[0] >= self.opponent_strike_x or abs(pos[1]) >= tracker.table_half_width
            )
            dwell_reached = (
                now - self._opponent_bounce_time[i]
            ) >= self.post_bounce_dwell_cap_s
            if reached_strike_zone or dwell_reached:
                self.pending_feed[i] = True
        if timed_out:
            velocities = self.scene["ball"].data.root_link_lin_vel_w
            for i in timed_out:
                now = float(now_all[i])
                self.serve_timeout[i] = True
                pos = tuple(float(v) for v in (positions[i] - origins[i]))
                vel = tuple(float(v) for v in velocities[i])
                tracker = self.return_trackers[i]
                tracker._fail("serve_timeout", now, pos, vel)
                self.step_return_events[i].append(tracker.events[-1])
                self.record_ball(i, deadline=True)

    def _stage_in_place_return(
        self,
        due: np.ndarray,
        arrival_positions: np.ndarray,
        launcher_cfg: DirectFeedLauncherCfg,
    ) -> None:
        assert self.reference_backend is not None
        asset = cast("Entity", self.scene["ball"])
        root_states = np.array(asset.data.default_root_state[due], copy=True)
        if isinstance(self.reference_backend, FastIncomingReference) and len(due) > 1:
            n = len(due)
            pos0 = np.asarray(arrival_positions, dtype=np.float64)
            positions = pos0.copy()
            velocities = np.empty((n, 3), dtype=np.float64)
            valid_origin = (pos0[:, 0] > 0.05) & (pos0[:, 2] > 0.2)
            pending = np.flatnonzero(valid_origin)
            max_y = BallLauncherCfg.table_half_width - BallLauncherCfg.ball_radius
            z_bounce = 0.76 + BallLauncherCfg.ball_radius
            for attempt in range(32):
                if not len(pending):
                    break
                m = len(pending)
                p = pos0[pending]
                xb = self.rng.uniform(-1.02, -0.58, size=m)
                yb = self.rng.uniform(-0.48, 0.48, size=m)
                t_low, t_high = (0.40, 0.50) if attempt < 16 else (0.36, 0.58)
                ft = self.rng.uniform(t_low, t_high, size=m)
                vx = 1.13 * (xb - p[:, 0]) / ft
                vy = 1.13 * (yb - p[:, 1]) / ft
                vz = 1.08 * (z_bounce - p[:, 2] + 0.5 * 9.81 * ft * ft) / ft
                crossing_y = p[:, 1] - p[:, 0] * vy / vx
                span_ok = np.abs(crossing_y) <= max_y
                cand_v = np.stack((vx, vy, vz), axis=1)
                ref = self.reference_backend.predict(p, cand_v)
                ok = span_ok & ref.valid
                if np.any(ok):
                    velocities[pending[ok]] = cand_v[ok]
                pending = pending[~ok]
            fallback_rows = np.concatenate((np.flatnonzero(~valid_origin), pending))
            for row in fallback_rows:
                launch = sample_legal_pace_short_launch(
                    self.rng, launcher_cfg, self.reference_backend
                )
                positions[int(row)] = launch.position
                velocities[int(row)] = launch.linear_velocity
            root_states[:, :3] = positions + self.scene.env_origins[due]
            root_states[:, 7:10] = velocities
            root_states[:, 10:13] = 0.0
        else:
            for row, env_id in enumerate(due):
                launch = sample_in_place_opponent_return(
                    self.rng,
                    arrival_positions[row],
                    launcher_cfg,
                    self.reference_backend,
                )
                root_states[row, :3] = launch.position
                root_states[row, :3] += self.scene.env_origins[env_id]
                root_states[row, 7:10] = launch.linear_velocity
                root_states[row, 10:13] = 0.0
        asset.write_root_state_to_sim(root_states, env_ids=due)

    def advance_feed(self) -> None:
        due = np.flatnonzero(self.pending_feed & ~self.reset_buf)
        if not len(due):
            return
        saved_rewards = self.reward_contributions[due].copy()
        arrival_positions = (
            self.scene["ball"].data.root_link_pos_w[due] - self.scene.env_origins[due]
        ).copy()
        launch = self.event_manager.get_term_cfg("launch")
        launcher_cfg = launch.params.get("launcher_cfg")
        if launcher_cfg is None:
            if self._fallback_launcher_cfg is None:
                self._fallback_launcher_cfg, _ = load_pace_short_feed()
            launcher_cfg = self._fallback_launcher_cfg
        self._replace_ball(
            due, lambda: self._stage_in_place_return(due, arrival_positions, launcher_cfg)
        )
        PaceReturnInterfaceEnv._on_reset_state_committed(self, due)
        self._start_next_ball(due)
        self.reward_contributions[due] = saved_rewards
        self.pending_feed[due] = False
        self.serve_timeout[due] = False
        self._opponent_bounce_time[due] = -1.0

    def update_state(self, state: NpEnvState) -> NpEnvState:
        state = super().update_state(state)
        legal_counts = np.asarray(
            [sum(bool(r["success"]) for r in rows) for rows in self.ball_records], dtype=np.int64
        )
        completed = legal_counts >= self.ball_limit
        failure_reasons = [
            "serve_timeout" if self.serve_timeout[i] else self.return_trackers[i].failure_reason
            for i in range(self.num_envs)
        ]
        state.info["return"]["legal_returns"] = legal_counts
        state.info["return"]["issued_balls"] = self.ball_number + 1
        state.info["return"]["rally_completed"] = completed
        state.info["return"]["failure_reason"] = failure_reasons
        state.info["return"]["ball_records"] = [tuple(rows) for rows in self.ball_records]
        done = state.terminated | state.truncated
        if np.any(done):
            self._recent_legal_returns.extend(int(v) for v in legal_counts[done])
            self._recent_completed.extend(bool(v) for v in completed[done])
            del self._recent_legal_returns[:-32]
            del self._recent_completed[:-32]
        if self._recent_legal_returns:
            state.info["log"]["rally/legal_returns"] = float(np.mean(self._recent_legal_returns))
            state.info["log"]["rally/completion_rate"] = float(np.mean(self._recent_completed))
        return state
