"""PACE reward state and the registered asymmetric-PPO manager environment."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
from unisim.backend.base import (
    PositionServoEffortResult,
    PositionServoEffortView,
    PreStepControlOutput,
    ServoEffortLimitFn,
    SimBackend,
)

from unilab.base import registry
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.np_env import NpEnvState
from unilab.managers import ManagerTermBase, ManagerTermBaseCfg
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP, load_apex_model
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    DirectFeedLauncherCfg,
    launch_random_ball,
    load_pace_short_feed,
)
from unilab.tasks.manipulation.table_tennis.pace_actions import (
    PaceArmPositionAction,
    PaceArmPositionActionCfg,
    PaceRailPositionActionCfg,
)
from unilab.tasks.manipulation.table_tennis.pace_actuators import TN24_PROFILE, PaceTN24Envelope
from unilab.tasks.manipulation.table_tennis.pace_env import (
    PaceInterfaceEnvCfg,
    PaceReturnInterfaceEnv,
)
from unilab.tasks.manipulation.table_tennis.pace_feedback import (
    JOINT_NAMES,
    ROBOT_CONTACT_BODIES,
    PaceRobotFeedback,
    contact_quality_score,
)
from unilab.tasks.manipulation.table_tennis.pace_flight import PaceFlightCfg, predict_return_flight
from unilab.tasks.manipulation.table_tennis.pace_kinematics import PantheraPaddleKinematics
from unilab.tasks.manipulation.table_tennis.pace_reference import (
    FastIncomingReference,
    PaceIncomingReference,
)


def _bind_mjwarp_position_servo_effort(
    backend: SimBackend,
    joint_names: tuple[str, ...],
    actuator_names: tuple[str, ...],
):
    """Vectorized TN24 position-PD effort envelope for the Mjwarp GPU backend."""
    import mujoco

    model = backend._cpu_model
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    act_ids = np.asarray(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in actuator_names],
        dtype=np.intp,
    )
    qpos_ids = np.asarray(model.jnt_qposadr[joints], dtype=np.intp)
    dof_ids = np.asarray(model.jnt_dofadr[joints], dtype=np.intp)
    kp_array = np.asarray(model.actuator_gainprm[act_ids, 0], dtype=np.float64)
    kd_array = np.asarray(-model.actuator_biasprm[act_ids, 2], dtype=np.float64)
    effort_lower = np.asarray(model.jnt_actfrcrange[joints, 0], dtype=np.float64).copy()
    effort_upper = np.asarray(model.jnt_actfrcrange[joints, 1], dtype=np.float64).copy()
    position_lower = np.maximum(
        model.actuator_ctrlrange[act_ids, 0],
        np.where(model.jnt_limited[joints], model.jnt_range[joints, 0], -np.inf),
    )
    position_upper = np.minimum(
        model.actuator_ctrlrange[act_ids, 1],
        np.where(model.jnt_limited[joints], model.jnt_range[joints, 1], np.inf),
    )

    grav_cache: list[np.ndarray | None] = [None]

    def refresh_gravity() -> None:
        grav_attr = getattr(backend._device_data, "qfrc_gravcomp", None)
        if grav_attr is not None:
            grav_cache[0] = np.asarray(grav_attr.numpy()[:, dof_ids], dtype=np.float64)
        else:
            grav_cache[0] = np.zeros((backend.num_envs, len(dof_ids)), dtype=np.float64)

    def compute(
        positions: np.ndarray, limit_callback: ServoEffortLimitFn
    ) -> PositionServoEffortResult:
        state = backend.get_state(("qpos", "qvel"))
        q = np.asarray(state["qpos"][:, qpos_ids], dtype=np.float64)
        velocity = np.asarray(state["qvel"][:, dof_ids], dtype=np.float64)
        if grav_cache[0] is None:
            refresh_gravity()
        assert grav_cache[0] is not None
        gravity = grav_cache[0]
        pd = np.clip(kp_array * (positions - q) - kd_array * velocity, effort_lower, effort_upper)
        requested = pd + gravity
        low, high = limit_callback(velocity.copy(), requested.copy())
        applied = np.clip(requested, np.maximum(low, effort_lower), np.minimum(high, effort_upper))
        control = q + (applied - gravity + kd_array * velocity) / kp_array
        return PositionServoEffortResult(control, requested, applied, gravity, velocity)

    view = PositionServoEffortView(
        joint_names,
        actuator_names,
        backend.num_envs,
        tuple(float(v) for v in kp_array),
        tuple(float(v) for v in kd_array),
        tuple(float(v) for v in effort_lower),
        tuple(float(v) for v in effort_upper),
        tuple(float(v) for v in position_lower),
        tuple(float(v) for v in position_upper),
        compute,
    )
    return view, refresh_gravity


def robot_safety_failure(env: PaceReturnEnv) -> np.ndarray:
    """Combine substep body contacts with the already evaluated speed term.

    The task config validates this termination order. Its once-only pulse is
    owned here, before RewardManager runs; rewards themselves remain pure.
    """
    env.robot_feedback.latch_safety(env.termination_manager.get_term("joint_speed"))
    return env.robot_feedback.safety_latched.copy()


@dataclass
class PaceReturnEnvCfg(PaceInterfaceEnvCfg):
    motor_effort_profile: str | None = None
    predictor_checkpoint: str | None = None
    reference_horizon: float = 1.8
    flight_horizon: float = 2.0
    contact_quality_width: float = 0.05
    observe_paddle_kinematics: bool = False
    ball_limit: int = 1

    def validate(self) -> None:
        super().validate()
        if (
            isinstance(self.ball_limit, bool)
            or not isinstance(self.ball_limit, int)
            or self.ball_limit < 1
        ):
            raise ValueError("ball_limit must be a positive integer")
        if self.motor_effort_profile not in (None, TN24_PROFILE):
            raise ValueError("Unsupported motor effort profile")
        if (
            self.motor_effort_profile is not None
            and type(self.actions.get("arm")) is not PaceArmPositionActionCfg
        ):
            raise ValueError("TN research profile requires the original arm position semantics")
        if not isinstance(self.observe_paddle_kinematics, bool):
            raise TypeError("observe_paddle_kinematics must be boolean")
        if not self.scale_rewards_by_dt:
            raise ValueError("PACE event budgets require RewardManager dt scaling")
        if not self.is_finite_horizon:
            raise ValueError("Single-ball PACE task requires terminal finite-horizon deadlines")
        names = list(self.terminations)
        for name in ("joint_speed", "robot_safety"):
            term = self.terminations.get(name)
            if term is None or term.time_out:
                raise ValueError(f"PACE safety requires an active non-timeout {name} term")
        if names.index("joint_speed") >= names.index("robot_safety"):
            raise ValueError("joint_speed must be evaluated before robot_safety")
        for value in (
            self.reference_horizon,
            self.flight_horizon,
            self.contact_quality_width,
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("PACE horizons and quality width must be finite and positive")


class PaceBallLauncher(ManagerTermBase):
    """Use the shared feed or an explicitly configured independent feed."""

    def __init__(self, cfg: ManagerTermBaseCfg, env):
        super().__init__(env)
        if set(cfg.params) - {"launcher_cfg", "focus_probability"}:
            raise ValueError("Unsupported PaceBallLauncher parameter")
        # Retained checkpoints explicitly store this disabled field. Accept
        # zero without consuming RNG; focused mixtures are no longer supported.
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
            raise TypeError("PaceBallLauncher launcher_cfg must be DirectFeedLauncherCfg")
        self._launcher = launcher
        self._ball = SceneEntityCfg("ball")

    def __call__(
        self,
        env,
        env_ids,
        launcher_cfg: DirectFeedLauncherCfg | None = None,
        focus_probability: float = 0.0,
    ):
        launch_random_ball(env, env_ids, self._launcher, self._ball)


class PaceReturnEnv(PaceReturnInterfaceEnv):
    """Training-only privileged predictors; Actor remains the same 43 fields."""

    def __init__(
        self, cfg: PaceReturnEnvCfg, backend: SimBackend, num_envs: int, predictor: BallApexMLP
    ):
        self.training_cfg = cfg
        self._tn_servo: PositionServoEffortView | None = None
        self._tn_refresh_gravity = None
        self._tn_envelope: PaceTN24Envelope | None = None
        self._tn_arm: PaceArmPositionAction | None = None
        self._tn_actuator_ids: np.ndarray = np.empty(0, dtype=np.intp)
        self.tn_diagnostic: dict[str, np.ndarray] | None = None
        self.reference_backend: PaceIncomingReference | FastIncomingReference | None = None
        try:
            super().__init__(cfg, backend, num_envs, predictor)
        except Exception:
            if self.reference_backend is not None:
                self.reference_backend.close()
            raise

    def _load_managers(self) -> None:
        rail = self.training_cfg.actions["rail"]
        arm = self.training_cfg.actions["arm"]
        if not isinstance(rail, PaceRailPositionActionCfg) or not isinstance(
            arm, PaceArmPositionActionCfg
        ):
            raise ValueError("PACE reward references require the seven-axis position actions")
        self.nominal_joint_position = np.asarray([rail.nominal, *arm.nominal], dtype=np.float64)
        if self.physics_backend.backend_type == "mjwarp":
            kinematics = PantheraPaddleKinematics()
            nominal_positions = kinematics.features(
                self.nominal_joint_position[None], np.zeros((1, 7))
            )[:, :3][:, None, :]
        else:
            nominal_positions, _ = self.physics_backend.evaluate_body_poses(
                JOINT_NAMES, self.nominal_joint_position[None], ["paddle_frame"]
            )
        self.nominal_paddle_y_offset = float(nominal_positions[0, 0, 1] - rail.nominal)
        self.paddle_kinematics = (
            PantheraPaddleKinematics() if self.training_cfg.observe_paddle_kinematics else None
        )
        if self.paddle_kinematics is not None:
            derived = self.paddle_kinematics.features(
                self.nominal_joint_position[None], np.zeros((1, 7))
            )
            if not np.allclose(derived[:, :3], nominal_positions[:, 0], rtol=0, atol=2e-6):
                raise ValueError("Encoder FK asset and training scene use different paddle frames")
        hard_limits = self.scene["robot"].data.soft_joint_pos_limits
        self.rail_reference_limits = np.array(
            [
                max(hard_limits[0, 0], rail.nominal - rail.scale),
                min(hard_limits[0, 1], rail.nominal + rail.scale),
            ]
        )
        observe_dt = self.physics_dt * self.pace_cfg.physics_observe_substeps
        self.robot_feedback = PaceRobotFeedback(self.num_envs, observe_dt, hard_limits)
        self.contact_quality = np.zeros(self.num_envs, dtype=np.float64)
        paddle_size = self.physics_backend.get_geom_size("paddle_contact")
        self.paddle_face_radius = float(paddle_size[0])
        self._face_half_thickness = float(paddle_size[1])
        self._effort_sensors = self.scene.bind_sensor_data(
            [f"pace_effort_{name}" for name in JOINT_NAMES]
        )
        self._robot_force_sensors = self.scene.bind_sensor_data(
            [f"pace_total_{name}" for name in ROBOT_CONTACT_BODIES]
        )
        self._ball_force_sensors = self.scene.bind_sensor_data(
            [f"pace_ball_{name}" for name in ROBOT_CONTACT_BODIES]
        )
        self._guide_force_sensor = self.scene.bind_sensor_data(["pace_guide"])
        self.reference_position = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.reference_time = np.zeros(self.num_envs, dtype=np.float32)
        self.reference_valid = np.zeros(self.num_envs, dtype=np.bool_)
        self.reference_rail_position = np.zeros(self.num_envs, dtype=np.float64)
        self.predicted_landing_position = np.zeros_like(self.reference_position)
        self.predicted_net_position = np.zeros_like(self.reference_position)
        self.predicted_landing_valid = np.zeros(self.num_envs, dtype=np.bool_)
        self.predicted_net_valid = np.zeros(self.num_envs, dtype=np.bool_)
        self._flight_computed = np.zeros(self.num_envs, dtype=np.bool_)
        self.prediction_reasons: list[dict] = [{} for _ in range(self.num_envs)]
        _, drag = load_pace_short_feed()
        self.flight_cfg = PaceFlightCfg(
            air_drag=drag, dt=self.physics_dt, horizon=self.training_cfg.flight_horizon
        )
        ref_cls = (
            FastIncomingReference
            if self.physics_backend.backend_type == "mjwarp"
            else PaceIncomingReference
        )
        self.reference_backend = ref_cls(
            physics_dt=self.physics_dt,
            max_seconds=self.training_cfg.reference_horizon,
            air_drag=drag,
        )
        super()._load_managers()
        self.paddle_body_ids = self.physics_backend.get_body_ids(["paddle_frame"])
        self.reward_contributions = np.zeros(
            (self.num_envs, len(self.reward_manager.active_terms)), dtype=np.float64
        )
        if self.training_cfg.motor_effort_profile is not None:
            tn_arm = self.action_manager.get_term("arm")
            if type(tn_arm) is not PaceArmPositionAction:
                raise TypeError("TN research profile requires the original arm position term")
            self._tn_arm = tn_arm
            joint_names = tuple(f"joint{i}" for i in range(1, 7))
            actuator_names = tuple(f"joint{i}_position" for i in range(1, 7))
            if self.physics_backend.backend_type == "mjwarp":
                self._tn_servo, self._tn_refresh_gravity = _bind_mjwarp_position_servo_effort(
                    self.physics_backend, joint_names, actuator_names
                )
            else:
                self._tn_servo = self.physics_backend.bind_position_servo_effort_control(
                    joint_names, actuator_names
                )
            self._tn_envelope = PaceTN24Envelope(self._tn_servo.lower, self._tn_servo.upper)
            actuators = self.physics_backend.get_actuator_names()
            self._tn_actuator_ids = np.array(
                [actuators.index(name) for name in self._tn_servo.actuator_names], dtype=np.intp
            )

    def _apply_pace_control(self, backend: SimBackend, control: np.ndarray) -> PreStepControlOutput:
        output = super()._apply_pace_control(backend, control)
        if self._tn_servo is not None:
            assert self._tn_envelope is not None
            assert self._tn_arm is not None
            result = self._tn_servo.compute(self._tn_arm.target, self._tn_envelope.bounds)
            converted = output.ctrl.copy()
            converted[:, self._tn_actuator_ids] = result.control
            output.ctrl = converted
            self.tn_diagnostic = {
                "requested_effort": result.requested_effort.copy(),
                "applied_effort": result.applied_effort.copy(),
                "gravity_compensation": result.gravity_compensation.copy(),
                "pre_step_velocity": result.velocities.copy(),
                "lower": self._tn_envelope.last_lower.copy(),
                "upper": self._tn_envelope.last_upper.copy(),
                "covered": self._tn_envelope.last_covered.copy(),
            }
        return output

    def _on_reset_state_committed(self, env_ids: np.ndarray) -> None:
        super()._on_reset_state_committed(env_ids)
        if self.tn_diagnostic is not None:
            for value in self.tn_diagnostic.values():
                value[env_ids] = 0
        self.robot_feedback.reset(env_ids, self.scene["robot"].data.joint_vel[env_ids])
        self._reset_ball_return_state(env_ids)

    def _reset_ball_return_state(self, env_ids: np.ndarray) -> None:
        """Reset ball-specific reward diagnostics, independently of robot safety history."""
        self.contact_quality[env_ids] = 0
        position = self.scene["ball"].data.root_link_pos_w[env_ids]
        velocity = self.scene["ball"].data.root_link_lin_vel_w[env_ids]
        assert self.reference_backend is not None
        reference = self.reference_backend.predict(position, velocity)
        self.reference_position[env_ids] = reference.apex_position
        self.reference_time[env_ids] = reference.apex_time
        self.reference_valid[env_ids] = reference.valid
        self.reference_rail_position[env_ids] = np.clip(
            reference.apex_position[:, 1] - self.nominal_paddle_y_offset,
            *self.rail_reference_limits,
        )
        self.predicted_landing_position[env_ids] = 0
        self.predicted_net_position[env_ids] = 0
        self.predicted_landing_valid[env_ids] = False
        self.predicted_net_valid[env_ids] = False
        self._flight_computed[env_ids] = False
        self.reward_contributions[env_ids] = 0
        for row, index in enumerate(env_ids):
            self.prediction_reasons[index] = {"incoming": reference.reason[row]}
        if not self._autoreset_reset_active and self.state is not None:
            diagnostic = self.state.info.get("return")
            if diagnostic is not None and "reward_contributions" in diagnostic:
                diagnostic["reward_contributions"][env_ids] = 0
                for index in env_ids:
                    diagnostic["prediction_reasons"][index] = dict(self.prediction_reasons[index])
                if "robot_feedback" in diagnostic:
                    for value in diagnostic["robot_feedback"].values():
                        value[env_ids] = 0

    def _observe_physics(self, backend: SimBackend, *, substeps: int = 1) -> None:
        super()._observe_physics(backend, substeps=substeps)
        force = (self._robot_force_sensors.read() - self._ball_force_sensors.read()).reshape(
            self.num_envs, len(ROBOT_CONTACT_BODIES), 3
        )
        force[:, 0] -= self._guide_force_sensor.read()
        robot = self.scene["robot"].data
        self.robot_feedback.observe(
            robot.joint_pos,
            robot.joint_vel,
            self._effort_sensors.read(),
            force,
            self._tracking_active,
        )
        if np.any(self._paddle_contact_active):
            paddle_indices = np.flatnonzero(self._paddle_contact_active & self._tracking_active)
            eligible_ids = [
                index
                for index in paddle_indices
                if self.return_trackers[index].hit_time is not None
                and self.return_trackers[index].outgoing_state is None
                and not self.return_trackers[index].done
            ]
            if eligible_ids:
                eligible = np.asarray(eligible_ids, dtype=np.intp)
                score = contact_quality_score(
                    self.scene["ball"].data.root_link_pos_w[eligible],
                    backend.get_body_pos_w(self.paddle_body_ids)[eligible, 0],
                    self._ball_radius,
                    self._face_half_thickness,
                    self.training_cfg.contact_quality_width,
                )
                self.contact_quality[eligible] = np.maximum(
                    self.contact_quality[eligible], score
                )
        check_flight = np.flatnonzero(self._tracker_needs_flight_tick & ~self._flight_computed)
        if not len(check_flight):
            return
        released = [
            int(index)
            for index in check_flight
            if self.return_trackers[int(index)].outgoing_state is not None
        ]
        if not released:
            return
        outgoing = [self.return_trackers[index].outgoing_state for index in released]
        result = predict_return_flight(
            np.asarray([event.position for event in outgoing if event is not None]),
            np.asarray([event.velocity for event in outgoing if event is not None]),
            self.flight_cfg,
        )
        self.predicted_landing_position[released] = result.landing_position
        self.predicted_net_position[released] = result.net_position
        self.predicted_landing_valid[released] = result.landing_valid
        self.predicted_net_valid[released] = result.net_valid
        self._flight_computed[released] = True
        for row, index in enumerate(released):
            self.prediction_reasons[index].update(
                landing=result.landing_invalid_reason[row], net=result.net_invalid_reason[row]
            )

    def pace_observations(self) -> dict[str, np.ndarray]:
        observations = super().pace_observations()
        # 13 additional privileged fields; none feed back into the Actor condition.
        lead = np.maximum(0.0, self.reference_time - self.physics_substeps * self.physics_dt)
        future = np.concatenate(
            (
                self.reference_position,
                lead[:, None],
                self.reference_valid[:, None],
                self.predicted_landing_position,
                self.predicted_net_position,
                self.predicted_landing_valid[:, None],
                self.predicted_net_valid[:, None],
            ),
            axis=1,
        ).astype(np.float32)
        observations["critic"] = np.concatenate((observations["critic"], future), axis=1)
        return observations

    def apply_action(self, actions: np.ndarray, state: NpEnvState) -> np.ndarray:
        self.robot_feedback.begin_step()
        if self._tn_refresh_gravity is not None:
            self._tn_refresh_gravity()
        return super().apply_action(actions, state)

    def update_state(self, state: NpEnvState) -> NpEnvState:
        state = super().update_state(state)
        for index in range(self.num_envs):
            rates = self.reward_manager.get_active_iterable_terms(index)
            contributions = np.asarray([values[0] for _, values in rates]) * self.step_dt
            self.reward_contributions[index] += contributions
        for column, name in enumerate(self.reward_manager.active_terms):
            state.info["log"][f"running_episode_reward/{name}"] = float(
                np.mean(self.reward_contributions[:, column])
            )
        raw_action = self.action_manager.action
        clipped = np.abs(raw_action) > 1.0
        state.info["log"]["action/raw_clip_fraction"] = float(np.mean(clipped))
        for axis, name in enumerate(JOINT_NAMES):
            state.info["log"][f"action/raw_clip_fraction/{name}"] = float(np.mean(clipped[:, axis]))
        for event in ("paddle_hit", "paddle_release", "net_crossing", "success"):
            state.info["log"][f"return/{event}_count"] = float(
                sum(
                    any(item.kind == event for item in events) for events in self.step_return_events
                )
            )
        state.info["log"]["return/toward_net_release_count"] = float(
            sum(
                any(item.kind == "paddle_release" and item.velocity[0] > 0 for item in events)
                for events in self.step_return_events
            )
        )
        state.info["log"]["return/completed_count"] = float(
            np.count_nonzero(state.terminated | state.truncated)
        )
        state.info["return"]["reward_contributions"] = self.reward_contributions.copy()
        state.info["return"]["prediction_reasons"] = [dict(row) for row in self.prediction_reasons]
        feedback = self.robot_feedback
        state.info["return"]["robot_feedback"] = {
            "actual_effort": feedback.effort.copy(),
            "mean_power": feedback.mean(feedback.power_sum),
            "mean_normalized_acceleration_squared": feedback.mean(feedback.acceleration_sum),
            "mean_normalized_limit_excess": feedback.mean(feedback.limit_sum),
            "contact_bodies": feedback.contact_seen.copy(),
            "sample_count": feedback.sample_count.copy(),
            "safety_failed": feedback.safety_latched.copy(),
            "contact_quality": self.contact_quality.copy(),
        }
        return state

    def close(self) -> None:
        try:
            super().close()
        finally:
            if self.reference_backend is not None:
                self.reference_backend.close()


def make_pace_return_env(
    cfg: PaceReturnEnvCfg, *, num_envs: int = 1, backend_type: str = "mujoco"
) -> PaceReturnEnv:
    if backend_type not in {"mujoco", "mjwarp"}:
        raise NotImplementedError(
            "PACE return currently requires the MuJoCo or Mjwarp contact contract"
        )
    cfg.validate()
    path = (
        Path(cfg.predictor_checkpoint)
        if cfg.predictor_checkpoint is not None
        else Path(__file__).resolve().parents[6]
        / "runs/ball_predictor_20261016/final_baseline/ball_apex_mlp.pt"
    )
    predictor = load_apex_model(path)
    assert cfg.scene is not None
    extra_kwargs = env_backend_kwargs(cfg)
    if backend_type == "mujoco":
        extra_kwargs["tracked_body_names"] = ["rail_carriage", "link6", "paddle_frame", "ball"]
    backend = create_backend(
        backend_type,
        cfg.scene,
        num_envs,
        cfg.sim_dt,
        body_state_required=True,
        base_name="rail_carriage",
        **extra_kwargs,
    )
    try:
        if cfg.ball_limit > 1:
            from unilab.tasks.manipulation.table_tennis.pace_continuity import ContinuousRallyEnv

            return ContinuousRallyEnv(cfg, backend, num_envs, predictor)
        return PaceReturnEnv(cfg, backend, num_envs, predictor)
    except Exception:
        backend.cleanup_scene_assets()
        raise


registry.register_env_config("PantheraPaceReturn", PaceReturnEnvCfg)
registry.register_env("PantheraPaceReturn", make_pace_return_env, sim_backend="mujoco")
registry.register_env("PantheraPaceReturn", make_pace_return_env, sim_backend="mjwarp")
