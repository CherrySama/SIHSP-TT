"""Unregistered, single-ball PACE interface validation on the manager runtime.

This slice has no learning rewards. It validates action, sensing, drag and real
event ordering before a production Hydra/PPO task is registered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from unisim.backend.base import PreStepControlOutput, SimBackend

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.entity import EntityCfg
from unilab.base.np_env import NpEnvState
from unilab.base.scene import SceneCfg
from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from unilab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    TerminationTermCfg,
)
from unilab.managers.scene_entity_config import SceneEntityCfg
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    launch_random_ball,
    load_pace_short_feed,
)
from unilab.tasks.manipulation.table_tennis.config import PANTHERA_JOINT_NAMES
from unilab.tasks.manipulation.table_tennis.manager_terms import PantheraJointSpeedLimit
from unilab.tasks.manipulation.table_tennis.pace_actions import (
    PaceArmPositionActionCfg,
    PaceRailPositionActionCfg,
)
from unilab.tasks.manipulation.table_tennis.pace_observations import (
    PaceBallObservationState,
    build_pace_observations,
    history_linear_slope,
)
from unilab.tasks.manipulation.table_tennis.return_events import ReturnEpisodeTracker, ReturnEvent

if TYPE_CHECKING:
    from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv

_ROBOT_BODIES = ("rail_carriage", "base_link", "link1", "link2", "link3", "link4", "link5")
_CONTACT_LABELS = ("table", "net", "floor", "handle", "post_pos", "post_neg")
_OBSTACLES = (
    "table_leg_1",
    "table_leg_2",
    "table_leg_3",
    "table_leg_4",
    "rail_beam",
    "rail_support_pos",
    "rail_support_neg",
)


@dataclass
class PaceInterfaceEnvCfg(ManagerBasedRlEnvCfg):
    observation_noise_std: float = 0.005
    vision_delay_max_steps: int = 0
    ball_bias_std: float = 0.0
    ball_ou_std: float = 0.0
    action_delay_max_steps: int = 0
    joint_pos_noise_std: float = 0.0
    joint_vel_noise_std: float = 0.0
    paddle_release_debounce_s: float = 0.0
    paddle_face_alignment: float = 0.9
    serve_horizon_s: float | None = None
    physics_observe_substeps: int = 1

    def validate(self) -> None:
        super().validate()
        if not np.isclose(self.ctrl_dt, 0.02) or not np.isclose(self.sim_dt, 0.00025):
            raise ValueError("PACE interface requires 50 Hz sensing/control and 4 kHz physics")
        if (
            isinstance(self.physics_observe_substeps, bool)
            or not isinstance(self.physics_observe_substeps, int)
            or self.physics_observe_substeps < 1
            or self.sim_substeps % self.physics_observe_substeps != 0
        ):
            raise ValueError(
                "physics_observe_substeps must be a positive integer dividing sim_substeps"
            )
        for name, val in (
            ("vision_delay_max_steps", self.vision_delay_max_steps),
            ("action_delay_max_steps", self.action_delay_max_steps),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for value in (
            self.observation_noise_std,
            self.ball_bias_std,
            self.ball_ou_std,
            self.joint_pos_noise_std,
            self.joint_vel_noise_std,
            self.paddle_release_debounce_s,
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError("Observation noise and release debounce must be non-negative")
        if not 0 < self.paddle_face_alignment <= 1:
            raise ValueError("paddle_face_alignment must be in (0, 1]")
        if self.serve_horizon_s is not None and (
            not np.isfinite(self.serve_horizon_s) or self.serve_horizon_s <= 0
        ):
            raise ValueError("serve_horizon_s must be finite and positive when specified")


def pace_actor(env: PaceReturnInterfaceEnv) -> np.ndarray:
    return env.pace_observations()["obs"]


def pace_critic(env: PaceReturnInterfaceEnv) -> np.ndarray:
    return env.pace_observations()["critic"]


def _observations_with_arm_targets(env: PaceReturnInterfaceEnv) -> dict[str, np.ndarray]:
    """Read the last software-issued arm command, not measured or future state.

    Reads happen after the previous control step (or reset); no action is
    processed here. The opt-in profile inserts six commands after the original
    Actor fields, retaining the exact Actor prefix in the asymmetric Critic.
    """
    base = env.pace_observations()
    target = np.asarray(env.action_manager.get_term("arm").target, dtype=np.float32)
    if target.shape != (env.num_envs, 6) or not np.isfinite(target).all():
        raise ValueError("Issued arm targets must be finite [num_envs, 6]")
    width = base["obs"].shape[1]
    actor = np.concatenate((base["obs"], target), axis=1)
    return {
        "obs": actor,
        "critic": np.concatenate((actor, base["critic"][:, width:]), axis=1),
    }


def pace_actor_with_arm_targets(env: PaceReturnInterfaceEnv) -> np.ndarray:
    return _observations_with_arm_targets(env)["obs"]


def pace_critic_with_arm_targets(env: PaceReturnInterfaceEnv) -> np.ndarray:
    return _observations_with_arm_targets(env)["critic"]


def _observations_with_paddle_kinematics(env: PaceReturnEnv) -> dict[str, np.ndarray]:
    """Append 12 encoder-derived fields, never live simulator paddle state.

    The exact q/dq already in the Actor and the init-cached robot asset produce
    table-frame position, +Z face normal, linear and angular velocity. The
    asymmetric Critic retains the exact Actor prefix plus its 25 privileges.
    """
    if env.paddle_kinematics is None:
        raise ValueError("Paddle kinematics observation requires its explicit task profile")
    base = _observations_with_arm_targets(env)
    features = env.paddle_kinematics.features(base["obs"][:, :7], base["obs"][:, 7:14])
    width = base["obs"].shape[1]
    actor = np.concatenate((base["obs"], features), axis=1)
    return {"obs": actor, "critic": np.concatenate((actor, base["critic"][:, width:]), axis=1)}


def pace_actor_with_paddle_kinematics(env: PaceReturnEnv) -> np.ndarray:
    return _observations_with_paddle_kinematics(env)["obs"]


def pace_critic_with_paddle_kinematics(env: PaceReturnEnv) -> np.ndarray:
    return _observations_with_paddle_kinematics(env)["critic"]


def _observations_with_ball_slope(env: PaceReturnEnv) -> dict[str, np.ndarray]:
    """Append a redundant causal direction feature to the existing FK profile."""
    base = _observations_with_paddle_kinematics(env)
    slope = history_linear_slope(
        base["obs"][:, 21:36].reshape(env.num_envs, 5, 3), base["obs"][:, 40] > 0.5
    )
    width = base["obs"].shape[1]
    actor = np.concatenate((base["obs"], slope), axis=1)
    return {"obs": actor, "critic": np.concatenate((actor, base["critic"][:, width:]), axis=1)}


def pace_actor_with_ball_slope(env: PaceReturnEnv) -> np.ndarray:
    return _observations_with_ball_slope(env)["obs"]


def pace_critic_with_ball_slope(env: PaceReturnEnv) -> np.ndarray:
    return _observations_with_ball_slope(env)["critic"]


def return_done(env: PaceReturnInterfaceEnv) -> np.ndarray:
    return np.asarray([tracker.done for tracker in env.return_trackers], dtype=np.bool_)


def build_pace_interface_cfg(
    *,
    seed: int = 7,
    auto_reset: bool = False,
    rail_kp: float = 200.0,
    rail_kd: float = 40.0,
) -> PaceInterfaceEnvCfg:
    """Diagnostic configuration; gains/scales are provisional, not hardware ratings."""
    launcher, _ = load_pace_short_feed()
    return PaceInterfaceEnvCfg(
        scene=SceneCfg(
            model_file=str(ASSETS_ROOT_PATH / "robots/panthera/pace_scene.xml"),
            default_keyframe_name="home",
            entities={
                "robot": EntityCfg(
                    root_body_name="rail_carriage",
                    joint_names=("rail_joint", *PANTHERA_JOINT_NAMES),
                    body_names=("rail_carriage", "link6", "paddle_frame"),
                    actuator_names=(
                        "rail_force",
                        *(f"joint{i}_position" for i in range(1, 7)),
                    ),
                ),
                "ball": EntityCfg(root_body_name="ball", body_names=("ball",)),
            },
        ),
        seed=seed,
        sim_dt=0.00025,
        ctrl_dt=0.02,
        max_episode_seconds=2.0,
        is_finite_horizon=True,
        auto_reset=auto_reset,
        observations={
            "actor": ObservationGroupCfg(terms={"state": ObservationTermCfg(func=pace_actor)}),
            "critic": ObservationGroupCfg(terms={"state": ObservationTermCfg(func=pace_critic)}),
        },
        policy_observation_group="actor",
        critic_observation_group="critic",
        actions={
            "rail": PaceRailPositionActionCfg(
                entity_name="robot", nominal=0.0, scale=0.75, kp=rail_kp, kd=rail_kd
            ),
            "arm": PaceArmPositionActionCfg(
                entity_name="robot", nominal=(0.0, 0.3, 0.3, 0.0, 0.0, 1.5), scale=0.5
            ),
        },
        events={
            "scene": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
            "launch": EventTermCfg(
                func=launch_random_ball,
                mode="reset",
                params={"launcher_cfg": launcher, "asset_cfg": SceneEntityCfg("ball")},
            ),
        },
        rewards={},
        terminations={
            "return_done": TerminationTermCfg(func=return_done),
            "joint_speed": TerminationTermCfg(
                func=PantheraJointSpeedLimit,
                params={
                    "entity_name": "robot",
                    "joint_names": PANTHERA_JOINT_NAMES,
                    "speed_limit": 1.0,
                    "tolerance": 0.2,
                    "duration_seconds": 0.02,
                },
            ),
            "deadline": TerminationTermCfg(func=mdp.time_out, time_out=True),
        },
    )


class PaceReturnInterfaceEnv(ManagerBasedRlEnv):
    """Task-local composition of existing public physics callback capabilities."""

    def __init__(
        self, cfg: PaceInterfaceEnvCfg, backend: SimBackend, num_envs: int, predictor: BallApexMLP
    ):
        self._predictor = predictor
        self.pace_cfg = cfg
        super().__init__(cfg, backend, num_envs)
        self._chunked_gpu_stepping = self.physics_backend.backend_type == "mjwarp"
        self._mjwarp_fused_stepper = None
        if not self._chunked_gpu_stepping:
            self.physics_backend.set_post_step_observer(self._observe_physics)

    def _load_managers(self) -> None:
        # These fields must exist before ObservationManager infers term shapes.
        self.sensor = PaceBallObservationState(
            self.num_envs,
            self._predictor,
            noise_std=self.pace_cfg.observation_noise_std,
            vision_delay_max_steps=self.pace_cfg.vision_delay_max_steps,
            bias_std=self.pace_cfg.ball_bias_std,
            ou_std=self.pace_cfg.ball_ou_std,
            seed=int(self._cfg.seed or 0),
        )
        self._action_delay_max = int(self.pace_cfg.action_delay_max_steps)
        self._action_delay_steps = np.zeros(self.num_envs, dtype=np.int64)
        self._action_delay_buf = np.zeros(
            (self.num_envs, self._action_delay_max + 1, 7), dtype=np.float32
        )
        self._obs_rng = np.random.default_rng(int(self._cfg.seed or 0) + 104729)
        _, self.air_drag = load_pace_short_feed()
        self._ball_ids = self.physics_backend.get_body_ids(["ball"])
        self._paddle_ids = self.physics_backend.get_body_ids(["paddle_frame"])
        self._ball_radius = float(self.physics_backend.get_geom_size("ball_geom")[0])
        names = [f"return_{label}" for label in _CONTACT_LABELS]
        names += [f"return_robot_{body}" for body in _ROBOT_BODIES]
        names += [f"return_obstacle_{geom}" for geom in _OBSTACLES]
        self._contacts = self.scene.bind_sensor_data(names)
        self._paddle_contacts = self.scene.bind_sensor_data(["return_paddle"])
        self._table_contacts = self.scene.bind_sensor_data(["return_table_patch"])
        self.physics_substeps = np.zeros(self.num_envs, dtype=np.int64)
        self._tracking_active = np.zeros(self.num_envs, dtype=np.bool_)
        self.return_trackers = [self._new_tracker() for _ in range(self.num_envs)]
        self.step_return_events: list[list[ReturnEvent]] = [[] for _ in range(self.num_envs)]
        self.step_contact_samples: list[list[dict]] = [[] for _ in range(self.num_envs)]
        self._previous_contacts: list[set[str]] = [set() for _ in range(self.num_envs)]
        self._prev_has_contact = np.zeros(self.num_envs, dtype=np.bool_)
        self._tracker_needs_flight_tick = np.zeros(self.num_envs, dtype=np.bool_)
        self._paddle_contact_active = np.zeros(self.num_envs, dtype=np.bool_)
        self._next_sensor_seed: int | None = None
        super()._load_managers()

    def _new_tracker(self) -> ReturnEpisodeTracker:
        return ReturnEpisodeTracker(
            paddle_release_debounce_s=self.pace_cfg.paddle_release_debounce_s
        )

    def _configure_action_control(self) -> None:
        if self.physics_backend.backend_type == "mjwarp":
            self._uses_pre_step_control = False
            return
        # Drag needs this callback even if all policy targets are held constant.
        self.physics_backend.set_pre_step_control(self._apply_pace_control)
        self._uses_pre_step_control = True

    def _step_physics(self, ctrl: np.ndarray, sim_substeps: int) -> dict | None:
        if not self._chunked_gpu_stepping:
            return self._backend.step(ctrl, sim_substeps)
        if self._mjwarp_fused_stepper is None:
            from unilab.tasks.manipulation.table_tennis.pace_mjwarp_fused import (
                PaceMjwarpFusedStepper,
            )

            self._mjwarp_fused_stepper = PaceMjwarpFusedStepper(self)
        return self._mjwarp_fused_stepper.step()

    def _apply_pace_control(self, backend: SimBackend, control: np.ndarray) -> PreStepControlOutput:
        ctrl = super()._apply_manager_control(backend, control)
        velocity = backend.get_body_lin_vel_w(self._ball_ids)
        return PreStepControlOutput(
            ctrl=ctrl,
            body_ids=self._ball_ids,
            force=self.air_drag.force(velocity, radius=self._ball_radius),
        )

    def _observe_physics(self, backend: SimBackend, *, substeps: int = 1) -> None:
        self.physics_substeps[self._tracking_active] += substeps
        contacts = self._contacts.read()
        paddle = self._paddle_contacts.read().reshape(self.num_envs, 4, 4)
        self._paddle_contact_active[:] = False
        any_contact = np.any(contacts > 0, axis=1) | np.any(paddle[:, :, 0] > 0, axis=1)
        active_indices = np.flatnonzero(
            self._tracking_active
            & (any_contact | self._prev_has_contact | self._tracker_needs_flight_tick)
        )
        if not len(active_indices):
            return
        positions = backend.get_body_pos_w(self._ball_ids)[:, 0]
        velocities = backend.get_body_lin_vel_w(self._ball_ids)[:, 0]
        table = self._table_contacts.read().reshape(self.num_envs, 4, 7)
        # Local +Z is the striking-surface normal; both planar faces are usable.
        q = backend.get_body_quat_w(self._paddle_ids)[:, 0]
        normal = np.stack(
            (
                2 * (q[:, 1] * q[:, 3] + q[:, 0] * q[:, 2]),
                2 * (q[:, 2] * q[:, 3] - q[:, 0] * q[:, 1]),
                1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2),
            ),
            axis=1,
        )
        alignment = np.abs(np.sum(paddle[:, :, 1:] * normal[:, None, :], axis=-1))
        for index in active_indices:
            labels = {
                label for column, label in enumerate(_CONTACT_LABELS) if contacts[index, column] > 0
            }
            if labels & {"post_pos", "post_neg"}:
                labels -= {"post_pos", "post_neg"}
                labels.add("net_post")
            robot_end = len(_CONTACT_LABELS) + len(_ROBOT_BODIES)
            if np.any(contacts[index, len(_CONTACT_LABELS) : robot_end] > 0):
                labels.add("robot")
            if np.any(contacts[index, robot_end:] > 0):
                labels.add("obstacle")
            found = paddle[index, :, 0] > 0
            if np.any(found):
                if np.all(alignment[index, found] >= self.pace_cfg.paddle_face_alignment):
                    labels.add("paddle")
                    self._paddle_contact_active[index] = True
                else:
                    labels.add("robot")  # Cylinder rim contact is not a planar-face hit.
            table_position = None
            table_normal = None
            if "table" in labels:
                found_table = np.flatnonzero(table[index, :, 0] > 0)
                if not len(found_table):
                    raise RuntimeError("Table contact count and patch sensors disagree")
                patch = table[index, found_table[0]]
                table_position, table_normal = patch[1:4], patch[4:7]
                if abs(table_normal[2]) < self.pace_cfg.paddle_face_alignment:
                    labels.remove("table")
                    labels.add("obstacle")  # A side/underside strike is not a table bounce.
            timestamp = self.physics_substeps[index] * self.physics_dt
            if labels or self._previous_contacts[index]:
                self.step_contact_samples[index].append(
                    {
                        "timestamp": float(timestamp),
                        "contacts": sorted(labels),
                        "position": positions[index].tolist(),
                        "velocity": velocities[index].tolist(),
                        "table_contact_position": None
                        if table_position is None
                        else table_position.tolist(),
                        "table_contact_normal": None
                        if table_normal is None
                        else table_normal.tolist(),
                        "paddle_normal": normal[index].tolist(),
                        "paddle_alignment": alignment[index, found].tolist(),
                    }
                )
            self._previous_contacts[index] = labels.copy()
            self._prev_has_contact[index] = bool(labels)
            tracker = self.return_trackers[index]
            events = tracker.observe(
                timestamp,
                positions[index],
                velocities[index],
                labels,
                table_contact_position=table_position,
            )
            self._tracker_needs_flight_tick[index] = (
                tracker.hit_time is not None
                and tracker.net_crossing_time is None
                and not tracker.done
            )
            self.step_return_events[index].extend(events)

    def pace_observations(self) -> dict[str, np.ndarray]:
        times = self.physics_substeps * self.physics_dt
        position = self.scene["ball"].data.root_link_pos_w
        velocity = self.scene["ball"].data.root_link_lin_vel_w
        # Critic schema: true p[3], v[3], five latched event flags, remaining seconds.
        flags = np.asarray(
            [
                [
                    t.own_bounce_time is not None,
                    t.hit_time is not None,
                    t.outgoing_state is not None,
                    t.net_crossing_time is not None,
                    t.net_contact_seen,
                ]
                for t in self.return_trackers
            ],
            dtype=np.float32,
        )
        horizon = (
            self._cfg.serve_horizon_s
            if getattr(self._cfg, "serve_horizon_s", None) is not None
            else self.max_episode_length_s
        )
        remaining = np.maximum(0.0, horizon - times)[:, None]
        privilege = np.concatenate((position, velocity, flags, remaining), axis=1)
        robot = self.scene["robot"].data
        q_obs = robot.joint_pos
        dq_obs = robot.joint_vel
        if self.pace_cfg.joint_pos_noise_std > 0.0:
            q_obs = q_obs + self._obs_rng.normal(
                0.0, self.pace_cfg.joint_pos_noise_std, q_obs.shape
            ).astype(q_obs.dtype)
        if self.pace_cfg.joint_vel_noise_std > 0.0:
            dq_obs = dq_obs + self._obs_rng.normal(
                0.0, self.pace_cfg.joint_vel_noise_std, dq_obs.shape
            ).astype(dq_obs.dtype)
        return build_pace_observations(
            q_obs,
            dq_obs,
            self.action_manager.action,
            self.sensor.snapshot(times),
            privilege,
        )

    def apply_action(self, actions: np.ndarray, state: NpEnvState) -> np.ndarray:
        self.step_return_events = [[] for _ in range(self.num_envs)]
        self.step_contact_samples = [[] for _ in range(self.num_envs)]
        if self._action_delay_max > 0:
            self._action_delay_buf[:, :-1] = self._action_delay_buf[:, 1:]
            self._action_delay_buf[:, -1] = actions
            applied = self._action_delay_buf[
                np.arange(self.num_envs), -1 - self._action_delay_steps
            ]
            return super().apply_action(applied, state)
        return super().apply_action(actions, state)

    def update_state(self, state: NpEnvState) -> NpEnvState:
        # Exactly one sensor tick; events were already latched by the post-step observer.
        self.sensor.sample(
            self.scene["ball"].data.root_link_pos_w,
            self.physics_substeps * self.physics_dt,
        )
        state = super().update_state(state)
        state.info["return"] = {
            "success": np.asarray([t.success for t in self.return_trackers]),
            "failure_reason": [t.failure_reason for t in self.return_trackers],
            "events": [tuple(events) for events in self.step_return_events],
            "contact_samples": [tuple(samples) for samples in self.step_contact_samples],
        }
        return state

    def seed(self, seed: int = -1) -> int:
        actual = super().seed(seed)
        self._next_sensor_seed = actual
        if hasattr(self, "_obs_rng"):
            self._obs_rng = np.random.default_rng(actual + 104729)
        return actual

    def _on_reset_state_committed(self, env_ids: np.ndarray) -> None:
        ids = env_ids
        self.physics_substeps[ids] = 0
        if self._next_sensor_seed is not None:
            self.sensor.reseed(self._next_sensor_seed, env_ids=ids)
            self._next_sensor_seed = None
        self.sensor.reset(ids)
        positions = self.scene["ball"].data.root_link_pos_w
        velocities = self.scene["ball"].data.root_link_lin_vel_w
        for index in ids:
            self.return_trackers[index] = self._new_tracker()
            self.return_trackers[index].observe(0.0, positions[index], velocities[index], set())
            self.step_return_events[index] = []
            self.step_contact_samples[index] = []
            self._previous_contacts[index] = set()
        self._prev_has_contact[ids] = False
        self._tracker_needs_flight_tick[ids] = False
        self._paddle_contact_active[ids] = False
        self._tracking_active[ids] = True
        if self._action_delay_max > 0:
            ep_starts = ids[self.episode_length_buf[ids] == 0]
            if len(ep_starts):
                self._action_delay_steps[ep_starts] = self._obs_rng.integers(
                    0, self._action_delay_max + 1, size=len(ep_starts)
                )
                self._action_delay_buf[ep_starts] = 0.0
        self.sensor.sample(positions[ids], 0.0, env_ids=ids)
        if not self._autoreset_reset_active and self.state is not None:
            diagnostic = self.state.info.get("return")
            if diagnostic is not None:
                diagnostic["success"][ids] = False
                for index in ids:
                    diagnostic["failure_reason"][index] = None
                    diagnostic["events"][index] = ()
                    diagnostic["contact_samples"][index] = ()


def make_pace_interface_env(
    cfg: PaceInterfaceEnvCfg, predictor: BallApexMLP, *, num_envs: int = 1
) -> PaceReturnInterfaceEnv:
    """Build the unregistered MuJoCo interface probe through public backend APIs."""
    cfg.validate()
    assert cfg.scene is not None
    backend = create_backend(
        "mujoco",
        cfg.scene,
        num_envs,
        cfg.sim_dt,
        body_state_required=True,
        base_name="rail_carriage",
        tracked_body_names=["rail_carriage", "link6", "paddle_frame", "ball"],
        **env_backend_kwargs(cfg),
    )
    try:
        return PaceReturnInterfaceEnv(cfg, backend, num_envs, predictor)
    except Exception:
        backend.cleanup_scene_assets()
        raise
