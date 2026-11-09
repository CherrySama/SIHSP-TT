"""Finite servo-driven opponent; ball changes only through physical collisions."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from unilab.tasks.manipulation.table_tennis.pace_cooperative_opponent import (
    CooperativeServo,
    rotate_normal,
)
from unilab.tasks.manipulation.table_tennis.pace_training import PaceReturnEnv


def materialize_opponent_scene(
    source: Path, output: Path, *, lateral_aim: bool = False, cooperative_pitch: bool = False
) -> None:
    import mujoco

    if cooperative_pitch and not lateral_aim:
        raise ValueError("Cooperative pitch requires the explicit lateral opponent")
    spec = mujoco.MjSpec.from_file(str(source))
    spec.compile()
    tree = ET.fromstring(spec.to_xml())
    compiler = tree.find("compiler")
    if compiler is not None:
        for key in ("meshdir", "texturedir"):
            directory = compiler.get(key)
            if directory:
                compiler.set(key, str((source.parent / directory).resolve()))
    world, actuators, sensors = (tree.find(k) for k in ("worldbody", "actuator", "sensor"))
    assert world is not None and sensors is not None
    if actuators is None:
        actuators = ET.SubElement(tree, "actuator")
    body = ET.SubElement(world, "body", name="opponent", pos="1.45 0 1.10", gravcomp="1")
    # Keep scalar joints contiguous before the ball's seven-coordinate free joint.
    world.remove(body)
    ball = next(child for child in world if child.get("name") == "ball")
    world.insert(list(world).index(ball), body)
    for axis, vector, bounds in (
        ("x", "1 0 0", "-0.45 0.25"),
        ("y", "0 1 0", "-0.75 0.75"),
        ("z", "0 0 1", "-0.25 0.50"),
    ):
        ET.SubElement(
            body,
            "joint",
            name=f"opponent_{axis}",
            type="slide",
            axis=vector,
            range=bounds,
            damping="10",
            armature="0.05",
        )
        ET.SubElement(
            actuators,
            "position",
            name=f"opponent_{axis}_servo",
            joint=f"opponent_{axis}",
            kp="6000",
            kv="100",
            ctrlrange=bounds,
            forcerange="-2000 2000",
        )
    # Cylinder +Z normal points mostly towards our side, slightly upwards.
    if lateral_aim:
        ET.SubElement(
            body,
            "joint",
            name="opponent_yaw",
            type="hinge",
            axis="0 0 1",
            range="-0.35 0.35",
            damping="0.2",
            armature="0.05",
        )
        ET.SubElement(
            actuators,
            "position",
            name="opponent_yaw_servo",
            joint="opponent_yaw",
            kp="100",
            kv="10",
            ctrlrange="-0.35 0.35",
            forcerange="-50 50",
        )
    if cooperative_pitch:
        ET.SubElement(
            body,
            "joint",
            name="opponent_pitch",
            type="hinge",
            axis="0 1 0",
            range="-0.35 0.35",
            damping="0.2",
            armature="0.05",
        )
        ET.SubElement(
            actuators,
            "position",
            name="opponent_pitch_servo",
            joint="opponent_pitch",
            kp="100",
            kv="10",
            ctrlrange="-0.35 0.35",
            forcerange="-50 50",
        )
    ET.SubElement(
        body,
        "geom",
        name="opponent_face",
        type="cylinder",
        size="0.10 0.00725",
        quat="0.8124038405 0 -0.5830951895 0",
        mass="1.0",
        friction="0.35 0.005 0.0001",
        solref="0.004 1",
        rgba="0.8 0.2 0.2 1",
    )
    ET.SubElement(
        sensors,
        "contact",
        name="opponent_ball_contact",
        geom1="ball_geom",
        geom2="opponent_face",
        data="found normal",
        num="1",
        reduce="mindist",
    )
    keyframes = tree.find("keyframe")
    if keyframes is not None:
        for key in keyframes:
            if key.get("qpos"):
                values = key.get("qpos").split()
                key.set(
                    "qpos",
                    " ".join(
                        values[:7]
                        + ["0"] * ((4 if lateral_aim else 3) + int(cooperative_pitch))
                        + values[7:]
                    ),
                )
            if key.get("ctrl"):
                key.set(
                    "ctrl",
                    key.get("ctrl") + " 0" * ((4 if lateral_aim else 3) + int(cooperative_pitch)),
                )
    ET.ElementTree(tree).write(output)
    mujoco.MjModel.from_xml_path(str(output))


def physical_rally_done(env: PhysicalRallyEnv) -> np.ndarray:
    return np.asarray(
        [
            env.rally_failed[i]
            or len(env.rally_records[i]) >= env.rally_limit
            or (t.done and not t.success)
            for i, t in enumerate(env.return_trackers)
        ]
    )


class PhysicalRallyEnv(PaceReturnEnv):
    """Continuous sensor stream and robot history; exactly one initial launch."""

    rally_limit = 10

    def __init__(
        self, cfg, backend, num_envs, predictor, *, lateral_aim=False, aim_profile="random"
    ):
        if aim_profile not in ("random", "center", "cooperative") or (
            aim_profile in ("center", "cooperative") and not lateral_aim
        ):
            raise ValueError("Aim profile must be random or explicit lateral center curriculum")
        self.aim_profile = aim_profile
        self.lateral_aim = lateral_aim
        self.opponent_rng = np.random.default_rng(7)
        self.opponent_aim_y = np.zeros(num_envs)
        self.rally_records = [[] for _ in range(num_envs)]
        self.opponent_events = [[] for _ in range(num_envs)]
        self.rally_failed = np.zeros(num_envs, dtype=bool)
        self.rally_failure_reason = [""] * num_envs
        self.recorded = np.zeros(num_envs, dtype=bool)
        self.opponent_touch = np.zeros(num_envs, dtype=bool)
        self.opponent_swing = np.zeros(num_envs, dtype=bool)
        self.opponent_target = np.zeros(
            (num_envs, 5 if aim_profile == "cooperative" else (4 if lateral_aim else 3))
        )
        self.cooperative_servos = [CooperativeServo() for _ in range(num_envs)]
        self.cooperative_table_touch = np.zeros(num_envs, dtype=bool)
        self.cooperative_bounce_released = np.zeros(num_envs, dtype=bool)
        self.cooperative_contact_started = np.zeros(num_envs, dtype=bool)
        self.cooperative_contact_released = np.zeros(num_envs, dtype=bool)
        self.current_hit_sample = [None for _ in range(num_envs)]
        self.last_policy_input = None
        self.last_policy_time = np.zeros(num_envs)
        self.sampling_log = None
        super().__init__(cfg, backend, num_envs, predictor)
        self.opponent_contact = backend.bind_sensor_data(["opponent_ball_contact"])
        if self.aim_profile == "cooperative":
            self.cooperative_body_ids = backend.get_body_ids(["opponent"])

    def seed(self, seed=-1):
        actual = super().seed(seed)
        self.opponent_rng = np.random.default_rng(np.random.SeedSequence([actual, 17]))
        return actual

    def _draw_opponent_aim(self, size=None):
        # Consume the original draw in both profiles; never change ball state.
        sampled = self.opponent_rng.uniform(-0.5, 0.5, size)
        return np.zeros_like(sampled) if self.aim_profile == "center" else sampled

    def _on_reset_state_committed(self, env_ids):
        super()._on_reset_state_committed(env_ids)
        if self.sampling_log is not None:
            self.sampling_log.reset(env_ids)
        for i in env_ids:
            self.rally_records[i] = []
            self.opponent_events[i] = []
            self.rally_failure_reason[i] = ""
            self.current_hit_sample[i] = None
            self.cooperative_servos[i] = CooperativeServo()
        self.cooperative_table_touch[env_ids] = False
        self.cooperative_bounce_released[env_ids] = False
        self.cooperative_contact_started[env_ids] = False
        self.cooperative_contact_released[env_ids] = False
        self.rally_failed[env_ids] = False
        self.recorded[env_ids] = False
        self.opponent_touch[env_ids] = False
        self.opponent_swing[env_ids] = False
        self.opponent_target[env_ids] = 0
        self.opponent_aim_y[env_ids] = self._draw_opponent_aim(len(env_ids))

    def apply_action(self, actions, state):
        self.last_policy_input = state.obs["obs"].copy()
        self.last_policy_time = self.physics_substeps * self.physics_dt
        if self.sampling_log is not None:
            self.sampling_log.consume(actions, self.last_policy_input, self.last_policy_time)
        position = self.scene["ball"].data.root_link_pos_w
        velocity = self.scene["ball"].data.root_link_lin_vel_w
        if self.aim_profile == "cooperative":
            backend = self.physics_backend
            body_position = backend.get_body_pos_w(self.cooperative_body_ids)[:, 0]
            body_velocity = backend.get_body_lin_vel_w(self.cooperative_body_ids)[:, 0]
            for i, servo in enumerate(self.cooperative_servos):
                had_plan = servo.plan is not None
                self.opponent_target[i] = servo.command(
                    float(self.physics_substeps[i] * self.physics_dt),
                    position[i],
                    velocity[i],
                    body_position[i],
                    body_velocity[i],
                    bounce_released=bool(self.cooperative_bounce_released[i]),
                    contact_started=bool(self.cooperative_contact_started[i]),
                    contact_released=bool(self.cooperative_contact_released[i]),
                )
                if servo.plan is not None and not had_plan:
                    self.opponent_events[i].append(
                        {
                            "kind": "plan",
                            "time": float(self.physics_substeps[i] * self.physics_dt),
                            "plan": servo.plan.record(),
                        }
                    )
                if servo.error is not None:
                    self.rally_failed[i] = True
                    self.rally_failure_reason[i] = "opponent_planner_failure: " + servo.error
            self.scene["opponent"].set_joint_position_target(self.opponent_target)
            return super().apply_action(actions, state)
        for i, tracker in enumerate(self.return_trackers):
            if velocity[i, 0] > 0.5:
                horizon = np.clip((1.25 - position[i, 0]) / velocity[i, 0], 0, 0.4)
                desired_y = np.clip(position[i, 1] + velocity[i, 1] * horizon, -0.70, 0.70)
                desired_z = np.clip(
                    position[i, 2] + velocity[i, 2] * horizon - 4.905 * horizon**2 - 1.10,
                    -0.20,
                    0.45,
                )
                self.opponent_target[i, 1:3] += np.clip(
                    np.array([desired_y, desired_z]) - self.opponent_target[i, 1:3], -0.06, 0.06
                )
                if self.lateral_aim:
                    desired_vy = (self.opponent_aim_y[i] - position[i, 1]) / 0.65
                    desired_yaw = np.clip(
                        np.arctan2(velocity[i, 1] - desired_vy, velocity[i, 0] + 5.0), -0.35, 0.35
                    )
                    self.opponent_target[i, 3] += np.clip(
                        desired_yaw - self.opponent_target[i, 3], -0.04, 0.04
                    )
            if tracker.success and position[i, 0] >= 0.95:
                self.opponent_swing[i] = True
            desired_x = -0.40 if self.opponent_swing[i] else 0.05
            self.opponent_target[i, 0] += np.clip(
                desired_x - self.opponent_target[i, 0], -0.092, 0.024
            )
        self.scene["opponent"].set_joint_position_target(self.opponent_target)
        return super().apply_action(actions, state)

    def robot_sample(self, i):
        robot = self.scene["robot"].data
        return {
            "time": float(self.physics_substeps[i] * self.physics_dt),
            "q": robot.joint_pos[i].tolist(),
            "dq": robot.joint_vel[i].tolist(),
            "action": self.action_manager.action[i].tolist(),
            "target": np.concatenate(
                (
                    self.action_manager.get_term("rail").target[i],
                    self.action_manager.get_term("arm").target[i],
                )
            ).tolist(),
            "policy_input_time": float(self.last_policy_time[i]),
            "policy_distribution": None
            if self.sampling_log is None
            else self.sampling_log.sample(i),
            "policy_input": None
            if self.last_policy_input is None
            else self.last_policy_input[i].tolist(),
        }

    def _observe_physics(self, backend):
        super()._observe_physics(backend)
        if not hasattr(self, "opponent_contact"):
            return
        contact = self.opponent_contact.read()
        position = self.scene["ball"].data.root_link_pos_w
        velocity = self.scene["ball"].data.root_link_lin_vel_w
        cooperative = self.aim_profile == "cooperative"
        if cooperative:
            table = self._table_contacts.read().reshape(self.num_envs, 4, 7)
            body_position = backend.get_body_pos_w(self.cooperative_body_ids)[:, 0]
            body_velocity = backend.get_body_lin_vel_w(self.cooperative_body_ids)[:, 0]
            body_omega = backend.get_body_ang_vel_w(self.cooperative_body_ids)[:, 0]
            body_quat = backend.get_body_quat_w(self.cooperative_body_ids)[:, 0]
        for i, tracker in enumerate(self.return_trackers):
            now = float(self.physics_substeps[i] * self.physics_dt)
            diagnostic = {}
            if cooperative:
                normal = rotate_normal(body_quat[i])
                diagnostic = {
                    "body_position": body_position[i].tolist(),
                    "body_velocity": body_velocity[i].tolist(),
                    "body_angular_velocity": body_omega[i].tolist(),
                    "actual_normal": normal.tolist(),
                    "issued_target": self.opponent_target[i].tolist(),
                }
                patch = table[i]
                found = patch[:, 0] > 0
                top = bool(
                    np.any(found)
                    and np.all(
                        (np.abs(patch[found, 6]) >= 0.9)
                        & (np.abs(patch[found, 3] - 0.76) <= 0.006)
                        & (np.abs(patch[found, 1]) <= 1.37)
                        & (np.abs(patch[found, 2]) <= 0.7625)
                    )
                )
                opponent_table = top and position[i, 0] > 0
                if opponent_table and not self.cooperative_table_touch[i]:
                    self.opponent_events[i].append(
                        {
                            "kind": "opponent_bounce",
                            "time": now,
                            "position": position[i].tolist(),
                            "velocity": velocity[i].tolist(),
                            **diagnostic,
                        }
                    )
                if (
                    self.cooperative_table_touch[i]
                    and not np.any(found)
                    and position[i, 0] > 0
                    and velocity[i, 2] > 0
                    and not self.cooperative_contact_started[i]
                ):
                    self.cooperative_bounce_released[i] = True
                    self.opponent_events[i].append(
                        {
                            "kind": "opponent_bounce_release",
                            "time": now,
                            "position": position[i].tolist(),
                            "velocity": velocity[i].tolist(),
                            **diagnostic,
                        }
                    )
                self.cooperative_table_touch[i] = opponent_table
            if tracker.hit_time is not None and self.current_hit_sample[i] is None:
                self.current_hit_sample[i] = self.robot_sample(i)
            if tracker.success and not self.recorded[i]:
                self.rally_records[i].append(
                    {
                        "events": [asdict(e) for e in tracker.events],
                        "hit_sample": self.current_hit_sample[i],
                    }
                )
                self.recorded[i] = True
            touching = contact[i, 0] > 0
            yaw = float(self.scene["opponent"].data.joint_pos[i, 3]) if self.lateral_aim else 0.0
            face_normal = (
                normal
                if cooperative
                else [-0.94741754 * np.cos(yaw), -0.94741754 * np.sin(yaw), 0.32]
            )
            alignment = float(abs(np.dot(contact[i, 1:], face_normal)))
            if touching and alignment < 0.9:
                self.rally_failed[i] = True  # Finite cylinder rim is not a playable face.
                self.rally_failure_reason[i] = "opponent_rim_contact"
            if touching and not self.opponent_touch[i]:
                if cooperative:
                    self.cooperative_contact_started[i] = True
                self.opponent_events[i].append(
                    {
                        "kind": "contact",
                        "time": now,
                        "position": position[i].tolist(),
                        "velocity": velocity[i].tolist(),
                        "normal": contact[i, 1:].tolist(),
                        "planar_alignment": alignment,
                        "aim_y": float(self.opponent_aim_y[i]),
                        **diagnostic,
                    }
                )
            if self.opponent_touch[i] and not touching:
                if cooperative:
                    self.cooperative_contact_released[i] = True
                self.opponent_swing[i] = False
                self.opponent_events[i].append(
                    {
                        "kind": "release",
                        "time": now,
                        "position": position[i].tolist(),
                        "velocity": velocity[i].tolist(),
                        **diagnostic,
                    }
                )
                self.opponent_aim_y[i] = self._draw_opponent_aim()
                if tracker.success and velocity[i, 0] < -0.5:
                    self.return_trackers[i] = self._new_tracker()
                    self.return_trackers[i].observe(now, position[i], velocity[i], set())
                    self._previous_contacts[i] = set()
                    self.recorded[i] = False
                    self.current_hit_sample[i] = None
                    # Ball reward/reference state only. Never reset robot or visual history.
                    reward_total = self.reward_contributions[i].copy()
                    self._reset_ball_return_state(np.asarray([i]))
                    self.reward_contributions[i] = reward_total
                    # The reference predictor returns a leg-local duration; sensors
                    # and event timestamps retain the continuous rally clock.
                    self.reference_time[i] += now
                else:
                    self.rally_failed[i] = True
                    self.rally_failure_reason[i] = "invalid_opponent_release"
            self.opponent_touch[i] = touching
            if position[i, 2] < 0.1 or abs(position[i, 0]) > 3:
                self.rally_failed[i] = True
                self.rally_failure_reason[i] = "ball_out_of_bounds"


class PhysicalRallyTrainingEnv(PhysicalRallyEnv):
    """Capture complete rally outcomes before framework auto-reset."""

    def __init__(
        self, cfg, backend, num_envs, predictor, *, lateral_aim=False, aim_profile="random"
    ):
        self.rollout_steps = 0
        self.rollout_rewards = Counter()
        self.rollout_events = Counter()
        self.rollout_groups = []
        self.rollout_phase_steps = 0
        self.release_records = [[] for _ in range(num_envs)]
        self.log_group_ids = np.full(num_envs, -1, dtype=np.int64)
        super().__init__(
            cfg, backend, num_envs, predictor, lateral_aim=lateral_aim, aim_profile=aim_profile
        )

    def _on_reset_state_committed(self, env_ids):
        super()._on_reset_state_committed(env_ids)
        for i in env_ids:
            self.release_records[i] = []
            self.log_group_ids[i] += 1

    def _record_releases(self):
        """Copy post-reward frame diagnostics; never evaluate reward terms again."""
        scale = self.step_dt if self._cfg.scale_rewards_by_dt else 1.0
        for i, events in enumerate(self.step_return_events):
            releases = [event for event in events if event.kind == "paddle_release"]
            if not releases:
                continue
            rates = {
                name: float(values[0])
                for name, values in self.reward_manager.get_active_iterable_terms(i)
            }
            contributions = {name: value * scale for name, value in rates.items()}
            for event in releases:
                self.release_records[i].append(
                    {
                        "environment_id": i,
                        "group_id": int(self.log_group_ids[i]),
                        "leg": len(self.release_records[i]) + 1,
                        "frame_end_time": float(self.physics_substeps[i] * self.physics_dt),
                        "robot_sample": deepcopy(self.robot_sample(i)),
                        "release_event": asdict(event),
                        "frame_events": [asdict(item) for item in events],
                        "predicted_net_position": self.predicted_net_position[i].tolist(),
                        "predicted_net_valid": bool(self.predicted_net_valid[i]),
                        "predicted_landing_position": self.predicted_landing_position[i].tolist(),
                        "predicted_landing_valid": bool(self.predicted_landing_valid[i]),
                        "reward_rates": rates.copy(),
                        "step_dt": float(self.step_dt),
                        "reward_scale": float(scale),
                        "frame_reward_contributions": contributions.copy(),
                        "frame_reward_total": float(self.reward_buf[i]),
                        "reward_scope": "whole control frame; not exclusive to release substep",
                    }
                )

    def update_state(self, state):
        state = super().update_state(state)
        self._record_releases()
        self.rollout_steps += self.num_envs
        self.rollout_phase_steps += int(np.count_nonzero(self.observed_return_phase.return_seen))
        for name in self.reward_manager.active_terms:
            self.rollout_rewards[name] += (
                state.info["log"][f"reward/{name}"] * self.num_envs * self.step_dt
            )
        self.rollout_events.update(e.kind for events in self.step_return_events for e in events)
        for i in np.flatnonzero(state.terminated | state.truncated):
            self.rollout_groups.append(
                {
                    "legal_returns": len(self.rally_records[i]),
                    "longest_streak": len(self.rally_records[i]),
                    "records": deepcopy(self.rally_records[i]),
                    "opponent_events": deepcopy(self.opponent_events[i]),
                    "current_events": [asdict(e) for e in self.return_trackers[i].events],
                    "current_hit_sample": deepcopy(self.current_hit_sample[i]),
                    "release_records": deepcopy(self.release_records[i]),
                    "safety": bool(self.robot_feedback.safety_latched[i]),
                    "failure": self.return_trackers[i].failure_reason
                    or self.rally_failure_reason[i],
                    "timeout": bool(self.termination_manager.get_term("deadline")[i]),
                    "steps": int(self.episode_length_buf[i]),
                    "reward_budgets": dict(
                        zip(
                            self.reward_manager.active_terms,
                            self.reward_contributions[i].tolist(),
                            strict=True,
                        )
                    ),
                    "terminal_robot_sample": self.robot_sample(i),
                }
            )
        return state

    def drain_rollout_statistics(self):
        result = {
            "environment_steps": self.rollout_steps,
            "reward_budgets": dict(self.rollout_rewards),
            "event_counts": dict(self.rollout_events),
            "completed_groups": self.rollout_groups,
            "phase_active_environment_steps": self.rollout_phase_steps,
        }
        self.rollout_steps = 0
        self.rollout_rewards = Counter()
        self.rollout_events = Counter()
        self.rollout_groups = []
        self.rollout_phase_steps = 0
        return result
