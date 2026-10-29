"""Reproducible, headless validation of the unregistered PACE interfaces."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.manipulation.table_tennis.apex_predictor import load_apex_model
from unilab.tasks.manipulation.table_tennis.pace_actions import PaceRailPositionAction
from unilab.tasks.manipulation.table_tennis.pace_env import (
    build_pace_interface_cfg,
    make_pace_interface_env,
)


def validate_pace_interfaces(
    checkpoint: Path,
    output_dir: Path,
    *,
    seed: int = 7,
    num_envs: int = 2,
    minimum_balls: int = 16,
) -> dict[str, Any]:
    """Hold nominal targets and record every completed ball, without rejection.

    Stop after a control step completes at least minimum_balls. All balls ending
    on that step are included, so the actual count can exceed the request. This
    is a runtime probe, not a trained-policy success-rate evaluation.
    """
    if minimum_balls < 1 or num_envs < 1:
        raise ValueError("minimum_balls and num_envs must be positive")
    predictor = load_apex_model(checkpoint)
    output_dir.mkdir(parents=True, exist_ok=False)
    cfg = build_pace_interface_cfg(seed=seed)
    env = make_pace_interface_env(cfg, predictor, num_envs=num_envs)
    records: list[dict[str, Any]] = []
    ready_at: list[float] = []
    episode_numbers = np.zeros(num_envs, dtype=int)
    per_env_events: list[list[dict[str, Any]]] = [[] for _ in range(num_envs)]
    per_env_contacts: list[list[dict[str, Any]]] = [[] for _ in range(num_envs)]
    started = time.perf_counter()
    control_steps = 0
    maximum_arm_speed = 0.0
    maximum_rail_force = 0.0
    try:
        env.init_state()
        launch_position = env.scene["ball"].data.root_link_pos_w.copy()
        launch_velocity = env.scene["ball"].data.root_link_lin_vel_w.copy()
        with (output_dir / "control_steps.jsonl").open("w") as traces:
            while len(records) < minimum_balls:
                state = env.step(np.zeros((num_envs, 7), dtype=np.float32))
                control_steps += 1
                times = env.physics_substeps * env.physics_dt
                snapshot = env.sensor.snapshot(times)
                maximum_arm_speed = max(
                    maximum_arm_speed,
                    float(np.max(np.abs(env.scene["robot"].data.joint_vel[:, 1:]))),
                )
                rail = env.action_manager.get_term("rail")
                assert isinstance(rail, PaceRailPositionAction)
                rail_force = rail.force
                maximum_rail_force = max(maximum_rail_force, float(np.max(np.abs(rail_force))))
                for index in range(num_envs):
                    events = [asdict(event) for event in state.info["return"]["events"][index]]
                    per_env_events[index].extend(events)
                    per_env_contacts[index].extend(state.info["return"]["contact_samples"][index])
                    if snapshot.sample_count[index] == 5:
                        ready_at.append(float(times[index]))
                    row = {
                        "env_id": index,
                        "episode": int(episode_numbers[index]),
                        "time_s": float(times[index]),
                        "physical_substeps": int(env.physics_substeps[index]),
                        "sample_count": int(snapshot.sample_count[index]),
                        "history_ready": bool(snapshot.history_ready[index]),
                        "actor": state.obs["obs"][index].tolist(),
                        "ball_position": env.scene["ball"].data.root_link_pos_w[index].tolist(),
                        "ball_velocity": env.scene["ball"].data.root_link_lin_vel_w[index].tolist(),
                        "events": events,
                    }
                    traces.write(json.dumps(row) + "\n")
                done = np.flatnonzero(state.terminated | state.truncated)
                for index in done:
                    tracker = env.return_trackers[index]
                    causes = [
                        name
                        for name in env.termination_manager.active_terms
                        if env.termination_manager.get_term(name)[index]
                    ]
                    records.append(
                        {
                            "env_id": int(index),
                            "episode": int(episode_numbers[index]),
                            "initial_position": launch_position[index].tolist(),
                            "initial_velocity": launch_velocity[index].tolist(),
                            "end_time_s": float(times[index]),
                            "termination_causes": causes,
                            "success": tracker.success,
                            "failure_reason": tracker.failure_reason,
                            "net_contact": tracker.net_contact_seen,
                            "events": per_env_events[index],
                            "contact_samples": per_env_contacts[index],
                        }
                    )
                if len(records) >= minimum_balls:
                    break
                if len(done):
                    env.reset(done)
                    positions = env.scene["ball"].data.root_link_pos_w
                    velocities = env.scene["ball"].data.root_link_lin_vel_w
                    launch_position[done], launch_velocity[done] = positions[done], velocities[done]
                    episode_numbers[done] += 1
                    for index in done:
                        per_env_events[index] = []
                        per_env_contacts[index] = []
        asset = ASSETS_ROOT_PATH / "robots/panthera"
        summary = {
            "kind": "interface_validation_without_trained_policy",
            "seed": seed,
            "requested_minimum_balls": minimum_balls,
            "completed_balls": len(records),
            "num_envs": num_envs,
            "sim_dt": env.physics_dt,
            "control_dt": env.step_dt,
            "actor_dim": env.obs_groups_spec["obs"],
            "critic_dim": env.obs_groups_spec["critic"],
            "action_dim": 7,
            "control_steps": control_steps,
            "first_ready_times_s": sorted(set(ready_at)),
            "maximum_control_sample_arm_speed_rad_s": maximum_arm_speed,
            "maximum_control_sample_rail_force_n": maximum_rail_force,
            "successes": sum(record["success"] for record in records),
            "failure_reasons": dict(
                Counter(
                    record["failure_reason"] or "+".join(record["termination_causes"])
                    for record in records
                    if not record["success"]
                )
            ),
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "scene_sha256": {
                name: hashlib.sha256((asset / name).read_bytes()).hexdigest()
                for name in ("scene.xml", "pace_scene.xml", "panthera.xml")
            },
            "provisional_action_parameters": {
                name: asdict(term) for name, term in cfg.actions.items() if term is not None
            },
            "wall_seconds": time.perf_counter() - started,
            "limits": [
                "No learned policy, reward or PPO update; no return capability claim.",
                "Apex MLP post-apex/post-contact validity remains unverified.",
                "PD gains, action scales and contact debounce remain provisional.",
                "Speed/force maxima are control samples, not physics-substep maxima.",
            ],
        }
        (output_dir / "episodes.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records)
        )
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        env.close()
