"""Offline incoming-feed measurements, isolated from robot control (ADR-0011).

Native MuJoCo is used only for this diagnostic. Robot/rail collisions are
disabled so the incoming trajectory can be measured independently of a policy.
Table/net/floor geometry, contact parameters and the physics step are retained.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, cast

import numpy as np

from unilab.tasks.manipulation.table_tennis.ball_aerodynamics import BallAerodynamicsCfg
from unilab.tasks.manipulation.table_tennis.ball_launcher import BallLaunch
from unilab.tasks.manipulation.table_tennis.feed_events import IncomingFeedTracker


def validate_direct_feeds(
    launches: list[BallLaunch],
    *,
    model_file: str,
    candidate_x: float,
    physics_dt: float | None = None,
    air_drag: BallAerodynamicsCfg | None = None,
    record_trajectory: bool = False,
    observation_dt: float = 0.02,
) -> list[dict[str, Any]]:
    """Replay every sample; optional position traces use actual, fixed-rate observations.

    Trace collection waits for the physical post-bounce apex even without drag.
    Velocities are used for physics/labels, never included in position traces.
    """
    import mujoco as mujoco_runtime

    # The optional SDK's bundled stub does not expose its native entrypoints.
    mujoco = cast(Any, mujoco_runtime)
    model = mujoco.MjModel.from_xml_path(model_file)
    if air_drag is not None and (model.opt.density != 0 or model.opt.viscosity != 0):
        raise ValueError("Explicit air drag must not be combined with native fluid forces")
    if physics_dt is not None and not np.isclose(
        model.opt.timestep, physics_dt, rtol=0, atol=1e-12
    ):
        raise ValueError("Offline feed physics step differs from the evaluation environment")
    allowed = {"ball_geom", "table_top", "floor", "net_mesh", "net_post_pos", "net_post_neg"}
    for first, second in zip(model.pair_geom1, model.pair_geom2, strict=True):
        if {model.geom(first).name, model.geom(second).name} - allowed:
            raise ValueError("Feed isolation does not support explicit robot contact pairs")
    for geom in range(model.ngeom):
        if model.geom(geom).name not in allowed:
            model.geom_contype[geom] = model.geom_conaffinity[geom] = 0
    data = mujoco.MjData(model)
    qpos = int(model.joint("ball_free").qposadr[0])
    dof = int(model.joint("ball_free").dofadr[0])
    ball = model.geom("ball_geom").id
    ball_body = int(model.geom_bodyid[ball])
    ball_radius = float(model.geom_size[ball, 0])
    ball_table_pair = model.pair("ball_table_contact").id
    contact_labels = {
        model.geom(name).id: label
        for name, label in (
            ("table_top", "table"),
            ("floor", "floor"),
            ("net_mesh", "net"),
            ("net_post_pos", "net"),
            ("net_post_neg", "net"),
        )
    }
    dt = float(model.opt.timestep)
    trace_steps = 1
    if record_trajectory:
        if not np.isfinite(observation_dt) or observation_dt < dt:
            raise ValueError("Observation interval must be finite and at least one physics step")
        trace_steps = round(observation_dt / dt)
        if not np.isclose(trace_steps * dt, observation_dt, rtol=0, atol=1e-12):
            raise ValueError("Observation interval must be an integer number of physics steps")
    records = []
    for index, launch in enumerate(launches):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        data.qpos[qpos : qpos + 3] = launch.position
        data.qvel[dof : dof + 3] = launch.linear_velocity
        data.qvel[dof + 3 : dof + 6] = 0
        mujoco.mj_forward(model, data)
        episode = IncomingFeedTracker()
        crossing = None
        crossing_time = None
        net_clearance = None
        peak = None
        apex_position = None
        apex_time = None
        free_ascent = False
        observation_times: list[float] = []
        observed_positions: list[list[float]] = []
        for step in range(round(1.8 / dt)):
            if record_trajectory and step % trace_steps == 0:
                observation_times.append(float(data.time))
                observed_positions.append(data.qpos[qpos : qpos + 3].tolist())
            previous = data.qpos[qpos : qpos + 3].copy()
            previous_time = float(data.time)
            previous_vz = float(data.qvel[dof + 2])
            if air_drag is not None:
                data.xfrc_applied[ball_body, :3] = air_drag.force(
                    data.qvel[dof : dof + 3], radius=ball_radius
                )
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            current = data.qpos[qpos : qpos + 3].copy()
            labels = set()
            for contact in data.contact[: data.ncon]:
                if contact.geom1 == ball:
                    other = contact.geom2
                elif contact.geom2 == ball:
                    other = contact.geom1
                else:
                    continue
                if other in contact_labels:
                    labels.add(contact_labels[other])
            episode.observe(float(data.time), current, data.qvel[dof : dof + 3], labels)
            edge = -episode.net_half_thickness - episode.ball_radius
            if previous[0] > edge >= current[0]:
                fraction = (edge - previous[0]) / (current[0] - previous[0])
                height = previous[2] + fraction * (current[2] - previous[2])
                net_clearance = float(height - episode.ball_radius - episode.net_top_z)
            if episode.receiver_bounced:
                peak = max(peak or 0.0, float(current[2] - episode.table_z))
                if "table" not in labels and data.qvel[dof + 2] > 0:
                    free_ascent = True
                if free_ascent and previous_vz > 0 >= data.qvel[dof + 2]:
                    fraction = previous_vz / (previous_vz - data.qvel[dof + 2])
                    apex_position = (previous + fraction * (current - previous)).tolist()
                    apex_time = previous_time + fraction * dt
            if crossing is None and previous[0] > candidate_x >= current[0]:
                fraction = (candidate_x - previous[0]) / (current[0] - previous[0])
                crossing = previous + fraction * (current - previous)
                crossing_time = previous_time + fraction * dt
                if air_drag is None and not record_trajectory:
                    break
            if (air_drag is not None or record_trajectory) and apex_position is not None:
                break
            if episode.done:
                break
        valid = episode.incoming_crossing_time is not None and episode.receiver_bounced
        records.append(
            {
                "serve_id": index,
                "physics_dt": dt,
                "candidate_x": candidate_x,
                "air_drag_enabled": air_drag is not None,
                "air_density": air_drag.air_density if air_drag is not None else None,
                "drag_coefficient": air_drag.drag_coefficient if air_drag is not None else None,
                "ball_mass_kg": float(model.body_mass[ball_body]),
                "ball_radius_m": ball_radius,
                "ball_table_friction": model.pair_friction[ball_table_pair].tolist(),
                "ball_table_condim": int(model.pair_dim[ball_table_pair]),
                "ball_table_solref": model.pair_solref[ball_table_pair].tolist(),
                "ball_table_solimp": model.pair_solimp[ball_table_pair].tolist(),
                "position": launch.position,
                "velocity": launch.linear_velocity,
                "angular_velocity": [0.0, 0.0, 0.0],
                "feed_valid": valid,
                "feed_invalid_reason": None
                if valid
                else episode.failure_reason or "no_receiver_bounce",
                "incoming_crossing_time": episode.incoming_crossing_time,
                "net_bottom_clearance_m": net_clearance,
                "receiver_bounce_time": episode.receiver_bounce_time,
                "receiver_bounce_position": episode.receiver_bounce_position,
                "rebound_peak_above_table_m": peak,
                "rebound_apex_position": apex_position,
                "rebound_apex_time": apex_time,
                "candidate_time": crossing_time,
                "candidate_position": crossing.tolist() if crossing is not None else None,
            }
        )
        if record_trajectory:
            label_valid = valid and apex_position is not None and apex_time is not None
            records[-1].update(
                observation_dt=observation_dt,
                observation_times=observation_times,
                observed_positions=observed_positions,
                apex_label_valid=label_valid,
                apex_label_invalid_reason=None
                if label_valid
                else episode.failure_reason or "no_complete_rebound_apex",
            )
    return records


def summarize_feed_validation(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep raw sample count separate from legal and complete-label subsets."""
    ranges = {}
    for name in (
        "net_bottom_clearance_m",
        "receiver_bounce_position",
        "rebound_peak_above_table_m",
        "candidate_position",
        "candidate_time",
        "rebound_apex_position",
        "rebound_apex_time",
    ):
        values = [row[name] for row in records if row[name] is not None]
        ranges[name] = (
            {
                "samples": len(values),
                "min": np.min(values, axis=0).tolist(),
                "max": np.max(values, axis=0).tolist(),
            }
            if values
            else None
        )
    return {
        "samples": len(records),
        "legal_feeds": sum(row["feed_valid"] for row in records),
        "invalid_reasons": dict(
            Counter(row["feed_invalid_reason"] for row in records if not row["feed_valid"])
        ),
        "ranges": ranges,
        "robot_and_rail_collisions_disabled": True,
        "air_drag_enabled": records[0]["air_drag_enabled"] if records else None,
        "physics": {
            name: records[0][name]
            for name in (
                "air_density",
                "drag_coefficient",
                "ball_mass_kg",
                "ball_radius_m",
                "ball_table_friction",
                "ball_table_condim",
                "ball_table_solref",
                "ball_table_solimp",
            )
        }
        if records
        else None,
        "physics_dt": records[0]["physics_dt"] if records else None,
        "candidate_x": records[0]["candidate_x"] if records else None,
        "complete_rebound_apex_samples": sum(
            row["rebound_apex_position"] is not None for row in records
        ),
        "candidate_crossing_samples": sum(row["candidate_position"] is not None for row in records),
    }
