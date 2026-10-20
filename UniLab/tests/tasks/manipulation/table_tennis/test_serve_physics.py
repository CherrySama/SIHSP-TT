"""Slow service acceptance against actual ball/table contacts."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from scripts.tools.preview_panthera_ball_launcher import _load_preview_model

from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    ServeLauncherCfg,
    sample_ball_launch,
)


def measure_serve(model, data, launch):
    """Measure slow-feed geometry using only simulated positions and contacts."""
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    qpos = int(model.joint("ball_free").qposadr[0])
    dof = int(model.joint("ball_free").dofadr[0])
    data.qpos[qpos : qpos + 3] = launch.position
    data.qvel[dof : dof + 3] = launch.linear_velocity
    data.qvel[dof + 3 : dof + 6] = 0.0
    mujoco.mj_forward(model, data)
    dt = float(model.opt.timestep)
    ball, table = model.geom("ball_geom").id, model.geom("table_top").id
    nets = {model.geom(name).id for name in ("net_mesh", "net_post_pos", "net_post_neg")}
    contacts = []
    touching = False
    net_time = net_height = crossing = None
    peak = 0.0
    for _ in range(round(1.5 / dt)):
        previous = data.qpos[qpos : qpos + 3].copy()
        previous_time = float(data.time)
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        current = data.qpos[qpos : qpos + 3].copy()
        pairs = [{c.geom1, c.geom2} for c in data.contact[: data.ncon]]
        assert all(not (ball in pair and pair & nets) for pair in pairs)
        contact = {ball, table} in pairs
        if contact and not touching:
            contacts.append((float(data.time), current.copy()))
            assert len(contacts) <= 2
            if len(contacts) == 1:
                assert net_time is None and 0.026 < current[0] < 1.35
            else:
                assert net_time is not None and -1.1 <= current[0] <= -0.9
        touching = contact
        if previous[0] > 0 >= current[0]:
            fraction = previous[0] / (previous[0] - current[0])
            net_time = previous_time + fraction * dt
            net_height = float(previous[2] + fraction * (current[2] - previous[2]))
            assert len(contacts) == 1 and net_height > 0.9325
        if len(contacts) == 2:
            peak = max(peak, float(current[2] - 0.76))
        before, after = previous[0] + 1.39, current[0] + 1.39
        if crossing is None and before > 0 >= after:
            assert len(contacts) == 2
            fraction = before / (before - after)
            crossing = previous + fraction * (current - previous)
        if crossing is not None and len(contacts) == 2 and peak > 0.1 and data.qvel[dof + 2] < 0:
            break
    assert crossing is not None and net_time is not None and len(contacts) == 2
    assert 0.28 <= peak <= 0.36
    return {
        "opponent_bounce_x": float(contacts[0][1][0]),
        "receiver_bounce_x": float(contacts[1][1][0]),
        "rebound_peak": peak,
        "net_clearance": net_height - 0.9325,
    }


def serves(seed=20261004, count=64):
    cfg = ServeLauncherCfg()
    rng = np.random.default_rng(seed)
    launches = [sample_ball_launch(rng, cfg) for _ in range(count)]
    for y, speed, bounce, peak in product(
        cfg.lateral_range, cfg.speed_range, cfg.receiver_bounce_range, cfg.receiver_peak_range
    ):
        launches.append(
            sample_ball_launch(
                rng,
                replace(
                    cfg,
                    lateral_range=(y, y),
                    speed_range=(speed, speed),
                    receiver_bounce_range=(bounce, bounce),
                    receiver_peak_range=(peak, peak),
                ),
            )
        )
    return launches


def test_fixed_baseline_then_random_and_boundary_serves_follow_service_geometry():
    model = _load_preview_model(robot_collisions=False)
    data = mujoco.MjData(model)
    cfg = replace(
        ServeLauncherCfg(),
        lateral_range=(0.0, 0.0),
        speed_range=(2.9, 2.9),
        receiver_bounce_range=(-0.94, -0.94),
        receiver_peak_range=(0.32, 0.32),
    )
    measure_serve(model, data, sample_ball_launch(np.random.default_rng(7), cfg))
    for launch in serves():
        assert launch.position[0] == pytest.approx(1.42)
        assert -3.0 <= launch.linear_velocity[0] <= -2.8
        measure_serve(model, data, launch)


def test_finer_timestep_preserves_service_geometry_and_height():
    model = _load_preview_model(robot_collisions=False)
    data = mujoco.MjData(model)
    for launch in serves(count=4):
        model.opt.timestep = 0.00025
        base = measure_serve(model, data, launch)
        model.opt.timestep = 0.000125
        finer = measure_serve(model, data, launch)
        assert abs(base["receiver_bounce_x"] - finer["receiver_bounce_x"]) <= 0.025
        assert abs(base["rebound_peak"] - finer["rebound_peak"]) <= 0.015
