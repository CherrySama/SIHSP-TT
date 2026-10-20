"""Independent direct-feed contact, drag and incoming-flight checks."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

pytest.importorskip("mujoco")

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.manipulation.table_tennis.ball_aerodynamics import BallAerodynamicsCfg
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    DirectFeedLauncherCfg,
    load_pace_short_feed,
    sample_ball_launch,
)
from unilab.tasks.manipulation.table_tennis.feed_validation import validate_direct_feeds

_SCENE = str(ASSETS_ROOT_PATH / "robots/panthera/scene.xml")


def test_short_profile_and_actual_drag_trajectory_keep_contact_physics():
    launcher, air = load_pace_short_feed()
    assert launcher.speed_range == (5.2, 5.7)
    assert launcher.lateral_speed_range == (-0.36, 0.36)
    assert launcher.vertical_speed_range == (1.5, 1.9)
    assert air.drag_coefficient == 0.4378
    fixed = replace(
        launcher,
        lateral_range=(0, 0),
        speed_range=(5.45, 5.45),
        lateral_speed_range=(-0.2, -0.2),
        vertical_speed_range=(1.7, 1.7),
    )
    feed = sample_ball_launch(np.random.default_rng(0), fixed)
    scene = str(ASSETS_ROOT_PATH / "robots/panthera/scene.xml")
    drag = validate_direct_feeds([feed], model_file=scene, candidate_x=-1.53, air_drag=air)[0]
    vacuum = validate_direct_feeds(
        [feed],
        model_file=scene,
        candidate_x=-1.53,
        air_drag=replace(air, drag_coefficient=0),
    )[0]
    assert drag["feed_valid"] and vacuum["feed_valid"]
    assert drag["receiver_bounce_position"][0] > vacuum["receiver_bounce_position"][0] + 0.1
    assert drag["rebound_apex_time"] > drag["candidate_time"]
    assert drag["rebound_apex_position"][2] >= drag["candidate_position"][2]
    assert drag["ball_mass_kg"] == pytest.approx(0.0027)
    assert drag["ball_radius_m"] == pytest.approx(0.02)
    assert drag["ball_table_friction"][:2] == [0.2, 0.2]
    assert drag["ball_table_condim"] == 3


def test_quadratic_drag_native_substeps_match_free_flight_solution():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""<mujoco>
      <option timestep="0.00025" gravity="0 0 0"/>
      <worldbody><body name="ball"><freejoint/>
        <geom type="sphere" size="0.02" mass="0.0027"/>
      </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    data.qvel[0] = 6.0
    air = BallAerodynamicsCfg()
    for _ in range(1000):
        data.xfrc_applied[1, :3] = air.force(data.qvel[:3], radius=0.02)
        mujoco.mj_step(model, data)
    k = 0.5 * air.air_density * air.drag_coefficient * np.pi * 0.02**2 / 0.0027
    expected_v = 6.0 / (1 + k * 6.0 * data.time)
    expected_x = np.log1p(k * 6.0 * data.time) / k
    assert data.qvel[0] == pytest.approx(expected_v, rel=0.0002)
    assert data.qpos[0] == pytest.approx(expected_x, rel=0.0002)
    np.testing.assert_array_equal(data.qvel[3:], np.zeros(3))


def test_direct_feed_parameter_box_corners_clear_net_and_land_on_receiver_half():
    default = DirectFeedLauncherCfg()
    launches = [
        sample_ball_launch(
            np.random.default_rng(0),
            DirectFeedLauncherCfg(
                lateral_range=(y, y),
                speed_range=(speed, speed),
                lateral_speed_range=(vy, vy),
                vertical_speed_range=(vz, vz),
            ),
        )
        for y, speed, vy, vz in product(
            default.lateral_range,
            default.speed_range,
            default.lateral_speed_range,
            default.vertical_speed_range,
        )
    ]
    records = validate_direct_feeds(
        launches, model_file=_SCENE, candidate_x=-1.53, physics_dt=0.00025
    )
    assert len(records) == 16 and all(row["feed_valid"] for row in records)
    assert min(row["net_bottom_clearance_m"] for row in records) > 0.0
    assert all(-1.37 < row["receiver_bounce_position"][0] < 0 for row in records)


def test_direct_feed_actual_physics_rejects_bad_feed_without_losing_samples():
    rng = np.random.default_rng(31)
    feeds = [sample_ball_launch(rng, DirectFeedLauncherCfg())]
    feeds.append(sample_ball_launch(rng, DirectFeedLauncherCfg(vertical_speed_range=(-2.0, -2.0))))
    records = validate_direct_feeds(feeds, model_file=_SCENE, candidate_x=-1.53)
    assert len(records) == 2
    assert records[0]["feed_valid"] and not records[1]["feed_valid"]
    assert records[1]["feed_invalid_reason"] == "direct_feed_opponent_bounce"
