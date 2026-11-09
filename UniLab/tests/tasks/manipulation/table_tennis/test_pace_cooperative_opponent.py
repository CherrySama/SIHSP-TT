"""No physical steps: orientation, inverse nominal flight and bounded commands."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from unilab.tasks.manipulation.table_tennis.pace_cooperative_opponent import (
    BASE_NORMAL,
    CooperativeServo,
    face_normal,
    free_flight,
    hermite_target,
    plan_cooperative_contact,
    rotate_normal,
)
from unilab.tasks.manipulation.table_tennis.pace_opponent import materialize_opponent_scene


def test_pitch_scene_actual_geometry_and_default_unchanged(tmp_path):
    source = (
        Path(__file__).resolve().parents[4]
        / "src/unilab/assets/robots/panthera/pace_reference_scene.xml"
    )
    plain, explicit, pitch = [tmp_path / f"{n}.xml" for n in ("plain", "explicit", "pitch")]
    materialize_opponent_scene(source, plain, lateral_aim=True)
    materialize_opponent_scene(source, explicit, lateral_aim=True, cooperative_pitch=False)
    assert plain.read_bytes() == explicit.read_bytes()
    materialize_opponent_scene(source, pitch, lateral_aim=True, cooperative_pitch=True)
    model = mujoco.MjModel.from_xml_path(str(pitch))
    data = mujoco.MjData(model)
    assert model.nu == 5
    for yaw, tilt in [(0.0, 0.0), (0.2, -0.2), (-0.3, 0.25)]:
        data.qpos[model.joint("opponent_yaw").qposadr[0]] = yaw
        data.qpos[model.joint("opponent_pitch").qposadr[0]] = tilt
        mujoco.mj_kinematics(model, data)  # Kinematics only, no simulation.
        actual = data.geom_xmat[model.geom("opponent_face").id].reshape(3, 3)[:, 2]
        np.testing.assert_allclose(face_normal(yaw, tilt), actual, atol=1e-8)
        np.testing.assert_allclose(
            rotate_normal(data.xquat[model.body("opponent").id]), actual, atol=1e-8
        )
    np.testing.assert_allclose(face_normal(0, 0), BASE_NORMAL, atol=1e-8)


def test_nominal_plan_has_consistent_impact_and_landing():
    plan = plan_cooperative_contact([0.7, 0.1, 0.90], [3.5, 0.1, 2.0])
    vin, normal, vp = map(
        np.array, [plan.incoming_velocity, plan.desired_normal, plan.contact_body_velocity]
    )
    simulated_nominal = vin - (1 + plan.nominal_restitution) * np.dot(vin - vp, normal) * normal
    np.testing.assert_allclose(simulated_nominal, plan.desired_outgoing_velocity, atol=1e-10)
    end, _ = free_flight(plan.incoming_position, plan.desired_outgoing_velocity, 0.5)
    np.testing.assert_allclose(end, plan.target_landing, atol=0.002)
    with pytest.raises(ValueError):
        plan_cooperative_contact([1.3, 0, 1], [3, 0, 1])


def test_servo_limits_and_no_bounce_no_plan():
    servo = CooperativeServo()
    args = (
        0.0,
        np.array([0.7, 0.1, 0.9]),
        np.array([3.5, 0.1, 2]),
        np.array([1.45, 0, 1.1]),
        np.zeros(3),
    )
    np.testing.assert_array_equal(
        servo.command(*args, bounce_released=False, contact_started=False, contact_released=False),
        np.zeros(5),
    )
    assert servo.plan is None
    target = servo.command(
        *args, bounce_released=True, contact_started=False, contact_released=False
    )
    assert np.all(np.abs(target[3:]) <= 0.04)
    assert -0.092 <= target[0] <= 0.024
    np.testing.assert_allclose(
        hermite_target(np.zeros(3), np.zeros(3), np.ones(3), np.zeros(3), 0.2, 0.2), np.ones(3)
    )
