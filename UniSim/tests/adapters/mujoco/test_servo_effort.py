from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

import mujoco

from unisim import FakeBackend, MuJoCoBackend
from unisim.backend.base import PositionServoEffortView
from unisim.dr.types import ResetRandomizationPayload
from unisim.scene import SceneCfg

MODEL = """<mujoco><compiler angle='radian'/><option timestep='.001'/>
<worldbody><body name='arm' gravcomp='1'>
  <joint name='joint' axis='0 1 0' limited='true' range='-2 2'
    actuatorgravcomp='true' actuatorfrclimited='true' actuatorfrcrange='-20 20'/>
  <geom type='sphere' pos='.3 0 0' size='.06' mass='2' contype='0' conaffinity='0'/>
</body></worldbody><actuator>
  <position name='servo' joint='joint' kp='40' kv='3'
    ctrllimited='false' ctrlrange='-1.5 1.5'
    forcelimited='false' forcerange='-20 20'/>
</actuator></mujoco>"""


def backend(tmp_path: Path, xml: str = MODEL):
    path = tmp_path / "servo.xml"
    path.write_text(xml)
    sim = MuJoCoBackend(SceneCfg(model_file=str(path)), num_envs=2, sim_dt=0.001)
    sim.materialize()
    return sim


def bind(sim):
    return sim.bind_position_servo_effort_control(["joint"], ["servo"])


def caps(velocity, requested):
    return np.full_like(velocity, -20), np.full_like(requested, 20)


def native_force(q, v, ctrl):
    model = mujoco.MjModel.from_xml_string(MODEL)
    data = mujoco.MjData(model)
    data.qpos[:] = q
    data.qvel[:] = v
    data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)
    return data.qfrc_actuator.copy(), data.qfrc_smooth.copy(), data.qfrc_gravcomp.copy()


def test_gravity_is_in_total_limit_and_reconstructed_native_force(tmp_path):
    sim = backend(tmp_path)
    view = bind(sim)
    q, v = np.array([[0.1], [-0.6]]), np.array([[0.2], [-0.3]])
    sim.set_state(np.arange(2), q, v)
    before = sim.get_state(("qpos", "qvel"))
    q, v = before["qpos"].astype(float), before["qvel"].astype(float)
    result = view.compute(q + [[0.1], [-0.1]], lambda v, t: (v * 0 - 2, t * 0 + 2))
    assert np.any(np.abs(result.requested_effort) > 2)
    assert np.all(np.abs(result.applied_effort) <= 2)
    np.testing.assert_allclose(result.velocities, v)
    for i in range(2):
        actual, _, gravity = native_force(q[i], v[i], result.control[i])
        np.testing.assert_allclose(actual, result.applied_effort[i], atol=1e-12)
        np.testing.assert_allclose(gravity, result.gravity_compensation[i], atol=1e-12)
    after = sim.get_state(("qpos", "qvel"))
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
    sim.close()


@pytest.mark.parametrize("target", [-1.0, 1.0])
def test_positive_negative_total_clamp_and_pregravity_pd_clamp(tmp_path, target):
    sim = backend(tmp_path)
    sim.set_state(np.arange(2), np.zeros((2, 1)), np.zeros((2, 1)))
    result = bind(sim).compute(np.full((2, 1), target), caps)
    expected_pd = np.full((2, 1), np.clip(40 * target, -20, 20))
    np.testing.assert_allclose(result.requested_effort, expected_pd + result.gravity_compensation)
    np.testing.assert_allclose(result.applied_effort, np.clip(result.requested_effort, -20, 20))
    for i in range(2):
        force, _, _ = native_force([0], [0], result.control[i])
        np.testing.assert_allclose(force, result.applied_effort[i], atol=1e-12)
    sim.close()


def test_unclipped_native_net_force_and_row_isolation(tmp_path):
    sim = backend(tmp_path)
    q, v = np.array([[0.2], [-0.7]]), np.array([[0.1], [-0.2]])
    sim.set_state(np.arange(2), q, v)
    target = q + 0.01
    result = bind(sim).compute(target, caps)
    np.testing.assert_allclose(result.control, target, atol=1e-12)
    for i in range(2):
        original = native_force(q[i], v[i], target[i])
        converted = native_force(q[i], v[i], result.control[i])
        np.testing.assert_allclose(converted[0], original[0], atol=1e-12)
        np.testing.assert_allclose(converted[1], original[1], atol=1e-12)
    old_row = result.gravity_compensation[1].copy()
    sim.set_state(np.array([0]), np.array([[1.0]]), np.array([[0.4]]))
    fresh = bind(sim).compute(target, caps)
    np.testing.assert_array_equal(fresh.gravity_compensation[1], old_row)
    assert fresh.gravity_compensation[0] != result.gravity_compensation[0]
    sim.close()


def test_compute_refreshes_each_physics_substep(tmp_path):
    sim = backend(tmp_path)
    sim.set_state(np.arange(2), np.array([[0.4], [-0.6]]), np.array([[0.8], [-0.3]]))
    view = bind(sim)
    seen = []

    def pre(_, ctrl):
        result = view.compute(np.zeros((2, 1)), caps)
        seen.append((result.gravity_compensation.copy(), result.velocities.copy()))
        return result.control

    sim.set_pre_step_control(pre)
    sim.step(np.zeros((2, 1)), nsteps=4)
    assert len(seen) == 4
    assert not np.array_equal(seen[0][0], seen[-1][0])
    assert not np.array_equal(seen[0][1], seen[-1][1])
    sim.close()


@pytest.mark.parametrize(
    "bounds",
    [
        (np.zeros((1, 1)), np.ones((1, 1))),
        (np.full((2, 1), np.nan), np.ones((2, 1))),
        (np.ones((2, 1)), np.ones((2, 1))),
        (np.full((2, 1), -21), np.ones((2, 1))),
        (np.zeros((2, 1)), np.full((2, 1), 21)),
    ],
)
def test_bad_bounds_rejected(tmp_path, bounds):
    sim = backend(tmp_path)
    with pytest.raises(ValueError, match="bounds"):
        bind(sim).compute(np.zeros((2, 1)), lambda *_: bounds)
    sim.close()


@pytest.mark.parametrize(
    "old,new",
    [
        ("ctrllimited='false'", "ctrllimited='true'"),
        ("forcelimited='false'", "forcelimited='true'"),
        ("actuatorgravcomp='true'", "actuatorgravcomp='false'"),
        ("actuatorfrclimited='true'", "actuatorfrclimited='false'"),
        ("kp='40'", "kp='40' gear='2'"),
    ],
)
def test_invalid_native_metadata_rejected(tmp_path, old, new):
    sim = backend(tmp_path, MODEL.replace(old, new))
    with pytest.raises(NotImplementedError):
        bind(sim)
    sim.close()


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_float32_authored_boundary_roundtrip_is_not_a_range_relaxation(tmp_path, side):
    xml = MODEL.replace("ctrlrange='-1.5 1.5'", "ctrlrange='-0.1 1.7'")
    sim = backend(tmp_path, xml)
    try:
        view = bind(sim)
        bound = -0.1 if side == "lower" else 1.7
        target = np.full((2, 1), bound, dtype=np.float32)

        def callback(v, r):
            return np.full_like(r, -20), np.full_like(r, 20)

        actual = view.compute(target, callback)
        expected = view.compute(np.full((2, 1), bound, dtype=np.float64), callback)
        np.testing.assert_array_equal(actual.control, expected.control)
        outside = np.nextafter(target, np.float32(-np.inf if side == "lower" else np.inf))
        with pytest.raises(ValueError, match="authored"):
            view.compute(outside, callback)
        outside64 = np.full((2, 1), np.nextafter(bound, -np.inf if side == "lower" else np.inf))
        with pytest.raises(ValueError, match="authored"):
            view.compute(outside64, callback)
    finally:
        sim.close()


def test_public_metadata_targets_and_unsupported_adapter(tmp_path):
    sim = backend(tmp_path)
    view = bind(sim)
    assert view.kp == (40.0,) and view.kd == (3.0,)
    assert view.effort_lower == (-20.0,) and view.effort_upper == (20.0,)
    assert view.lower == (-20.0,) and view.upper == (20.0,)
    assert view.position_lower == (-1.5,) and view.position_upper == (1.5,)
    for target in (np.full((2, 1), 1.6), np.zeros((1, 1)), np.full((2, 1), np.inf)):
        with pytest.raises(ValueError):
            view.compute(target, caps)
    with pytest.raises(ValueError):
        PositionServoEffortView(
            ("j",),
            ("a",),
            1,
            (0.0,),
            (0.0,),
            (-1.0,),
            (1.0,),
            (-1.0,),
            (1.0,),
            lambda *_: None,
        )
    with pytest.raises(NotImplementedError):
        FakeBackend().bind_position_servo_effort_control(["j"], ["a"])
    sim.close()


def test_existing_view_rejects_model_randomization(tmp_path):
    sim = backend(tmp_path)
    view = bind(sim)
    sim.set_state(
        np.arange(2),
        np.zeros((2, 1)),
        np.zeros((2, 1)),
        randomization=ResetRandomizationPayload(gravity=np.tile([0, 0, -5], (2, 1))),
    )
    with pytest.raises(NotImplementedError, match="unrandomized"):
        bind(sim)
    with pytest.raises(NotImplementedError, match="unrandomized"):
        view.compute(np.zeros((2, 1)), caps)
    sim.close()


def test_callback_receives_copies_and_nonzero_one_sided_bounds_are_valid(tmp_path):
    sim = backend(tmp_path)

    def envelope(v, requested):
        v.fill(1000)
        requested.fill(1000)
        return np.ones((2, 1)), np.full((2, 1), 2.0)

    result = bind(sim).compute(np.zeros((2, 1)), envelope)
    assert (result.velocities == 0).all()
    assert (result.requested_effort != 1000).all()
    assert (result.applied_effort >= 1).all()
    assert (result.applied_effort <= 2).all()
    sim.close()
