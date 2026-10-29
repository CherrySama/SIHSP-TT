"""Independent geometric and native-physics checks for free-flight prediction."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from unilab.tasks.manipulation.table_tennis.ball_aerodynamics import BallAerodynamicsCfg
from unilab.tasks.manipulation.table_tennis.pace_flight import (
    PaceFlightCfg,
    predict_return_flight,
)


def _no_drag(**kwargs):
    return PaceFlightCfg(air_drag=BallAerodynamicsCfg(drag_coefficient=0), **kwargs)


def test_no_drag_batch_matches_analytic_parabolas_and_future_descending_landings():
    p = np.array([[-0.8, 0.2, 1.2], [-1.1, -0.3, 0.95], [-0.5, 0.1, 0.7]])
    v = np.array([[5.0, 0.5, 1.0], [4.0, -0.4, 2.0], [4.0, 0.2, 2.0]])
    cfg = _no_drag()
    result = predict_return_flight(p, v, cfg)
    net_t = -p[:, 0] / v[:, 0]
    land_t = (v[:, 2] + np.sqrt(v[:, 2] ** 2 + 2 * cfg.gravity * (p[:, 2] - 0.78))) / cfg.gravity
    net = p + v * net_t[:, None]
    net[:, 2] -= 0.5 * cfg.gravity * net_t**2
    land = p + v * land_t[:, None]
    land[:, 2] = 0.78
    assert result.net_valid.all() and result.landing_valid.all()
    np.testing.assert_allclose(result.net_time, net_t, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.net_position, net, rtol=0, atol=8e-8)
    np.testing.assert_allclose(result.landing_time, land_t, rtol=0, atol=3e-8)
    np.testing.assert_allclose(result.landing_position, land, rtol=0, atol=2e-7)
    assert result.net_invalid_reason == (None, None, None)
    assert result.landing_invalid_reason == (None, None, None)


def test_low_net_height_and_virtual_landing_before_net_are_independent_predictions():
    result = predict_return_flight(
        np.array([[-1.0, 0, 0.9]]), np.array([[2.0, 0, -1.0]]), _no_drag()
    )
    assert result.net_valid[0] and result.landing_valid[0]
    assert result.net_position[0, 2] < 0.9125
    assert result.net_time[0] > result.landing_time[0]
    # There is deliberately no simulated net/table collision in this model.
    assert result.net_position[0, 2] < 0.76


@pytest.mark.parametrize(
    "x,vx,reason",
    [
        (-0.5, -2, "not_toward_net"),
        (-0.5, 0, "not_toward_net"),
        (0.1, 2, "net_not_in_future"),
        (0, 2, "net_not_in_future"),
    ],
)
def test_impossible_net_crossing_does_not_hide_a_valid_landing(x, vx, reason):
    result = predict_return_flight(np.array([[x, 0, 1.0]]), np.array([[vx, 0, 1.0]]))
    assert not result.net_valid[0] and result.landing_valid[0]
    assert result.net_invalid_reason == (reason,)
    assert result.net_time[0] == 0 and np.all(result.net_position[0] == 0)


def test_no_future_landing_does_not_hide_net_crossing():
    result = predict_return_flight(
        np.array([[-0.1, 0, 0.7], [-0.1, 0, 0.78]]),
        np.array([[4, 0, -1], [4, 0, 0]]),
    )
    assert result.net_valid.all() and not result.landing_valid.any()
    assert result.landing_invalid_reason == ("landing_not_in_future", "landing_not_in_future")
    assert np.all(result.landing_time == 0) and np.all(result.landing_position == 0)


def test_future_landing_inside_first_physics_step_is_not_confused_with_t_zero():
    cfg = _no_drag(horizon=0.00025)
    assert cfg.dt == 0.00025
    p = np.array([[-1.5, 0, 0.78]] * 3)
    v = np.array([[4, 0, 0.0001], [4, 0, 0], [4, 0, -0.0001]])
    result = predict_return_flight(p, v, cfg)
    expected_time = 2 * v[0, 2] / cfg.gravity
    assert result.landing_valid.tolist() == [True, False, False]
    assert result.landing_time[0] == pytest.approx(expected_time, abs=3e-12, rel=0)
    assert result.landing_time[0] > 0
    np.testing.assert_allclose(
        result.landing_position[0], [-1.5 + 4 * expected_time, 0, 0.78], rtol=0, atol=2e-11
    )
    assert np.all(result.landing_time[1:] == 0)
    assert result.landing_invalid_reason[1:] == ("landing_not_in_future", "landing_not_in_future")


def test_substep_apex_above_or_below_plane_resolves_hidden_descending_root():
    cfg = _no_drag(horizon=0.00025)
    gap = np.array([1e-10, 1e-8])
    p = np.column_stack((np.full(2, -1.5), np.zeros(2), 0.78 - gap))
    v = np.array([[4, 0, 0.0001]] * 2)
    result = predict_return_flight(p, v, cfg)
    expected = (0.0001 + np.sqrt(0.0001**2 - 2 * cfg.gravity * gap[0])) / cfg.gravity
    assert result.landing_valid.tolist() == [True, False]
    assert result.landing_time[0] == pytest.approx(expected, abs=3e-12, rel=0)
    assert result.landing_time[1] == 0


def test_default_coupled_drag_keeps_substep_future_root_valid():
    cfg = PaceFlightCfg(horizon=0.00025)
    result = predict_return_flight(np.array([[-1.5, 0, 0.78]]), np.array([[4, 0, 0.0001]]), cfg)
    assert result.landing_valid[0] and result.landing_invalid_reason == (None,)
    assert result.landing_time[0] == pytest.approx(2 * 0.0001 / cfg.gravity, abs=1e-9, rel=0)


def test_landing_bounds_and_net_height_are_not_success_gates():
    result = predict_return_flight(
        np.array([[-0.5, 0, 1.2]]), np.array([[12.0, 10.0, 3.0]]), _no_drag()
    )
    assert result.landing_valid[0]
    assert result.landing_position[0, 0] > 1.37
    assert result.landing_position[0, 1] > 0.7625


def test_horizon_has_finite_missing_values_and_exact_final_partial_step():
    p, v = np.array([[-0.5, 0, 1.0]]), np.array([[4, 0, 0]])
    late = predict_return_flight(p, v, _no_drag(dt=0.05, horizon=0.13))
    assert late.net_valid[0] and late.net_time[0] == pytest.approx(0.125)
    assert not late.landing_valid[0]
    early = predict_return_flight(p, v, _no_drag(dt=0.05, horizon=0.12))
    assert not early.net_valid[0] and not early.landing_valid[0]
    assert early.net_invalid_reason == ("net_not_reached_within_horizon",)
    assert early.landing_invalid_reason == ("no_descending_crossing_within_horizon",)
    assert np.isfinite(early.net_position).all() and np.isfinite(early.landing_time).all()


def test_coupled_drag_uses_full_velocity_norm_and_preserves_batch_row_independence():
    p = np.array([[-1.0, 0, 1.2], [-1.0, 0, 1.2]])
    v = np.array([[5.0, 0, 1.0], [5.0, 5.0, 1.0]])
    result = predict_return_flight(p, v)
    assert result.net_time[1] > result.net_time[0]
    separate = predict_return_flight(p[1:], v[1:])
    np.testing.assert_array_equal(result.net_position[1:], separate.net_position)
    np.testing.assert_array_equal(result.landing_position[1:], separate.landing_position)


def test_drag_rk4_and_event_interpolation_converge_toward_analytic_horizontal_flight():
    p, v = np.array([[-1.0, 0, 1.2]]), np.array([[5.0, 0, 0]])
    cfg = PaceFlightCfg(gravity=0)
    k = (
        0.5
        * cfg.air_drag.air_density
        * cfg.air_drag.drag_coefficient
        * np.pi
        * cfg.radius**2
        / cfg.mass
    )
    exact_t = np.expm1(k) / (k * 5)
    errors = []
    for dt in (0.02, 0.01, 0.005):
        result = predict_return_flight(p, v, replace(cfg, dt=dt))
        errors.append(abs(result.net_time[0] - exact_t))
        assert not result.landing_valid[0]
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 4e-6


def test_numerical_failure_is_finite_and_does_not_poison_other_rows():
    p = np.array([[-1.0, 0, 1.2], [-0.5, 0, 1.2]])
    v = np.array([[1e308, 0, 0], [4.0, 0, 1.0]])
    result = predict_return_flight(p, v)
    assert result.net_invalid_reason[0] == "numerical_failure"
    assert result.landing_invalid_reason[0] == "numerical_failure"
    assert result.net_valid[1] and result.landing_valid[1]
    for values in (
        result.net_position,
        result.net_time,
        result.landing_position,
        result.landing_time,
    ):
        assert np.isfinite(values).all()


def test_inputs_are_not_modified_and_prediction_is_read_only():
    p, v = np.array([[-0.5, 0, 1.2]]), np.array([[4.0, 0, 1.0]])
    saved_p, saved_v = p.copy(), v.copy()
    result = predict_return_flight(p, v)
    np.testing.assert_array_equal(p, saved_p)
    np.testing.assert_array_equal(v, saved_v)
    with pytest.raises(FrozenInstanceError):
        result.net_time = np.zeros(1)
    with pytest.raises(ValueError, match="read-only"):
        result.net_position[0, 0] = 1


def test_empty_release_batch_is_supported():
    result = predict_return_flight(np.empty((0, 3)), np.empty((0, 3)))
    assert result.net_position.shape == (0, 3) and result.net_time.shape == (0,)
    assert result.net_invalid_reason == () and result.landing_invalid_reason == ()


@pytest.mark.parametrize(
    "p,v",
    [
        (np.zeros(3), np.zeros(3)),
        (np.zeros((1, 3)), np.zeros((2, 3))),
        (np.array([[np.nan, 0, 1]]), np.ones((1, 3))),
        (np.ones((1, 3)), np.array([[np.inf, 0, 1]])),
    ],
)
def test_invalid_initial_state_is_rejected(p, v):
    with pytest.raises(ValueError):
        predict_return_flight(p, v)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mass": 0},
        {"radius": -1},
        {"dt": 0},
        {"horizon": -1},
        {"gravity": -1},
        {"dt": float("nan")},
        {"gravity": True},
        {"air_drag": None},
    ],
)
def test_invalid_physics_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PaceFlightCfg(**kwargs)


def _native_free_flight(positions, velocities, cfg):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(f"""<mujoco>
      <option timestep="{cfg.dt}" integrator="implicitfast" gravity="0 0 -{cfg.gravity}"/>
      <worldbody><body name="ball"><freejoint/><geom type="sphere"
        size="{cfg.radius}" mass="{cfg.mass}" contype="0" conaffinity="0"/>
      </body></worldbody></mujoco>""")
    data = mujoco.MjData(model)
    net_time, net_position, land_time, land_position = [], [], [], []
    for initial_p, initial_v in zip(positions, velocities, strict=True):
        mujoco.mj_resetData(model, data)
        data.qpos[:3], data.qvel[:3] = initial_p, initial_v
        net, land = None, None
        for _ in range(round(cfg.horizon / cfg.dt)):
            before, time = data.qpos[:3].copy(), float(data.time)
            data.xfrc_applied[1, :3] = cfg.air_drag.force(data.qvel[:3], radius=cfg.radius)
            mujoco.mj_step(model, data)
            after = data.qpos[:3].copy()
            if net is None and before[0] < 0 <= after[0]:
                f = -before[0] / (after[0] - before[0])
                net = time + cfg.dt * f, before + f * (after - before)
            if land is None and before[2] > cfg.table_z + cfg.radius >= after[2]:
                f = (cfg.table_z + cfg.radius - before[2]) / (after[2] - before[2])
                land = time + cfg.dt * f, before + f * (after - before)
            if net is not None and land is not None:
                break
        assert net is not None and land is not None
        net_time.append(net[0])
        net_position.append(net[1])
        land_time.append(land[0])
        land_position.append(land[1])
    return (
        np.asarray(net_time),
        np.asarray(net_position),
        np.asarray(land_time),
        np.asarray(land_position),
    )


def test_same_drag_predictions_agree_with_independent_native_mujoco_free_flight():
    # Native implicitfast advances at 4 kHz, while RK4 approximates continuous
    # dynamics. Allow 2 mm/1 ms for that integrator difference, not net contact:
    # this reference deliberately contains neither net nor table collision.
    cfg = PaceFlightCfg()
    p = np.array([[-0.8, 0.2, 1.2], [-1.2, -0.3, 1.1], [-0.4, 0.1, 0.9]])
    v = np.array([[4.5, 0.3, 2.2], [7.0, -1, 1.0], [3.0, 1.0, -1.0]])
    native_net_t, native_net_p, native_land_t, native_land_p = _native_free_flight(p, v, cfg)
    result = predict_return_flight(p, v, cfg)
    np.testing.assert_allclose(result.net_time, native_net_t, rtol=0, atol=0.001)
    np.testing.assert_allclose(result.net_position, native_net_p, rtol=0, atol=0.002)
    np.testing.assert_allclose(result.landing_time, native_land_t, rtol=0, atol=0.001)
    np.testing.assert_allclose(result.landing_position, native_land_p, rtol=0, atol=0.002)
    no_drag = predict_return_flight(p, v, _no_drag())
    assert np.max(np.abs(no_drag.landing_position - native_land_p)) > 0.02
