"""Physical parity and cached public-backend incoming-reference checks."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base.backend_factory import create_backend
from unilab.base.scene import SceneCfg
from unilab.tasks.manipulation.table_tennis import pace_reference
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    load_pace_short_feed,
    sample_ball_launch,
)
from unilab.tasks.manipulation.table_tennis.feed_validation import validate_direct_feeds
from unilab.tasks.manipulation.table_tennis.pace_reference import PaceIncomingReference

pytest.importorskip("unisim.backend.mujoco.backend")
mujoco = pytest.importorskip("mujoco")
FOLDER = ASSETS_ROOT_PATH / "robots/panthera"


@pytest.fixture
def reference():
    instance = PaceIncomingReference()
    yield instance
    instance.close()


def test_compiled_shadow_parity_for_ball_table_pair_and_solver():
    main = mujoco.MjModel.from_xml_path(str(FOLDER / "pace_scene.xml"))
    shadow = mujoco.MjModel.from_xml_path(str(FOLDER / "pace_reference_scene.xml"))
    assert shadow.nq == 7 and shadow.nv == 6 and shadow.nu == 0
    assert shadow.nbody == 4  # world, table, net, ball; no robot or rail
    for field in (
        "timestep",
        "gravity",
        "integrator",
        "solver",
        "iterations",
        "tolerance",
        "cone",
        "impratio",
        "density",
        "viscosity",
        "disableflags",
        "enableflags",
    ):
        np.testing.assert_array_equal(getattr(main.opt, field), getattr(shadow.opt, field))
    for name in ("ball_geom", "table_top", "floor", "net_mesh", "net_post_pos", "net_post_neg"):
        for field in (
            "type",
            "size",
            "pos",
            "quat",
            "friction",
            "solref",
            "solimp",
            "condim",
            "contype",
            "conaffinity",
            "margin",
            "gap",
            "priority",
            "solmix",
        ):
            np.testing.assert_array_equal(
                getattr(main.geom(name), field), getattr(shadow.geom(name), field)
            )
    for field in ("pos", "quat", "mass", "inertia", "ipos", "iquat"):
        np.testing.assert_array_equal(
            getattr(main.body("ball"), field), getattr(shadow.body("ball"), field)
        )
    np.testing.assert_array_equal(
        main.body_gravcomp[main.body("ball").id],
        shadow.body_gravcomp[shadow.body("ball").id],
    )
    for field in ("dim", "friction", "solref", "solimp", "margin", "gap"):
        np.testing.assert_array_equal(
            getattr(main.pair("ball_table_contact"), field),
            getattr(shadow.pair("ball_table_contact"), field),
        )


@pytest.mark.parametrize("seed,count", [(7, 8), (83, 16)])
def test_shadow_matches_existing_offline_apex_labels(reference, seed, count):
    launcher, drag = load_pace_short_feed()
    rng = np.random.default_rng(seed)
    launches = [sample_ball_launch(rng, launcher) for _ in range(count)]
    offline = validate_direct_feeds(
        launches,
        model_file=str(FOLDER / "scene.xml"),
        candidate_x=-1.1,
        physics_dt=0.00025,
        air_drag=drag,
        record_trajectory=True,
    )
    result = reference.predict(
        np.asarray([launch.position for launch in launches]),
        np.asarray([launch.linear_velocity for launch in launches]),
    )
    np.testing.assert_array_equal(result.valid, [row["apex_label_valid"] for row in offline])
    assert result.valid.all()
    np.testing.assert_allclose(
        result.apex_position,
        [row["rebound_apex_position"] for row in offline],
        rtol=0,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        result.apex_time, [row["rebound_apex_time"] for row in offline], rtol=0, atol=2e-6
    )
    # Offline calls mj_forward after integration and sees the upcoming contact;
    # solved-contact sensors report it after the following physical step.
    np.testing.assert_allclose(
        result.bounce_time,
        np.array([row["receiver_bounce_time"] for row in offline]) + 0.00025,
        rtol=0,
        atol=1e-12,
    )
    for index, launch in enumerate(launches):
        trajectory = _native_ball_trajectory(launch, result.apex_time[index], drag)
        bounce_step = round(result.bounce_time[index] / 0.00025)
        np.testing.assert_allclose(
            result.bounce_position[index], trajectory[bounce_step], rtol=0, atol=2e-6
        )


def _native_ball_trajectory(launch, apex_time, drag):
    """Independent native replay, with the existing offline collision isolation."""
    model = mujoco.MjModel.from_xml_path(str(FOLDER / "scene.xml"))
    allowed = {"ball_geom", "table_top", "floor", "net_mesh", "net_post_pos", "net_post_neg"}
    for geom in range(model.ngeom):
        if model.geom(geom).name not in allowed:
            model.geom_contype[geom] = model.geom_conaffinity[geom] = 0
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    qadr, vadr = int(model.joint("ball_free").qposadr[0]), int(model.joint("ball_free").dofadr[0])
    data.qpos[qadr : qadr + 3] = launch.position
    data.qvel[vadr : vadr + 3] = launch.linear_velocity
    body = int(model.body("ball").id)
    mujoco.mj_forward(model, data)
    positions = [data.qpos[qadr : qadr + 3].copy()]
    for _ in range(int(np.ceil(apex_time / 0.00025))):
        data.xfrc_applied[body, :3] = drag.force(data.qvel[vadr : vadr + 3], radius=0.02)
        mujoco.mj_step(model, data)
        positions.append(data.qpos[qadr : qadr + 3].copy())
    return np.asarray(positions)


def test_every_shadow_physical_position_matches_native_trajectory(reference):
    launcher, drag = load_pace_short_feed()
    launch = sample_ball_launch(np.random.default_rng(7), launcher)
    positions = [np.asarray(launch.position)]
    backend = reference.backend
    assert backend is not None

    def observe(sim):
        reference._observe_physics(sim)
        positions.append(sim.get_body_pos_w(sim.get_body_ids(["ball"]))[0, 0].copy())

    backend.set_post_step_observer(observe)
    result = reference.predict(np.array([launch.position]), np.array([launch.linear_velocity]))
    native = _native_ball_trajectory(launch, result.apex_time[0], drag)
    np.testing.assert_allclose(np.asarray(positions)[: len(native)], native, rtol=0, atol=2e-6)


def test_predict_never_mutates_separate_main_backend(reference):
    main = create_backend("mujoco", SceneCfg(model_file=str(FOLDER / "pace_scene.xml")), 1, 0.00025)
    try:
        main.materialize()
        before = main.get_state(("qpos", "qvel", "ctrl"))
        launch = sample_ball_launch(np.random.default_rng(19), load_pace_short_feed()[0])
        reference.predict(np.array([launch.position]), np.array([launch.linear_velocity]))
        after = main.get_state(("qpos", "qvel", "ctrl"))
        for key in before:
            np.testing.assert_array_equal(after[key], before[key])
    finally:
        main.cleanup_scene_assets()


def test_cache_reused_across_varying_batches_and_empty_input(monkeypatch):
    original = pace_reference.create_backend
    constructed = []
    materializations = []

    def counted(*args, **kwargs):
        backend = original(*args, **kwargs)
        constructed.append(backend)
        original_materialize = backend.materialize

        def materialize():
            materializations.append(1)
            original_materialize()

        monkeypatch.setattr(backend, "materialize", materialize)
        return backend

    monkeypatch.setattr(pace_reference, "create_backend", counted)
    instance = PaceIncomingReference()
    try:
        p, v = np.array([[-0.7, 0, 1.05]]), np.array([[0, 0, 0]])
        first = instance.predict(p, v)
        second = instance.predict(np.repeat(p, 2, axis=0), np.repeat(v, 2, axis=0))
        assert len(constructed) == 1 and instance.backend is constructed[0]
        assert len(materializations) == 1
        np.testing.assert_array_equal(
            second.apex_position, np.repeat(first.apex_position, 2, axis=0)
        )
        empty = instance.predict(np.empty((0, 3)), np.empty((0, 3)))
        assert empty.apex_position.shape == (0, 3) and empty.reason == ()
    finally:
        instance.close()
        instance.close()
    assert instance.backend is None
    with pytest.raises(RuntimeError, match="closed"):
        instance.predict(p, v)


def test_close_does_not_retain_backend_through_callback_or_sensor_readers():
    instance = PaceIncomingReference()
    assert instance.backend is not None
    handle = weakref.ref(instance.backend)
    instance.close()
    gc.collect()
    assert handle() is None


@pytest.mark.parametrize(
    "position,velocity,reason",
    [
        ([0, 0, 0.85], [0, 0, 0], "incoming_net_contact"),
        ([0.7, 0, 0.81], [0, 0, -1], "first_bounce_not_own_half"),
        ([-0.7, 0, 0.02], [0, 0, -1], "floor_contact"),
        ([-0.7, 0.78, 0.73], [0, -1, 0], "non_playing_surface_contact"),
    ],
)
def test_invalid_reference_is_explicit_and_all_numeric_slots_finite(
    reference, position, velocity, reason
):
    result = reference.predict(np.array([position]), np.array([velocity]))
    assert result.valid.tolist() == [False] and result.reason == (reason,)
    for value in (
        result.apex_position,
        result.apex_time,
        result.bounce_position,
        result.bounce_time,
    ):
        assert np.isfinite(value).all()
        assert not value.any()


def test_input_validation_and_timeout():
    with pytest.raises(ValueError, match="4 kHz"):
        PaceIncomingReference(physics_dt=0.001)
    with pytest.raises(ValueError, match="positive"):
        PaceIncomingReference(max_seconds=0)
    instance = PaceIncomingReference(max_seconds=0.001)
    try:
        for p, v in [
            (np.zeros(3), np.zeros(3)),
            (np.zeros((1, 3)), np.zeros((2, 3))),
            (np.full((1, 3), np.nan), np.zeros((1, 3))),
        ]:
            with pytest.raises(ValueError):
                instance.predict(p, v)
        result = instance.predict(np.array([[0.75, 0, 0.95]]), np.zeros((1, 3)))
        assert result.valid.tolist() == [False] and result.reason == ("no_own_bounce",)
    finally:
        instance.close()
