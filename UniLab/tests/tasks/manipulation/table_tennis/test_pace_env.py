"""Real MuJoCo integration checks for the unregistered PACE interface slice."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unilab.assets import ASSETS_ROOT_PATH
from unilab.managers import RecorderTerm, RecorderTermCfg
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.ball_launcher import load_pace_short_feed
from unilab.tasks.manipulation.table_tennis.pace_env import (
    build_pace_interface_cfg,
    make_pace_interface_env,
)

pytest.importorskip("unisim.backend.mujoco.backend")
mujoco = pytest.importorskip("mujoco")


@pytest.fixture
def env():
    instance = make_pace_interface_env(build_pace_interface_cfg(), BallApexMLP(), num_envs=2)
    instance.init_state()
    yield instance
    instance.close()


def test_compiled_training_scene_only_unlocks_constraints_and_adds_sensors():
    folder = ASSETS_ROOT_PATH / "robots/panthera"
    baseline = mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
    training = mujoco.MjModel.from_xml_path(str(folder / "pace_scene.xml"))
    assert baseline.neq == 2 and training.neq == 0
    assert training.opt.timestep == baseline.opt.timestep == 0.00025
    for field in (
        "body_mass",
        "body_inertia",
        "body_pos",
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "pair_solref",
        "pair_solimp",
        "pair_friction",
        "jnt_range",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gainprm",
        "actuator_biasprm",
        "key_qpos",
        "key_ctrl",
    ):
        np.testing.assert_array_equal(getattr(training, field), getattr(baseline, field))


def test_five_real_samples_and_partial_reset_preserve_other_serve(env):
    assert env.obs_groups_spec == {"obs": 43, "critic": 55}
    assert env.action_manager.total_action_dim == 7
    assert env.sensor.snapshot(0).sample_count.tolist() == [1, 1]
    for tick in range(1, 5):
        state = env.step(np.zeros((2, 7), dtype=np.float32))
        snapshot = env.sensor.snapshot(tick * 0.02)
        assert snapshot.sample_count.tolist() == [tick + 1] * 2
        assert snapshot.history_ready.tolist() == [tick >= 4] * 2
        assert env.physics_substeps.tolist() == [tick * 80] * 2
        assert np.isfinite(state.obs["obs"]).all()
    other = env.sensor.snapshot(0.08).positions[1].copy()
    other_obs = state.obs["obs"][1].copy()
    env.reset(np.array([0]))
    snapshot = env.sensor.snapshot(np.array([0.0, 0.08]))
    assert snapshot.sample_count.tolist() == [1, 5]
    np.testing.assert_array_equal(snapshot.positions[1], other)
    np.testing.assert_array_equal(env.state.obs["obs"][1], other_obs)
    env.step(np.zeros((2, 7), dtype=np.float32))
    assert env.sensor.snapshot(np.array([0.02, 0.1])).sample_count.tolist() == [2, 6]


def test_explicit_seed_reproduces_launch_and_sensor_but_plain_reset_advances_noise(env):
    first, _ = env.reset(seed=99)
    second, _ = env.reset(seed=99)
    np.testing.assert_array_equal(first["obs"], second["obs"])
    np.testing.assert_array_equal(first["critic"], second["critic"])
    third, _ = env.reset()
    assert not np.array_equal(second["obs"][:, 33:36], third["obs"][:, 33:36])


class _ResetSensorRecorder(RecorderTerm):
    def record_post_reset(self, env_ids):
        env = self._env
        np.testing.assert_array_equal(env.physics_substeps[env_ids], 0)
        snapshot = env.sensor.snapshot(env.physics_substeps * env.physics_dt)
        np.testing.assert_array_equal(snapshot.sample_count[env_ids], 1)
        np.testing.assert_allclose(env.obs_buf["obs"][env_ids, 39], 1 / 5)
        for index in env_ids:
            assert env.return_trackers[index].hit_time is None


def test_reset_sensor_commit_precedes_first_observation_and_recorder():
    cfg = build_pace_interface_cfg()
    cfg.recorders = {"sensor": RecorderTermCfg(func=_ResetSensorRecorder)}
    instance = make_pace_interface_env(cfg, BallApexMLP())
    try:
        instance.init_state()
        for _ in range(5):
            instance.step(np.zeros((1, 7), dtype=np.float32))
        instance.reset()
    finally:
        instance.close()


def test_truth_perturbation_does_not_change_actor_without_new_sensor_tick(env):
    before = env.pace_observations()
    physics = env.physics_backend.get_state(("qpos", "qvel"))
    model = mujoco.MjModel.from_xml_path(str(ASSETS_ROOT_PATH / "robots/panthera/pace_scene.xml"))
    ball = model.joint("ball_free")
    physics["qpos"][:, int(ball.qposadr[0]) + 1] += 0.15
    env.physics_backend.set_state(np.array([0, 1]), physics["qpos"], physics["qvel"])
    after = env.pace_observations()
    np.testing.assert_array_equal(after["obs"], before["obs"])
    assert not np.array_equal(after["critic"], before["critic"])


def test_transient_table_contact_is_latched_before_termination(env):
    physics = env.physics_backend.get_state(("qpos", "qvel"))
    model = mujoco.MjModel.from_xml_path(str(ASSETS_ROOT_PATH / "robots/panthera/pace_scene.xml"))
    ball = model.joint("ball_free")
    qadr, vadr = int(ball.qposadr[0]), int(ball.dofadr[0])
    physics["qpos"][:, qadr : qadr + 3] = [-0.8, 0, 0.781]
    physics["qvel"][:, vadr : vadr + 3] = [0, 0, -1]
    env.physics_backend.set_state(np.array([0, 1]), physics["qpos"], physics["qvel"])
    state = env.step(np.zeros((2, 7), dtype=np.float32))
    assert not state.terminated.any()
    for tracker in env.return_trackers:
        assert tracker.own_bounce_time is not None
        assert tracker.own_bounce_time < 0.02
    assert env.scene.bind_sensor_data(["return_table"]).read()[0, 0] == 0
    assert any(event.kind == "own_bounce" for event in state.info["return"]["events"][0])
    assert state.info["return"]["contact_samples"][0]
    env.reset(np.array([0]))
    assert env.state.info["return"]["events"][0] == ()
    assert env.state.info["return"]["events"][1]


def test_real_edge_contact_uses_solved_patch_not_integrated_ball_centre(env):
    physics = env.physics_backend.get_state(("qpos", "qvel"))
    model = mujoco.MjModel.from_xml_path(str(ASSETS_ROOT_PATH / "robots/panthera/pace_scene.xml"))
    ball = model.joint("ball_free")
    qadr, vadr = int(ball.qposadr[0]), int(ball.dofadr[0])
    physics["qpos"][:, qadr : qadr + 3] = [-0.8, 0.7624, 0.779]
    physics["qvel"][:, vadr : vadr + 3] = [0, 5, -1]
    env.physics_backend.set_state(np.array([0, 1]), physics["qpos"], physics["qvel"])
    env.step(np.zeros((2, 7), dtype=np.float32))
    for tracker in env.return_trackers:
        assert tracker.own_bounce_time is not None
        bounce = next(event for event in tracker.events if event.kind == "own_bounce")
        assert bounce.position[1] > 0.7625
        assert bounce.contact_position is not None
        assert bounce.contact_position[1] < 0.7625


def test_rail_position_target_drives_unlocked_axis_with_bounded_force(env):
    action = np.zeros((2, 7), dtype=np.float32)
    action[:, 0] = 0.5
    for _ in range(5):
        env.step(action)
    rail = env.action_manager.get_term("rail")
    np.testing.assert_allclose(rail.desired_target, 0.375)
    assert np.all(env.scene["robot"].data.joint_pos[:, 0] > 0.005)
    assert np.max(np.abs(rail.force)) <= 100
    arm = env.action_manager.get_term("arm")
    np.testing.assert_allclose(arm.target, [[0, 0.3, 0.3, 0, 0, 1.5]] * 2)


def test_deadline_is_terminal_and_autoreset_restarts_sensor_clock():
    cfg = build_pace_interface_cfg(auto_reset=True)
    cfg.max_episode_seconds = 0.04
    instance = make_pace_interface_env(cfg, BallApexMLP())
    try:
        instance.init_state()
        instance.step(np.zeros((1, 7), dtype=np.float32))
        state = instance.step(np.zeros((1, 7), dtype=np.float32))
        assert state.terminated.tolist() == [True]
        assert state.truncated.tolist() == [False]
        assert instance.sensor.snapshot(0).sample_count.tolist() == [1]
        assert state.final_observation is not None
        assert state.final_observation["obs"][0, 39] == pytest.approx(3 / 5)
        assert state.obs["obs"][0, 39] == pytest.approx(1 / 5)
    finally:
        instance.close()


def test_ball_trajectory_matches_native_baseline_with_per_substep_drag(env):
    path = Path(ASSETS_ROOT_PATH / "robots/panthera/scene.xml")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    ball_joint = model.joint("ball_free")
    qadr, vadr = int(ball_joint.qposadr[0]), int(ball_joint.dofadr[0])
    initial = env.physics_backend.get_state(("qpos", "qvel"))
    data.qpos[:] = initial["qpos"][0]
    data.qvel[:] = initial["qvel"][0]
    ball_body = int(model.body("ball").id)
    _, drag = load_pace_short_feed()
    for _ in range(30):
        for _ in range(80):
            data.xfrc_applied[ball_body, :3] = drag.force(data.qvel[vadr : vadr + 3], radius=0.02)
            mujoco.mj_step(model, data)
        env.step(np.zeros((2, 7), dtype=np.float32))
        np.testing.assert_allclose(
            env.scene["ball"].data.root_link_pos_w[0],
            data.qpos[qadr : qadr + 3],
            rtol=0,
            atol=2e-6,
        )
