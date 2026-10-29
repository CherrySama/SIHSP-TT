"""Production owner materialization without loading local MLP weights or physics."""

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.base.config_materialization import apply_cfg_overrides
from unilab.envs import ManagerBasedRlEnv
from unilab.tasks.manipulation.table_tennis.pace_actions import (
    PaceArmPositionActionCfg,
    PaceRailPositionActionCfg,
)
from unilab.tasks.manipulation.table_tennis.pace_env import build_pace_interface_cfg
from unilab.utils.sim2sim import extract_contract_snapshot

ROOT = Path(__file__).resolve().parents[4]


def _owner(overrides=()):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "src/unilab/conf/ppo"), version_base="1.3"):
        owner = compose("config", overrides=["task=panthera_pace/mujoco", *overrides])
    return owner


def _materialize(owner):
    overrides = BackendAdapter(owner, root_dir=ROOT).build_task_env_cfg_override()
    cfg = registry.materialize_env_config("PantheraPaceReturn")
    apply_cfg_overrides(cfg, overrides)
    cfg.validate()
    return cfg


def test_encoder_kinematics_profile_keeps_physics_actions_and_rewards():
    baseline = _materialize(_owner(["task=panthera_pace/forehand_short_targets"]))
    derived = _materialize(_owner(["task=panthera_pace/forehand_short_kinematics"]))
    assert not baseline.observe_paddle_kinematics
    assert derived.observe_paddle_kinematics
    for name in ("actions", "rewards", "events", "scene", "terminations"):
        assert getattr(derived, name) == getattr(baseline, name)


def test_tn_profile_changes_physics_only_and_old_contract_requires_explicit_transfer(tmp_path):
    from unilab.utils.sim2sim import CrossBackendIncompatibleError, resolve_sim2sim_config

    old = _owner(["task=panthera_pace/forehand_short_slope"])
    new = _owner(["task=panthera_pace/forehand_short_tn24"])
    before, after = _materialize(old), _materialize(new)
    assert before.motor_effort_profile is None
    assert after.motor_effort_profile == "tn24_partial_v1"
    for name in ("actions", "rewards", "observations", "events", "terminations"):
        assert getattr(before, name) == getattr(after, name)
    (tmp_path / "run_config.json").write_text(
        json.dumps({"contract_snapshot": extract_contract_snapshot(old)})
    )
    with pytest.raises(CrossBackendIncompatibleError, match="env.motor_effort_profile"):
        resolve_sim2sim_config(tmp_path, new)
    after.actions["arm"] = after.actions["rail"]
    with pytest.raises(ValueError, match="position semantics"):
        after.validate()


@pytest.mark.parametrize("profile", ["forehand_short_slope"])
def test_slope_profile_changes_only_observation_and_rejects_unmigrated_contract(tmp_path, profile):
    from unilab.utils.sim2sim import CrossBackendIncompatibleError, resolve_sim2sim_config

    original = _owner(["task=panthera_pace/forehand_short_kinematics"])
    derived = _owner([f"task=panthera_pace/{profile}"])
    baseline, trial = _materialize(original), _materialize(derived)
    for name in ("actions", "rewards", "events", "scene", "terminations"):
        assert getattr(trial, name) == getattr(baseline, name)
    (tmp_path / "run_config.json").write_text(
        json.dumps({"contract_snapshot": extract_contract_snapshot(original)})
    )
    with pytest.raises(CrossBackendIncompatibleError, match="env.observations"):
        resolve_sim2sim_config(tmp_path, derived)


def test_central_course_only_overrides_launcher_initial_state():
    from unilab.tasks.manipulation.table_tennis.ball_launcher import DirectFeedLauncherCfg

    baseline = _materialize(_owner())
    course = _materialize(_owner(["task=panthera_pace/central_short"]))
    launcher = course.events["launch"].params["launcher_cfg"]
    assert isinstance(launcher, DirectFeedLauncherCfg)
    assert launcher.lateral_range == (0.0, 0.0)
    assert launcher.speed_range == (5.45, 5.45)
    assert launcher.lateral_speed_range == (0.0, 0.0)
    assert launcher.vertical_speed_range == (1.7, 1.7)
    assert baseline.events["launch"].params == {}
    assert course.rewards == baseline.rewards
    assert course.actions == baseline.actions
    assert course.scene == baseline.scene
    assert course.observations == baseline.observations
    assert course.terminations == baseline.terminations


def test_forehand_course_keeps_reward_and_observation_contract_with_explicit_research_speed():
    baseline = _materialize(_owner())
    course = _materialize(_owner(["task=panthera_pace/forehand_short"]))
    assert course.rewards == baseline.rewards
    assert course.observations == baseline.observations
    assert not baseline.actions["arm"].allow_unvalidated_velocity
    assert course.actions["arm"].allow_unvalidated_velocity
    assert course.actions["arm"].max_target_velocity == 4.0
    assert course.scene.default_keyframe_name == "central_forehand"
    assert course.terminations["joint_speed"].params["speed_limit"] == 4.0


def test_owner_materializes_seven_axis_manager_task_without_loading_checkpoint(monkeypatch):
    import torch

    from unilab.tasks.manipulation.table_tennis.pace_training import (
        PaceReturnEnv,
        PaceReturnEnvCfg,
    )

    def reject_weight_loading(*_args, **_kwargs):
        raise AssertionError("Config materialization must not load local weights")

    monkeypatch.setattr(torch, "load", reject_weight_loading)
    owner = _owner()
    cfg = _materialize(owner)
    assert isinstance(cfg, PaceReturnEnvCfg)
    assert issubclass(PaceReturnEnv, ManagerBasedRlEnv)
    assert cfg.predictor_checkpoint is None
    assert cfg.auto_reset and cfg.is_finite_horizon and cfg.scale_rewards_by_dt
    assert cfg.sim_dt == 0.00025 and cfg.ctrl_dt == 0.02
    assert cfg.max_episode_seconds == 2.0 and cfg.seed == 7
    assert cfg.observation_noise_std == 0.005
    assert cfg.scene is not None
    assert cfg.scene.model_file.endswith("panthera/pace_scene.xml")
    assert list(cfg.scene.entities["robot"].joint_names) == [
        "rail_joint",
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
    ]
    assert list(cfg.actions) == ["rail", "arm"]
    assert isinstance(cfg.actions["rail"], PaceRailPositionActionCfg)
    assert isinstance(cfg.actions["arm"], PaceArmPositionActionCfg)
    assert cfg.actions["rail"].kp == 200 and cfg.actions["rail"].kd == 40
    assert cfg.actions["arm"].max_target_velocity == 1
    assert list(cfg.events) == ["scene", "launch"]
    assert cfg.events["launch"].func.__name__ == "PaceBallLauncher"
    assert not cfg.events["launch"].params
    assert list(cfg.terminations) == ["return_done", "joint_speed", "robot_safety", "deadline"]
    assert cfg.terminations["deadline"].time_out


def test_production_owner_retains_interface_action_and_observation_contract():
    cfg = _materialize(_owner())
    interface = build_pace_interface_cfg()
    assert cfg.actions["rail"] == interface.actions["rail"]
    assert list(cfg.actions["arm"].nominal) == list(interface.actions["arm"].nominal)
    for name in ("entity_name", "scale", "max_target_velocity", "clip"):
        assert getattr(cfg.actions["arm"], name) == getattr(interface.actions["arm"], name)
    assert cfg.observations == interface.observations
    assert cfg.policy_observation_group == "actor"
    assert cfg.critic_observation_group == "critic"
    # True events can affect Critic/rewards; none is a separate Actor term.
    assert list(cfg.observations["actor"].terms) == ["state"]


def test_ppo_owner_uses_explicit_asymmetric_groups_and_pace_time_scale():
    owner = _owner()
    assert owner.training.task_name == "PantheraPaceReturn"
    assert owner.training.sim_backend == "mujoco"
    assert owner.training.init_at_random_ep_len is False
    assert owner.algo.obs_groups.actor == ["policy"]
    assert owner.algo.obs_groups.critic == ["critic"]
    assert owner.algo.num_envs == 16 and owner.algo.num_steps_per_env == 24
    for model in (owner.algo.actor, owner.algo.critic):
        assert model.hidden_dims == [512, 512, 128]
        assert model.activation == "elu" and model.obs_normalization is False
    algorithm = owner.algo.algorithm
    assert algorithm.gamma == 0.95 and algorithm.lam == 0.95
    assert algorithm.clip_param == 0.2 and algorithm.entropy_coef == 0.006
    assert algorithm.num_learning_epochs == 5 and algorithm.num_mini_batches == 4
    assert algorithm.learning_rate == 0.001 and algorithm.schedule == "adaptive"
    assert algorithm.desired_kl == 0.01 and algorithm.max_grad_norm == 1.0
    snapshot = extract_contract_snapshot(owner)
    assert snapshot["algo.obs_groups"] == {"actor": ["policy"], "critic": ["critic"]}
    assert set(snapshot["env.observations"]) == {"actor", "critic"}
    assert set(snapshot["env.actions"]) == {"rail", "arm"}


def test_reward_owner_keeps_rates_and_fifty_hz_event_budgets_distinct():
    cfg = _materialize(_owner())
    assert set(cfg.rewards) == {
        "reaching_paddle",
        "reaching_rail",
        "rail_velocity",
        "paddle_hit",
        "predicted_landing",
        "predicted_net",
        "success",
        "action_smoothness",
        "mechanical_power",
        "joint_acceleration",
        "joint_limit_excess",
        "undesired_contacts",
        "arm_posture",
        "safety_failure",
    }
    for name, weight in (("reaching_paddle", 2), ("reaching_rail", 5), ("rail_velocity", 5)):
        assert cfg.rewards[name].weight == weight
    for name, budget in (
        ("paddle_hit", 3.0),
        ("predicted_landing", 1.2),
        ("predicted_net", 2.0),
        ("success", 2.0),
    ):
        assert cfg.rewards[name].weight == 1.0
        assert cfg.rewards[name].params["budget"] == budget
    assert cfg.rewards["paddle_hit"].func.__name__ == "paddle_contact_quality"
    assert "event" not in cfg.rewards["paddle_hit"].params
    assert cfg.rewards["success"].params["event"] == "success"
    assert cfg.rewards["predicted_landing"].params["target"] == [1.15, 0.0]
    assert cfg.rewards["predicted_net"].params["target_z"] == 1.11
    assert cfg.rewards["action_smoothness"].weight == -0.025
    assert cfg.rewards["mechanical_power"].weight == -0.0015
    assert cfg.rewards["joint_acceleration"].weight == -3.125e-8
    assert cfg.rewards["joint_limit_excess"].weight == -2
    assert cfg.rewards["undesired_contacts"].weight == -80
    assert cfg.rewards["arm_posture"].weight == -0.05
    assert cfg.rewards["safety_failure"].weight == -1
    assert cfg.rewards["safety_failure"].params["budget"] == 20
    assert all(
        term.func.__module__ == "unilab.tasks.manipulation.table_tennis.pace_rewards"
        for term in cfg.rewards.values()
    )


def test_checkpoint_and_training_seed_can_be_overridden_without_weight_access():
    cfg = _materialize(
        _owner(["env.predictor_checkpoint=/not-present/frozen_apex.pt", "algo.seed=19"])
    )
    assert cfg.predictor_checkpoint == "/not-present/frozen_apex.pt"
    assert cfg.seed == 19


def test_root_reward_and_env_reward_cannot_both_own_the_task():
    owner = _owner(["+env.rewards.extra.weight=1"])
    with pytest.raises(ValueError, match="both Hydra root 'reward'"):
        BackendAdapter(owner, root_dir=ROOT).build_task_env_cfg_override()


@pytest.mark.parametrize("name", ["joint_speed", "robot_safety"])
@pytest.mark.parametrize("disabled", [True, False])
def test_safety_contract_rejects_disabled_or_timeout_prerequisites(name, disabled):
    cfg = _materialize(_owner())
    if disabled:
        cfg.terminations[name] = None
    else:
        cfg.terminations[name].time_out = True
    with pytest.raises(ValueError, match="active non-timeout"):
        cfg.validate()
