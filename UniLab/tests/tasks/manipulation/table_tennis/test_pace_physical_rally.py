"""One native lifecycle check for same-ball training statistics."""

from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from unilab.base import registry
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.config_adapter import BackendAdapter
from unilab.base.config_materialization import apply_cfg_overrides
from unilab.base.entity import EntityCfg
from unilab.managers import TerminationTermCfg
from unilab.tasks.manipulation.table_tennis.apex_predictor import BallApexMLP
from unilab.tasks.manipulation.table_tennis.pace_opponent import (
    PhysicalRallyTrainingEnv,
    materialize_opponent_scene,
    physical_rally_done,
)


def test_rally_terminal_statistics_survive_auto_reset(tmp_path):
    root = Path(__file__).resolve().parents[4]
    with initialize_config_dir(version_base=None, config_dir=str(root / "src/unilab/conf/ppo")):
        config = compose(config_name="config", overrides=["task=panthera_pace/forehand_short_tn24"])
    registry.ensure_registries()
    cfg = registry.materialize_env_config("PantheraPaceReturn")
    apply_cfg_overrides(cfg, BackendAdapter(config, root_dir=root).build_task_env_cfg_override())
    source = Path(cfg.scene.model_file)
    if not source.is_absolute():
        source = root / source
    scene = tmp_path / "scene.xml"
    materialize_opponent_scene(source, scene, lateral_aim=True)
    cfg.scene.model_file = str(scene)
    axes = ("x", "y", "z", "yaw")
    cfg.scene.entities["opponent"] = EntityCfg(
        root_body_name="opponent",
        body_names=("opponent",),
        joint_names=tuple(f"opponent_{a}" for a in axes),
        actuator_names=tuple(f"opponent_{a}_servo" for a in axes),
    )
    cfg.max_episode_seconds = 0.02
    cfg.auto_reset = True
    cfg.terminations["return_done"] = TerminationTermCfg(func=physical_rally_done)
    backend = create_backend(
        "mujoco",
        cfg.scene,
        1,
        cfg.sim_dt,
        body_state_required=True,
        base_name="rail_carriage",
        tracked_body_names=["rail_carriage", "link6", "paddle_frame", "ball", "opponent"],
        **env_backend_kwargs(cfg),
    )
    env = PhysicalRallyTrainingEnv(cfg, backend, 1, BallApexMLP(), lateral_aim=True)
    try:
        env.init_state()
        terminal = env.step(np.zeros((1, 7), dtype=np.float32))
        assert terminal.terminated[0]
        stats = env.drain_rollout_statistics()
        assert stats["environment_steps"] == 1
        assert len(stats["completed_groups"]) == 1
        assert stats["completed_groups"][0]["timeout"]
        assert env.scene["robot"].data.joint_pos.shape == (1, 7)
        assert not env.rally_records[0]
        assert env.drain_rollout_statistics()["environment_steps"] == 0
    finally:
        env.close()
