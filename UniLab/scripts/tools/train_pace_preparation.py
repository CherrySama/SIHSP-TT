"""One approved25-update first-preparation pilot; no implicit evaluation or restart."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from unilab.base import registry
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.config_adapter import BackendAdapter
from unilab.base.config_materialization import apply_cfg_overrides
from unilab.managers import RewardTermCfg
from unilab.rl import RslRlVecEnvAdapter
from unilab.tasks.manipulation.table_tennis.apex_predictor import load_apex_model
from unilab.tasks.manipulation.table_tennis.pace_opponent import (
    PhysicalRallyTrainingEnv,
    materialize_opponent_scene,
)
from unilab.tasks.manipulation.table_tennis.pace_policy import PaceIssuedPositionReadout
from unilab.tasks.manipulation.table_tennis.pace_preparation import (
    PreparationTrainingEnv,
    preparation_soft_ready,
)
from unilab.tasks.manipulation.table_tennis.pace_preparation_policy import (
    migrate_preparation_parent,
)
from unilab.tasks.manipulation.table_tennis.pace_rewards import second_ball_lateral_arrival
from unilab.tasks.manipulation.table_tennis.pace_sampling_log import install_sampling_log
from unilab.training import algo_config_dict
from unilab.training.experiment import patch_rsl_rl_resume_state
from unilab.utils.sim2sim import extract_contract_snapshot

ROOT = Path(__file__).resolve().parents[3]


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--second-return", action="store_true")
    parser.add_argument("--lateral-arrival", action="store_true")
    parser.add_argument("--rail-arrival-head", action="store_true")
    parser.add_argument("--soft-ready", action="store_true")
    args = parser.parse_args()
    second_return = args.second_return
    if args.rail_arrival_head and not args.lateral_arrival:
        parser.error("Rail arrival head requires the lateral arrival pilot")
    if args.soft_ready and second_return:
        parser.error("Soft-ready pilot freezes the second-return increment")
    if args.lateral_arrival and not second_return:
        parser.error("Lateral arrival shaping requires the second-return pilot")
    parent = ROOT / "runs/pace_cooperative_center_20261101/train100/model.pt"
    parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()
    if parent_hash != "51f14092da149fc9f5b121949a6ccbebef6a144d2e1444db9dac990dc7dcc34c":
        raise RuntimeError("Parent differs from approved pilot")
    gate = json.loads(
        (
            ROOT / "runs/pace_single_transition_20261103/preparation_gate_prerequisite.json"
        ).read_text()
    )
    if not all(case["pass"] for case in gate):
        raise RuntimeError("Existing-data gate prerequisite failed; no training")
    updates = 25
    prior_steps = 0
    if args.soft_ready:
        previous = ROOT / "runs/pace_soft_ready_20261106"
        stopped = json.loads((previous / "stopped.json").read_text())
        prior_steps = stopped["pending_environment_steps"] + sum(
            json.loads(line)["rollout"]["environment_steps"]
            for line in (previous / "updates.jsonl").read_text().splitlines()
        )
        # Reserve one further vector step for the interrupted backend call.
        updates = (38400 - prior_steps - 16) // 1536
        if updates <= 0:
            raise RuntimeError("No full updates remain within the approved budget")
    out = ROOT / (
        "runs/pace_rail_arrival_head_20261106"
        if args.rail_arrival_head
        else "runs/pace_soft_ready_midline_20261106"
        if args.soft_ready
        else "runs/pace_lateral_arrival_20261106"
        if args.lateral_arrival
        else "runs/pace_second_return_20261105"
        if second_return
        else "runs/pace_preparation_20261105/train25_run"
    )
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    registry.ensure_registries()
    patch_rsl_rl_resume_state()
    metadata = json.loads(parent.with_name("run_config.json").read_text())
    config = OmegaConf.create(metadata["config"])
    if args.rail_arrival_head:
        config.algo.actor.rail_arrival_head = True
    if not second_return:
        config.algo.actor.class_name = "unilab.tasks.manipulation.table_tennis.pace_preparation_policy.PreparationResidualActor"
        for group in ("actor", "critic"):
            config.env.observations[
                group
            ].terms.state.func = (
                f"unilab.tasks.manipulation.table_tennis.pace_preparation.pace_preparation_{group}"
            )
    config.env.auto_reset = True
    config.env.max_episode_seconds = 6.0
    config.env.terminations.return_done.func = (
        "unilab.tasks.manipulation.table_tennis.pace_opponent.physical_rally_done"
    )
    config.algo.max_iterations = updates
    config.algo.num_envs = 16
    config.algo.num_steps_per_env = 96
    config.algo.algorithm.learning_rate = (
        0.01 if args.rail_arrival_head else 1e-5 if second_return else 3e-4
    )
    config.algo.algorithm.schedule = "fixed"
    config.algo.algorithm.lam = 0.99
    config.algo.algorithm.gamma = 0.99
    scene_source = Path(config.env.scene.model_file)
    if not scene_source.is_absolute():
        scene_source = ROOT / "UniLab" / scene_source
    scene = out / "scene.xml"
    materialize_opponent_scene(scene_source, scene, lateral_aim=True, cooperative_pitch=True)
    config.env.scene.model_file = str(scene)
    axes = ("x", "y", "z", "yaw", "pitch")
    config.env.scene.entities.opponent = {
        "root_body_name": "opponent",
        "body_names": ["opponent"],
        "joint_names": [f"opponent_{a}" for a in axes],
        "actuator_names": [f"opponent_{a}_servo" for a in axes],
    }
    cfg = registry.materialize_env_config("PantheraPaceReturn")
    apply_cfg_overrides(
        cfg, BackendAdapter(config, root_dir=ROOT / "UniLab").build_task_env_cfg_override()
    )
    if args.lateral_arrival:
        cfg.rewards["second_ball_lateral_arrival"] = RewardTermCfg(
            func=second_ball_lateral_arrival, weight=4.0
        )
    if args.soft_ready:
        cfg.rewards["preparation_soft_ready"] = RewardTermCfg(
            func=preparation_soft_ready, weight=2.0
        )
    cfg.validate()
    owner = ROOT / "UniLab/src/unilab/tasks/manipulation/table_tennis"
    files = [Path(__file__), scene, scene_source] + [
        owner / name
        for name in (
            "pace_env.py",
            "pace_preparation.py",
            "pace_preparation_policy.py",
            "pace_opponent.py",
            "pace_cooperative_opponent.py",
            "pace_sampling_log.py",
            "pace_rewards.py",
            "pace_recovery.py",
            "pace_phase_policy.py",
        )
    ]
    protocol = {
        "parent_sha256": parent_hash,
        "updates": updates,
        "num_envs": 16,
        "steps_per_update": 96,
        "maximum_environment_steps": updates * 1536,
        "seed": 7,
        "rally_limit": 2,
        "max_seconds": 6,
        "gate_prerequisite": gate,
        "configuration": OmegaConf.to_container(config, resolve=True),
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "stop": "nonfinite, frozen change, safety termination; no restart or budget extension",
        "evaluation": "final only,71001/71004 once each<=6s; no replacement",
    }
    if args.lateral_arrival:
        protocol["lateral_arrival_shaping"] = {
            "reward_rate": 4.0,
            "lead_window_seconds": [0.10, 0.22],
            "error_scale_m": 0.075,
        }
    if args.soft_ready:
        protocol["soft_ready"] = {
            "reward_rate": 2.0,
            "rail_target_m": 0.0,
            "exploration": "observed preparation only",
            "prior_completed_steps": prior_steps,
            "interruption_reserve_steps": 16,
        }
    save(out / "protocol.json", protocol)
    backend = create_backend(
        "mujoco",
        cfg.scene,
        16,
        cfg.sim_dt,
        body_state_required=True,
        base_name="rail_carriage",
        tracked_body_names=["rail_carriage", "link6", "paddle_frame", "ball", "opponent"],
        **env_backend_kwargs(cfg),
    )
    predictor = load_apex_model(
        ROOT / "runs/ball_predictor_20261016/final_baseline/ball_apex_mlp.pt"
    )
    env_type = PhysicalRallyTrainingEnv if second_return else PreparationTrainingEnv
    env = env_type(
        cfg,
        backend,
        16,
        predictor,
        lateral_aim=True,
        aim_profile="cooperative",
        **({} if second_return else {"stop_on_safety": True}),
    )
    env.rally_limit = 2
    runner = None
    started = False
    try:
        wrapped = RslRlVecEnvAdapter(env, device="cpu")
        deployment_distribution = OmegaConf.to_container(config.algo.actor.distribution_cfg)
        if second_return or args.soft_ready:
            issued = PaceIssuedPositionReadout.from_action_terms(
                env.action_manager.get_term("rail"), env.action_manager.get_term("arm")
            )
            config.algo.actor.distribution_cfg.class_name = "unilab.tasks.manipulation.table_tennis.pace_phase_policy.ObservedFrozenStartGaussian"
            config.algo.actor.distribution_cfg.issued_config = {
                k: v.tolist() for k, v in issued.state_dict().items()
            }
            protocol["training_distribution"] = OmegaConf.to_container(
                config.algo.actor.distribution_cfg
            )
        runner = OnPolicyRunner(wrapped, algo_config_dict(config), log_dir=None, device="cpu")
        checkpoint = torch.load(parent, map_location="cpu", weights_only=False)
        if second_return:
            loaded = runner.alg.actor.load_state_dict(
                checkpoint["actor_state_dict"], strict=not args.rail_arrival_head
            )
            if args.rail_arrival_head and (
                loaded.missing_keys != ["rail_arrival_head.weight"] or loaded.unexpected_keys
            ):
                raise RuntimeError("Rail arrival migration must add only its zero head")
            runner.alg.critic.load_state_dict(checkpoint["critic_state_dict"], strict=True)
            config.algo.actor.distribution_cfg = deployment_distribution
        else:
            protocol["migration"] = migrate_preparation_parent(
                runner.alg.actor, runner.alg.critic, checkpoint
            )
        if args.soft_ready:
            config.algo.actor.distribution_cfg = deployment_distribution
            # Check both deterministic regions on the actual frozen rollout
            # inputs without consuming the training RNG or advancing physics.
            actor = runner.alg.actor
            for seed in (71001, 71004):
                baseline = ROOT / f"runs/pace_two_return_substeps_20261105/case_{seed}.json"
                frames = json.loads(baseline.read_text())["trace"]
                inputs = torch.tensor([r["policy_input"] + [0.0] for r in frames])
                expected = torch.tensor([r["issued_action"] for r in frames])
                obs = TensorDict({"policy": inputs}, batch_size=[len(frames)])
                with torch.inference_mode(), torch.random.fork_rng(devices=[]):
                    actions = actor(obs, stochastic_output=True)
                torch.testing.assert_close(actions, expected, rtol=0, atol=2e-6)
            protocol["frozen_behavior_preflight"] = "71001/71004 recorded inputs matched"
        prefixes = (
            ("rail_arrival_head.",)
            if args.rail_arrival_head
            else ("residual.", "geometry_path.")
            if second_return
            else ("preparation.",)
        )
        frozen = {
            k: v.clone()
            for k, v in runner.alg.actor.state_dict().items()
            if not k.startswith(prefixes)
        }
        trainable = {
            k: p.numel() for k, p in runner.alg.actor.named_parameters() if p.requires_grad
        }
        if second_return and (not trainable or any(not k.startswith(prefixes) for k in trainable)):
            raise RuntimeError("Only the return increment may learn")
        if not second_return and (
            sum(trainable.values()) != 455
            or set(trainable)
            != {
                "preparation.weight",
                "preparation.bias",
            }
        ):
            raise RuntimeError("Only455 preparation Actor parameters may learn")
        protocol["trainable_actor"] = trainable
        save(out / "protocol.json", protocol)
        metadata["config"] = OmegaConf.to_container(config, resolve=True)
        metadata["contract_snapshot"] = extract_contract_snapshot(config)
        metadata["adaptation"] = {
            "type": "second-return-only"
            if second_return
            else "soft-ready-only"
            if args.soft_ready
            else "first-preparation-only explicit70/95",
            "parent": str(parent),
            "parent_sha256": parent_hash,
            "actor_dim": 69 if second_return else 70,
            "critic_dim": 94 if second_return else 95,
        }
        save(out / "run_config.json", metadata)
        # The optional logger is not initialized before learn(); snapshot the
        # algorithm through its public serialization API without a log upload.
        initial = runner.alg.save()
        initial["iter"] = runner.current_learning_iteration
        torch.save(initial, out / "initial.pt")
        install_sampling_log(runner.alg, env, parent_hash)
        if second_return:
            step_env = wrapped.step

            def stop_on_safety(actions):
                result = step_env(actions)
                if any(group["safety"] for group in env.rollout_groups):
                    raise RuntimeError("Safety termination: stop second-return pilot")
                return result

            wrapped.step = stop_on_safety
        original_log = runner.logger.log

        def journal(**values):
            stats = env.drain_rollout_statistics()
            intact = all(
                torch.equal(runner.alg.actor.state_dict()[k], v) for k, v in frozen.items()
            )
            row = {
                "iteration": values["it"],
                "loss": values["loss_dict"],
                "learning_rate": values["learning_rate"],
                "rollout": stats,
                "frozen_intact": intact,
            }
            with (out / "updates.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if not intact or not all(np.isfinite(float(v)) for v in values["loss_dict"].values()):
                raise RuntimeError("Training invariant failed; stop")
            if not all(torch.isfinite(v).all() for v in runner.alg.actor.state_dict().values()):
                raise RuntimeError("Nonfinite Actor; stop")
            original_log(**values)
            print(
                json.dumps(
                    {
                        "iteration": values["it"],
                        "groups": len(stats["completed_groups"]),
                        "phase_steps": stats[
                            "phase_active_environment_steps"
                            if second_return
                            else "preparation_steps"
                        ],
                        "loss": values["loss_dict"],
                    }
                ),
                flush=True,
            )

        runner.logger.log = journal
        (out / "execution_started").write_text(f"Fixed {updates} updates; no restart\n")
        started = True
        runner.learn(num_learning_iterations=updates, init_at_random_ep_len=False)
        runner.save(str(out / "model.pt"))
        save(
            out / "training_complete.json",
            {
                "updates": updates,
                "environment_steps": updates * 1536,
                "frozen_intact": True,
                "model_sha256": hashlib.sha256((out / "model.pt").read_bytes()).hexdigest(),
            },
        )
    except BaseException as error:
        save(
            out / "stopped.json",
            {
                "error": str(error),
                "started": started,
                "pending_groups": env.rollout_groups,
                "pending_environment_steps": env.rollout_steps,
                "interrupted_rollout": env.drain_rollout_statistics(),
            },
        )
        if runner is not None:
            stopped = runner.alg.save()
            stopped["iter"] = runner.current_learning_iteration
            torch.save(stopped, out / "stopped.pt")
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
