"""Evaluate frozen PACE policies with an explicit deterministic readout."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from rsl_rl.runners import OnPolicyRunner

from unilab.base import registry
from unilab.base.config_adapter import BackendAdapter
from unilab.rl import RslRlVecEnvAdapter
from unilab.tasks.manipulation.table_tennis.pace_policy import PaceIssuedPositionReadout
from unilab.training import algo_config_dict
from unilab.training.experiment import patch_rsl_rl_resume_state
from unilab.utils.sim2sim import resolve_sim2sim_config

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation-config", type=Path)
    parser.add_argument("--task", type=str)
    parser.add_argument("--readout", choices=("mean", "issued_mean", "sample"), default="mean")
    parser.add_argument("--seeds", type=int, nargs="+", default=[19, 23, 29, 31])
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.num_envs <= 0 or args.output.exists():
        parser.error("num-envs must be positive and output must be a new file")
    if args.evaluation_config is not None and args.task is not None:
        parser.error("Specify at most one of --evaluation-config or --task")
    checkpoint = args.checkpoint.resolve()
    source_payload = json.loads((checkpoint.parent / "run_config.json").read_text())
    if (
        not isinstance(source_payload.get("contract_snapshot"), dict)
        or not source_payload["contract_snapshot"]
    ):
        parser.error("Source checkpoint requires a nonempty contract_snapshot")
    if args.task is not None:
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "src/unilab/conf/ppo")):
            config = compose(config_name="config", overrides=[f"task={args.task}"])
        config_label = f"task={args.task}"
        config_sha = hashlib.sha256(
            OmegaConf.to_yaml(config, resolve=True).encode("utf-8")
        ).hexdigest()
    else:
        config_path = args.evaluation_config or checkpoint.parent / "run_config.json"
        config = OmegaConf.create(json.loads(config_path.read_text())["config"])
        config_label = str(config_path)
        config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if OmegaConf.select(config, "env.auto_reset", default=True) is not True:
        parser.error("Batched first-episode evaluation requires auto_reset=true")
    if OmegaConf.select(config, "env.events.launch.params.focus_probability", default=0) != 0:
        parser.error("Evaluation requires focus_probability=0")
    resolve_sim2sim_config(checkpoint.parent, config, algo_name="rsl_rl", strict=True)
    registry.ensure_registries()
    patch_rsl_rl_resume_state()
    env = registry.make(
        "PantheraPaceReturn",
        sim_backend="mujoco",
        num_envs=args.num_envs,
        env_cfg_override=BackendAdapter(config, root_dir=ROOT).build_task_env_cfg_override(),
    )
    records = []
    readout_spec = None
    try:
        wrapped = RslRlVecEnvAdapter(env, device="cpu")
        runner = OnPolicyRunner(wrapped, algo_config_dict(config), log_dir=None, device="cpu")
        runner.load(str(checkpoint), map_location="cpu")
        runner.alg.eval_mode()
        arm = env.action_manager.get_term("arm")
        issued = None
        if args.readout == "issued_mean":
            if env.action_manager.active_terms != ["rail", "arm"]:
                raise ValueError("Issued readout requires rail followed by arm actions")
            issued = PaceIssuedPositionReadout.from_action_terms(
                env.action_manager.get_term("rail"), arm
            )
            readout_spec = {name: value.tolist() for name, value in issued.named_buffers()}
        max_steps = math.ceil(float(config.env.max_episode_seconds) / env.step_dt) + 2
        for seed in args.seeds:
            if args.readout == "sample":
                torch.manual_seed(73000 + seed)
            env.seed(seed)
            obs, _ = wrapped.reset()
            pending = np.ones(args.num_envs, dtype=bool)
            wave = [
                {
                    "seed": seed,
                    "env_id": i,
                    "events": [],
                    "steps": 0,
                    "clipped_actions": 0,
                    "launch_position": env.scene["ball"].data.root_link_pos_w[i].tolist(),
                    "launch_velocity": env.scene["ball"].data.root_link_lin_vel_w[i].tolist(),
                }
                for i in range(args.num_envs)
            ]
            for _ in range(max_steps):
                with torch.inference_mode():
                    action = runner.alg.actor(obs, stochastic_output=args.readout == "sample")
                    if issued is not None:
                        runner.alg.actor.distribution.update(action)
                        action = issued(
                            action, runner.alg.actor.output_std, torch.as_tensor(arm.target.copy())
                        )
                raw = action.numpy()
                obs, _, done, _ = wrapped.step(action)
                diag = env.state.info["return"]
                for i in np.flatnonzero(pending):
                    row = wave[i]
                    row["steps"] += 1
                    row["clipped_actions"] += int(np.count_nonzero(abs(raw[i]) > 1))
                    row["events"].extend(dataclasses.asdict(e) for e in diag["events"][i])
                    if done[i]:
                        if env.cfg.ball_limit > 1:
                            row["ball_limit"] = int(env.cfg.ball_limit)
                            row["legal_returns"] = int(diag["legal_returns"][i])
                            row["issued_balls"] = int(diag["issued_balls"][i])
                            row["success"] = bool(diag["rally_completed"][i])
                            row["ball_records"] = list(diag["ball_records"][i])
                        else:
                            row["success"] = bool(diag["success"][i])
                        row["failure"] = (
                            "safety"
                            if bool(diag["robot_feedback"]["safety_failed"][i])
                            and env.cfg.ball_limit > 1
                            else diag["failure_reason"][i]
                        )
                        row["safety_failure"] = bool(diag["robot_feedback"]["safety_failed"][i])
                        row["rewards"] = dict(
                            zip(
                                env.reward_manager.active_terms,
                                diag["reward_contributions"][i].tolist(),
                                strict=True,
                            )
                        )
                        pending[i] = False
                if not pending.any():
                    break
            if pending.any():
                raise RuntimeError("Evaluation ended before all first episodes terminated")
            records.extend(wave)
    finally:
        env.close()

    def count(kind):
        return sum(any(e["kind"] == kind for e in r["events"]) for r in records)

    velocities = [
        e["velocity"] for r in records for e in r["events"] if e["kind"] == "paddle_release"
    ]
    result = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "evaluation_config": config_label,
        "evaluation_config_sha256": config_sha,
        "readout": args.readout,
        "readout_spec": readout_spec,
        "balls": len(records),
        "hits": count("paddle_hit"),
        "releases": count("paddle_release"),
        "net_crossings": count("net_crossing"),
        "successes": sum(r["success"] for r in records),
        "safety_failures": sum(r["safety_failure"] for r in records),
        "failures": dict(Counter(r["failure"] for r in records)),
        "mean_release_velocity": np.mean(velocities, axis=0).tolist() if velocities else None,
    }
    if any("legal_returns" in r for r in records):
        result["total_legal_returns"] = sum(r["legal_returns"] for r in records)
        result["mean_legal_returns"] = float(np.mean([r["legal_returns"] for r in records]))
    result["records"] = records
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}))


if __name__ == "__main__":
    main()
