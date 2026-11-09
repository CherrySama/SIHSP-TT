"""Two bounded frozen-policy same-ball probes with a physical servo opponent."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from rsl_rl.runners import OnPolicyRunner

from unilab.base import registry
from unilab.base.backend_factory import create_backend, env_backend_kwargs
from unilab.base.config_adapter import BackendAdapter
from unilab.base.config_materialization import apply_cfg_overrides
from unilab.base.entity import EntityCfg
from unilab.managers import TerminationTermCfg
from unilab.rl import RslRlVecEnvAdapter
from unilab.tasks.manipulation.table_tennis.apex_predictor import load_apex_model
from unilab.tasks.manipulation.table_tennis.pace_opponent import (
    PhysicalRallyEnv,
    materialize_opponent_scene,
    physical_rally_done,
)
from unilab.tasks.manipulation.table_tennis.pace_policy import PaceIssuedPositionReadout
from unilab.tasks.manipulation.table_tennis.pace_preparation import ObservedPreparationPhase
from unilab.tasks.manipulation.table_tennis.pace_sampling_log import (
    SamplingLog,
    frozen_return_sample,
    frozen_start_sample,
)
from unilab.training import algo_config_dict
from unilab.training.experiment import patch_rsl_rl_resume_state
from unilab.utils.sim2sim import resolve_sim2sim_config

ROOT = Path(__file__).resolve().parents[3]


class PreparationEvaluationEnv(PhysicalRallyEnv):
    observed_phase_type = ObservedPreparationPhase


def probe_prefix_checks(result, baseline):
    # Live event positions can be tuples; compare the persisted JSON semantics.
    canonical = json.loads(json.dumps(result))
    return {
        "first_legal_events_equal": bool(canonical["legal_returns"])
        and canonical["legal_returns"][0]["events"] == baseline["legal_returns"][0]["events"],
        "first_opponent_events_equal": canonical["opponent_events"][:2]
        == baseline["opponent_events"][:2],
    }


def main():
    parser = argparse.ArgumentParser()
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--consistent", action="store_true")
    variants.add_argument("--lateral-aim", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[71001, 71004])
    parser.add_argument("--rally-limit", type=int, choices=(2, 5, 10), default=10)
    parser.add_argument("--single-transition", action="store_true")
    parser.add_argument("--substep-diagnostics", action="store_true")
    parser.add_argument("--rail-reachability-probe", action="store_true")
    parser.add_argument("--verify-rail-probe-landing", action="store_true")
    parser.add_argument("--second-return-candidate", action="store_true")
    parser.add_argument("--complete-single-transition", action="store_true")
    parser.add_argument("--sampling-probe", action="store_true")
    parser.add_argument("--resume-sampling-probe", action="store_true")
    parser.add_argument("--frozen-start-probe", action="store_true")
    parser.add_argument("--cooperative-center", action="store_true")
    args = parser.parse_args()
    if args.verify_rail_probe_landing and not args.rail_reachability_probe:
        parser.error("Landing verification requires the single rail reachability probe")
    if args.rail_reachability_probe and (
        not args.single_transition
        or not args.substep_diagnostics
        or args.complete_single_transition
        or args.second_return_candidate
    ):
        parser.error("Rail reachability requires the frozen baseline and substep diagnostics")
    if args.second_return_candidate and (
        not args.single_transition or args.complete_single_transition
    ):
        parser.error("Second-return candidate requires a fresh two-case single-transition run")
    if args.substep_diagnostics and (not args.single_transition or args.complete_single_transition):
        parser.error("Substep diagnostics requires a fresh two-case single-transition run")
    if args.complete_single_transition and not args.single_transition:
        parser.error("Completion is restricted to the approved unrun single-transition case")
    if args.single_transition and (
        not args.checkpoint
        or not args.output
        or not args.lateral_aim
        or args.seeds != [71001, 71004]
        or args.rally_limit != 2
        or args.sampling_probe
        or args.frozen_start_probe
        or args.resume_sampling_probe
        or args.cooperative_center
    ):
        parser.error("Single transition requires fixed two cases, lateral profile and limit2")
    if args.cooperative_center and (
        not args.checkpoint
        or not args.output
        or not args.lateral_aim
        or args.seeds != [71001, 71004]
        or args.rally_limit != 10
        or args.sampling_probe
        or args.frozen_start_probe
        or args.resume_sampling_probe
    ):
        parser.error("Center evaluation is exactly two predeclared issued-mean cases")
    record_distribution = (
        args.sampling_probe
        or args.frozen_start_probe
        or args.cooperative_center
        or args.single_transition
    )
    if args.frozen_start_probe and (
        args.sampling_probe
        or args.resume_sampling_probe
        or not args.checkpoint
        or not args.output
        or not args.lateral_aim
        or args.seeds != [71001, 71004]
        or args.rally_limit != 10
    ):
        parser.error("Frozen-start probe is exactly two predeclared frozen-policy cases")
    if args.resume_sampling_probe and not args.sampling_probe:
        parser.error("Resume is restricted to the bounded sampling probe")
    if args.sampling_probe and (
        not args.checkpoint
        or not args.output
        or not args.lateral_aim
        or args.seeds != [71001, 71004]
        or args.rally_limit != 10
    ):
        parser.error("Sampling probe is restricted to the approved two-case six-rally protocol")
    out = (
        ROOT
        / "runs"
        / (
            "physical_rally_consistent_20261029"
            if args.consistent
            else "physical_rally_probe_v3_20261029"
        )
    )
    if args.lateral_aim:
        out = ROOT / "runs/physical_rally_lateral_20261029"
    if args.output:
        out = args.output.resolve()
    if args.checkpoint and not args.output:
        parser.error("A candidate checkpoint requires a distinct output directory")
    out.mkdir(exist_ok=True)
    if args.complete_single_transition:
        original_protocol = json.loads((out / "protocol.json").read_text())
        if not (out / "case_71001.json").exists() or (out / "case_71004.json").exists():
            raise RuntimeError("Completion requires retained71001 and unrun71004")
        for path, digest in original_protocol["source_sha256"].items():
            if path.endswith("evaluate_pace_physical_rally.py"):
                continue
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise RuntimeError("Controller changed since first case; no completion")
    if list(out.glob("case_*.json")) and not (
        args.resume_sampling_probe or args.complete_single_transition
    ):
        raise RuntimeError("Refusing to repeat or overwrite consumed probe cases")
    protocol_path = out / (
        "completion_71004_protocol.json" if args.complete_single_transition else "protocol.json"
    )
    protocol = {
        "seeds": args.seeds,
        "max_seconds": 30,
        "rally_limit": args.rally_limit,
        "initial_launches_per_case": 1,
        "training_updates": 0,
        "policy": f"frozen TN1222 {'consistent window' if args.consistent else 'incoming'} attention, issued_mean",
        "opponent": "finite 100mm radius cylinder, three independent physical position servos",
        "opponent_limits": "4.6m/s forward x target, 1.2m/s retract; 3m/s y,z target; +/-2000N servo force",
        "ball_state_writes": "initial reset only; no mid-rally position or velocity writes",
        "scope": "development probe, not acceptance; opponent is not calibrated real hardware",
    }
    if args.single_transition:
        protocol.update(
            max_seconds=6,
            rally_limit=2,
            maximum_cases=2,
            opponent="cooperative xyz/yaw/pitch, nominal e=.13; real collisions",
            scope="one transition only; no training, replacement or restart",
            substep_diagnostics=args.substep_diagnostics,
        )
    if args.rail_reachability_probe:
        reference_path = ROOT / "runs/pace_two_return_substeps_20261105/case_71001.json"
        reference = json.loads(reference_path.read_text())
        branch_step = 97  # t=1.94, first 20 ms boundary after the 1.922 s bounce.
        protocol.update(
            seeds=[71001],
            max_seconds=3.0 if args.verify_rail_probe_landing else 2.2,
            maximum_cases=1,
            scope="single causal probe: replay original arm actions; positive rail command",
            baseline_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            branch_time=1.94,
        )
    if args.lateral_aim and not args.single_transition:
        protocol["opponent"] += "; physical yaw servo aims at seeded uniform y in [-0.5,0.5]"
        protocol["yaw_limits"] = "position +/-0.35rad, target2rad/s, torque +/-50Nm"
    if args.cooperative_center:
        protocol["opponent"] = "original physical lateral-aim servo opponent, requested aim_y=0"
        protocol["opponent_aim_profile"] = "center; original random draws consumed"
        protocol["gate"] = "both cases>=5 legal returns, safety0; stage probe only; no repeat"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    torch.set_num_threads(1)
    registry.ensure_registries()
    patch_rsl_rl_resume_state()
    source = (
        ROOT
        / "runs"
        / ("pace_consistent_20261029" if args.consistent else "pace_attention_20261029")
    )
    checkpoint = args.checkpoint.resolve() if args.checkpoint else source / "policy_bundle/model.pt"
    effective_config = (
        checkpoint.parent / "run_config.json"
        if args.checkpoint
        else source / "full_evaluation.json"
    )
    config = OmegaConf.create(json.loads(effective_config.read_text())["config"])
    resolve_sim2sim_config(checkpoint.parent, config, algo_name="rsl_rl", strict=True)
    protocol["checkpoint"] = str(checkpoint)
    protocol["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if args.second_return_candidate:
        complete = json.loads((checkpoint.parent / "training_complete.json").read_text())
        adaptation = json.loads(effective_config.read_text())["adaptation"]
        expected_updates = 25
        if adaptation["type"] == "soft-ready-only":
            training_protocol = json.loads((checkpoint.parent / "protocol.json").read_text())
            soft_ready = training_protocol["soft_ready"]
            expected_updates = training_protocol["updates"]
            if (
                soft_ready["rail_target_m"] != 0.0
                or not 0 < expected_updates <= 25
                or expected_updates * 1536
                + soft_ready["prior_completed_steps"]
                + soft_ready["interruption_reserve_steps"]
                > 38400
            ):
                raise ValueError("Soft-ready candidate must use the rail midpoint and fixed budget")
        if (
            adaptation["type"] not in ("second-return-only", "soft-ready-only")
            or adaptation["parent_sha256"]
            != "51f14092da149fc9f5b121949a6ccbebef6a144d2e1444db9dac990dc7dcc34c"
            or complete["updates"] != expected_updates
            or complete["environment_steps"] != expected_updates * 1536
            or not complete["frozen_intact"]
            or complete["model_sha256"] != protocol["checkpoint_sha256"]
        ):
            raise ValueError("Candidate must match the completed second-return pilot")
    elif (args.cooperative_center or args.single_transition) and protocol[
        "checkpoint_sha256"
    ] != "51f14092da149fc9f5b121949a6ccbebef6a144d2e1444db9dac990dc7dcc34c":
        raise ValueError("Center evaluation requires the predeclared cooperative checkpoint")
    protocol["effective_config"] = str(effective_config)
    if args.checkpoint:
        protocol["policy"] = "explicit checkpoint observation/network contract, issued_mean"
    if args.cooperative_center or args.single_transition:
        protocol["source_sha256"] = {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                ROOT / "UniLab/src/unilab/tasks/manipulation/table_tennis/pace_opponent.py",
                ROOT
                / "UniLab/src/unilab/tasks/manipulation/table_tennis/pace_cooperative_opponent.py",
            )
        }
    if args.sampling_probe:
        if (
            protocol["checkpoint_sha256"]
            != "979e770b579e68e5512a16dace21e6e65c730b109e82b2ae60023ad447663bac"
        ):
            raise ValueError("Sampling probe requires the predeclared frozen phase checkpoint")
        protocol.update(
            {
                "policy": "issued_mean until observed return; original Gaussian sampling thereafter",
                "sampling_seeds": [27001, 27002, 27003],
                "maximum_cases": 6,
                "baseline_issued_mean": [1, 4],
                "gate": "each development case has>=1 reaching5, total>=3/6 reaching5, safety0; diagnostic only",
                "not_whole_stochastic_training_reproduction": True,
            }
        )
    if args.frozen_start_probe:
        if (
            protocol["checkpoint_sha256"]
            != "2e7d6e026ce4931c89de5241e31d72feb4b188ccc0f436565f6acc423874576b"
        ):
            raise ValueError("Frozen-start probe requires its predeclared final checkpoint")
        protocol.update(
            {
                "policy": "original Gaussian until observed return; issued_mean thereafter",
                "phase_zero_sampling_seeds": {"71001": 33001, "71004": 33004},
                "maximum_cases": 2,
                "baseline_issued_mean": [1, 6],
                "baseline_directory": str(checkpoint.parent.parent / "final_physical"),
                "gate": "diagnostic only; stop after two regardless of outcome; no replacement streams",
            }
        )
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    cfg = registry.materialize_env_config("PantheraPaceReturn")
    apply_cfg_overrides(
        cfg, BackendAdapter(config, root_dir=ROOT / "UniLab").build_task_env_cfg_override()
    )
    scene_source = Path(cfg.scene.model_file)
    if not scene_source.is_absolute():
        scene_source = ROOT / "UniLab" / scene_source
    scene_path = out / "opponent_scene.xml"
    if args.second_return_candidate:
        scene_path.write_bytes(scene_source.read_bytes())
    else:
        materialize_opponent_scene(
            scene_source,
            scene_path,
            lateral_aim=args.lateral_aim,
            cooperative_pitch=args.single_transition,
        )
    cfg.scene.model_file = str(scene_path)
    axes = ("x", "y", "z", "yaw") if args.lateral_aim else ("x", "y", "z")
    if args.single_transition:
        axes = (*axes, "pitch")
    cfg.scene.entities["opponent"] = EntityCfg(
        root_body_name="opponent",
        joint_names=tuple(f"opponent_{a}" for a in axes),
        body_names=("opponent",),
        actuator_names=tuple(f"opponent_{a}_servo" for a in axes),
    )
    cfg.auto_reset = False
    cfg.max_episode_seconds = 6.0 if args.single_transition else 30.0
    cfg.rewards = {}
    cfg.terminations["return_done"] = TerminationTermCfg(func=physical_rally_done)
    cfg.validate()
    if args.cooperative_center or args.single_transition:
        marker_path = out / (
            "completion_71004_started.json"
            if args.complete_single_transition
            else "execution_started.json"
        )
        with marker_path.open("x") as marker:
            json.dump(
                {
                    "maximum_cases": protocol.get("maximum_cases", 2),
                    "training_updates": 0,
                    "no_restart": True,
                },
                marker,
            )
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
    predictor = load_apex_model(
        ROOT / "runs/ball_predictor_20261016/final_baseline/ball_apex_mlp.pt"
    )
    env_type = (
        PreparationEvaluationEnv
        if args.second_return_candidate and adaptation["type"] == "soft-ready-only"
        else PhysicalRallyEnv
    )
    env = env_type(
        cfg,
        backend,
        1,
        predictor,
        lateral_aim=args.lateral_aim,
        aim_profile="cooperative"
        if args.single_transition
        else ("center" if args.cooperative_center else "random"),
    )
    env.rally_limit = args.rally_limit
    results = []
    try:
        wrapped = RslRlVecEnvAdapter(env, device="cpu")
        runner = OnPolicyRunner(wrapped, algo_config_dict(config), log_dir=None, device="cpu")
        runner.load(str(checkpoint), map_location="cpu")
        runner.alg.eval_mode()
        frozen = (
            {k: v.clone() for k, v in runner.alg.actor.state_dict().items()}
            if record_distribution
            else {}
        )
        if record_distribution:
            env.sampling_log = SamplingLog(1, protocol["checkpoint_sha256"])
        arm = env.action_manager.get_term("arm")
        issued = PaceIssuedPositionReadout.from_action_terms(
            env.action_manager.get_term("rail"), arm
        )
        cases = [(s, p) for s in protocol["seeds"] for p in protocol.get("sampling_seeds", [None])]
        if args.complete_single_transition:
            cases = [(71004, None)]
        if args.frozen_start_probe:
            cases = [(s, protocol["phase_zero_sampling_seeds"][str(s)]) for s in protocol["seeds"]]
        retained_validation = {}
        for seed, sampling_seed in cases:
            suffix = f"_sampling_{sampling_seed}" if args.sampling_probe else ""
            case_path = out / f"case_{seed}{suffix}.json"
            if case_path.exists():
                saved = json.loads(case_path.read_text())
                baseline = json.loads(
                    (checkpoint.parent.parent / "final_physical" / f"case_{seed}.json").read_text()
                )
                checks = probe_prefix_checks(saved, baseline)
                checks["actor_weights_unchanged"] = saved["checks"]["actor_weights_unchanged"]
                if not all(checks.values()):
                    raise RuntimeError("Retained case failed validation; no repeat permitted")
                retained_validation[case_path.name] = {
                    "sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
                    "checks": checks,
                    "original_checks": saved["checks"],
                    "physical_replays_added": 0,
                }
                (out / "retained_case_validation.json").write_text(
                    json.dumps(retained_validation, indent=2) + "\n"
                )
                results.append(
                    {
                        "seed": seed,
                        "sampling_seed": sampling_seed,
                        "legal_returns": len(saved["legal_returns"]),
                        "safety": saved["safety"],
                        "retained_without_replay": True,
                        "checks": checks,
                    }
                )
                continue
            env.seed(seed)
            obs, _ = wrapped.reset()
            if sampling_seed is not None:
                torch.manual_seed(sampling_seed)
            trace = []
            substeps = []
            if args.substep_diagnostics:

                def record_robot_feedback(q, dq, force, active):
                    if active[0]:
                        substeps.append(
                            {
                                "time": float(env.physics_substeps[0] * env.physics_dt),
                                "q": q[0].tolist(),
                                "dq": dq[0].tolist(),
                                "forbidden_force_norm": np.linalg.norm(force[0], axis=-1).tolist(),
                            }
                        )

                env.robot_feedback_observer = record_robot_feedback
            first_observed_return = None
            for step in range(
                (150 if args.verify_rail_probe_landing else 110)
                if args.rail_reachability_probe
                else 300
                if args.single_transition
                else 1501
            ):
                input_snapshot = obs["policy"].clone() if record_distribution else None
                if (
                    args.frozen_start_probe
                    and first_observed_return is None
                    and float(input_snapshot[0, -1]) > 0.5
                ):
                    first_observed_return = {
                        "input_time": step * env.step_dt,
                        "policy_input": input_snapshot.numpy()[0].tolist(),
                        "target": np.concatenate(
                            (env.action_manager.get_term("rail").target[0], arm.target[0])
                        ).tolist(),
                        "diagnostic_ball_position": env.scene["ball"]
                        .data.root_link_pos_w[0]
                        .tolist(),
                        "diagnostic_ball_velocity": env.scene["ball"]
                        .data.root_link_lin_vel_w[0]
                        .tolist(),
                    }
                with torch.inference_mode():
                    if args.frozen_start_probe:
                        action, expected = frozen_start_sample(
                            runner.alg.actor,
                            obs,
                            issued,
                            torch.as_tensor(arm.target.copy()),
                            env.sampling_log,
                        )
                    elif args.sampling_probe:
                        action, expected = frozen_return_sample(
                            runner.alg.actor,
                            obs,
                            issued,
                            torch.as_tensor(arm.target.copy()),
                            env.sampling_log,
                        )
                    else:
                        mean = runner.alg.actor(obs, stochastic_output=False)
                        runner.alg.actor.distribution.update(mean)
                        action = issued(
                            mean, runner.alg.actor.output_std, torch.as_tensor(arm.target.copy())
                        )
                        rail_override = (
                            args.rail_reachability_probe
                            and step >= branch_step
                            and (
                                not args.verify_rail_probe_landing
                                or env.return_trackers[0].outgoing_state is None
                            )
                        )
                        if rail_override:
                            action = torch.tensor(
                                [reference["trace"][step]["issued_action"]], dtype=mean.dtype
                            )
                            action[0, 0] = 1.0
                        if args.cooperative_center or args.single_transition:
                            expected = action
                            env.sampling_log.stage(
                                mean.numpy(),
                                runner.alg.actor.output_std.numpy(),
                                action.numpy(),
                                input_snapshot.numpy(),
                                readout=("diagnostic_override" if rail_override else "issued_mean"),
                            )
                obs, _, done, _ = wrapped.step(action)
                trace.append(
                    {
                        "time": (step + 1) * env.step_dt,
                        "ball_position": env.scene["ball"].data.root_link_pos_w[0].tolist(),
                        "ball_velocity": env.scene["ball"].data.root_link_lin_vel_w[0].tolist(),
                        "robot_q": env.scene["robot"].data.joint_pos[0].tolist(),
                        "robot_dq": env.scene["robot"].data.joint_vel[0].tolist(),
                        "issued_action": action.numpy()[0].tolist(),
                        "contact_bodies": env.robot_feedback.contact_seen[0].tolist(),
                        "opponent_q": env.scene["opponent"].data.joint_pos[0].tolist(),
                        "opponent_dq": env.scene["opponent"].data.joint_vel[0].tolist(),
                        "opponent_target": env.opponent_target[0].tolist(),
                        **(
                            {"physics_contact_samples": env.step_contact_samples[0]}
                            if args.single_transition
                            else {}
                        ),
                    }
                )
                if args.substep_diagnostics:
                    trace[-1]["robot_substeps"] = substeps
                    substeps = []
                if record_distribution:
                    trace[-1].update(
                        {
                            "policy_input": input_snapshot.numpy()[0].tolist(),
                            "policy_distribution": env.sampling_log.sample(0),
                            "expected_issued_action": expected.numpy()[0].tolist(),
                            "target": np.concatenate(
                                (env.action_manager.get_term("rail").target[0], arm.target[0])
                            ).tolist(),
                        }
                    )
                if bool(done[0]):
                    break
                if args.rail_reachability_probe and step < branch_step:
                    if trace[-1] != reference["trace"][step]:
                        raise RuntimeError(f"Baseline replay diverged before branch at step {step}")
            result = {
                "seed": seed,
                "steps": step + 1,
                "legal_returns": env.rally_records[0],
                "opponent_events": env.opponent_events[0],
                "current_events": [asdict(e) for e in env.return_trackers[0].events],
                "terminal_contact_samples": env.step_contact_samples[0],
                "terminal_robot_sample": env.robot_sample(0),
                "failure": env.return_trackers[0].failure_reason,
                "rally_failed": bool(env.rally_failed[0]),
                "rally_failure_reason": env.rally_failure_reason[0],
                "safety": bool(env.robot_feedback.safety_latched[0]),
                "trace": trace,
            }
            suffix = f"_sampling_{sampling_seed}" if args.sampling_probe else ""
            if args.cooperative_center or args.single_transition:
                result["checks"] = {
                    "actor_weights_unchanged": all(
                        torch.equal(v, frozen[k]) for k, v in runner.alg.actor.state_dict().items()
                    ),
                }
                if args.rail_reachability_probe:
                    result["checks"]["complete_prefix_match"] = len(trace) > branch_step
                if args.cooperative_center:
                    result["checks"]["all_recorded_contact_aims_center"] = all(
                        e["aim_y"] == 0 for e in result["opponent_events"] if e["kind"] == "contact"
                    )
            if args.frozen_start_probe:
                unchanged = all(
                    torch.equal(v, frozen[k]) for k, v in runner.alg.actor.state_dict().items()
                )
                baseline = json.loads(
                    (checkpoint.parent.parent / "final_physical" / f"case_{seed}.json").read_text()
                )
                prefix_equal = all(
                    trace[i]["ball_position"] == baseline["trace"][i]["ball_position"]
                    for i in range(min(5, len(trace), len(baseline["trace"])))
                )
                result.update(
                    {
                        "sampling_seed": sampling_seed,
                        "first_observed_return": first_observed_return,
                        "checks": {
                            "actor_weights_unchanged": unchanged,
                            "initial_ball_prefix_equal": prefix_equal,
                        },
                    }
                )
            if args.sampling_probe:
                baseline = json.loads(
                    (checkpoint.parent.parent / "final_physical" / f"case_{seed}.json").read_text()
                )
                checks = probe_prefix_checks(result, baseline)
                checks["actor_weights_unchanged"] = all(
                    torch.equal(v, frozen[k]) for k, v in runner.alg.actor.state_dict().items()
                )
                result.update({"sampling_seed": sampling_seed, "checks": checks})
            (out / f"case_{seed}{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
            if (args.cooperative_center or args.single_transition) and not all(
                result["checks"].values()
            ):
                raise RuntimeError("Center invariant failed; saved case, no replacement")
            if args.frozen_start_probe and not all(result["checks"].values()):
                raise RuntimeError(
                    "Frozen-start invariant failed; saved case, stop without replacement"
                )
            if args.sampling_probe and not all(checks.values()):
                raise RuntimeError(
                    "Fixed-prefix/weight comparison failed; stop without replacing case"
                )
            summary = {
                k: v
                for k, v in result.items()
                if k not in ("trace", "legal_returns", "current_events")
            }
            summary["legal_returns"] = len(result["legal_returns"])
            results.append(summary)
            print(json.dumps(summary), flush=True)
        (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
