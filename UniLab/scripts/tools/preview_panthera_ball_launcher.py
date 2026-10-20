"""Preview random incoming balls with the arm displayed at home.

On macOS: uv run mjpython scripts/tools/preview_panthera_ball_launcher.py
Default: ball-trajectory preview with robot collisions disabled locally.
Use --robot-collisions to observe the full scene, including passive home hits.
Use --pace-short for L1 lateral expansion of PACE Short with per-substep air drag.
Use --pace-short --apex-mlp to compare the trained MLP with the simulated apex.
Use --pace-short --validate N --output-dir PATH for headless physics checks.
This viewer uses the task sampler and scene; it is not a hitting controller.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    ServeLauncherCfg,
    load_pace_short_feed,
    sample_ball_launch,
)


def _load_preview_model(*, robot_collisions: bool) -> mujoco.MjModel:
    """Load a separate preview model without modifying the task scene."""
    path = ASSETS_ROOT_PATH / "robots/panthera/scene.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    if not robot_collisions:
        # The current scene has no explicit ball/robot contact pairs. Disable
        # robot geometry collisions only in this separately loaded viewer model.
        robot_bodies = {model.body("rail_carriage").id}
        for body in range(model.nbody):
            if model.body_parentid[body] in robot_bodies:
                robot_bodies.add(body)
        robot_geoms = np.isin(model.geom_bodyid, list(robot_bodies))
        model.geom_contype[robot_geoms] = 0
        model.geom_conaffinity[robot_geoms] = 0
    return model


def _draw_observed_trajectory(
    scene: mujoco.MjvScene,
    observed: list[tuple[float, float, float]],
) -> None:
    """Draw measured ball history as non-physical viewer geometry."""
    scene.ngeom = 0
    for a, b in zip(observed[:-1], observed[1:]):
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_LINE,
            np.zeros(3),
            np.asarray(a),
            np.eye(3).ravel(),
            np.asarray([0.1, 0.8, 1.0, 1.0], dtype=np.float32),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2.5, a, b)
        scene.ngeom += 1


def _draw_apex_markers(
    scene: mujoco.MjvScene,
    prediction: np.ndarray | None,
    true_apex: np.ndarray | None,
) -> None:
    """Append predicted and simulated apex markers to the current viewer scene."""
    for point, color in (
        (prediction, [1.0, 0.43, 0.08, 1.0]),
        (true_apex, [0.1, 0.9, 0.2, 1.0]),
    ):
        if point is None or scene.ngeom >= scene.maxgeom:
            continue
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.027),
            point,
            np.eye(3).ravel(),
            np.asarray(color, dtype=np.float32),
        )
        scene.ngeom += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--pace-short",
        action="store_true",
        help="L1 lateral expansion of PACE Short sampling with quadratic air drag",
    )
    parser.add_argument(
        "--validate",
        type=int,
        metavar="N",
        help="Headless replay of N random feeds plus 16 parameter corners",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="New output directory for headless validation"
    )
    parser.add_argument("--fixed-serve", action="store_true", help="Repeat one baseline serve")
    parser.add_argument(
        "--robot-collisions", action="store_true", help="Keep robot collisions in the preview"
    )
    parser.add_argument(
        "--apex-mlp", action="store_true", help="Overlay the trained rebound-apex MLP"
    )
    default_apex_checkpoint = (
        Path(__file__).resolve().parents[3]
        / "runs/ball_predictor_20261016/final_baseline/ball_apex_mlp.pt"
    )
    parser.add_argument("--apex-checkpoint", type=Path, default=default_apex_checkpoint)
    args = parser.parse_args()
    if args.apex_mlp and not args.pace_short:
        parser.error("MLP apex 预览需要 --pace-short。")
    if args.apex_mlp and args.validate is not None:
        parser.error("--apex-mlp 仅用于交互预览，不能与 headless --validate 同用。")
    if args.apex_mlp and not args.apex_checkpoint.is_file():
        parser.error(f"找不到 MLP 检查点：{args.apex_checkpoint}")
    if args.validate is not None and (
        not args.pace_short or args.validate <= 0 or args.output_dir is None
    ):
        parser.error("独立验证需要 --pace-short --validate 正整数 --output-dir 新目录。")
    apex_model = None
    if args.apex_mlp:
        import torch

        from unilab.tasks.manipulation.table_tennis.apex_predictor import load_apex_model

        apex_model = load_apex_model(args.apex_checkpoint)
        if apex_model.history_len != 5:
            parser.error("当前 MLP 需要 5 帧、50 Hz 的位置历史。")
        print(f"MLP 检查点：{args.apex_checkpoint}")
        print("橙色：MLP 预测反弹最高点；绿色：仿真测得的反弹最高点。")
    model = _load_preview_model(robot_collisions=args.robot_collisions)
    air_drag = None
    if args.pace_short:
        cfg, air_drag = load_pace_short_feed()
        if model.opt.density != 0 or model.opt.viscosity != 0:
            parser.error("模型已有原生流体作用，不能重复施加空气阻力。")
        print(
            "PACE Short（L1 横向扩展）：直接过网后本方落台，初始无旋转；"
            "球与桌面接触参数沿用当前场景。"
        )
        print(f"出球横向位置 {cfg.lateral_range} m；已扩展原 PACE 横向分布。")
        print(
            f"前向速度 {cfg.speed_range} m/s；横向速度 {cfg.lateral_speed_range} m/s；竖直速度 {cfg.vertical_speed_range} m/s。"
        )
        print(
            f"每物理子步施加平方速度阻力：Cd={air_drag.drag_coefficient}，空气密度={air_drag.air_density} kg/m³；Magnus 关闭。"
        )
    else:
        cfg = ServeLauncherCfg()
    if args.validate is not None:
        if args.fixed_serve or args.robot_collisions:
            parser.error(
                "独立来球验证使用随机球并隔离机器人碰撞；不能配合 --fixed-serve/--robot-collisions。"
            )
        from unilab.tasks.manipulation.table_tennis.feed_validation import (
            summarize_feed_validation,
            validate_direct_feeds,
        )

        if args.output_dir.exists():
            parser.error("输出目录已经存在，请选择新目录以保留此前记录。")
        rng = np.random.default_rng(args.seed)
        random_feeds = [sample_ball_launch(rng, cfg) for _ in range(args.validate)]
        corners = [
            sample_ball_launch(
                rng,
                replace(
                    cfg,
                    lateral_range=(y, y),
                    speed_range=(speed, speed),
                    lateral_speed_range=(vy, vy),
                    vertical_speed_range=(vz, vz),
                ),
            )
            for y, speed, vy, vz in product(
                cfg.lateral_range,
                cfg.speed_range,
                cfg.lateral_speed_range,
                cfg.vertical_speed_range,
            )
        ]
        assert air_drag is not None
        model_file = str(ASSETS_ROOT_PATH / "robots/panthera/scene.xml")
        records = validate_direct_feeds(
            random_feeds + corners,
            model_file=model_file,
            candidate_x=-1.53,
            physics_dt=float(model.opt.timestep),
            air_drag=air_drag,
        )
        summary = {
            "seed": args.seed,
            "launcher": asdict(cfg),
            "air_drag": asdict(air_drag),
            "scene_sha256": hashlib.sha256(Path(model_file).read_bytes()).hexdigest(),
            "random": summarize_feed_validation(records[: args.validate]),
            "corners": summarize_feed_validation(records[args.validate :]),
        }
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        (args.output_dir / "feeds.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        **row,
                        "group": "random" if i < args.validate else "corner",
                    }
                )
                + "\n"
                for i, row in enumerate(records)
            )
        )
        print(json.dumps(summary, indent=2))
        return
    if args.robot_collisions:
        print("完整场景预览：保留机器人碰撞；home 姿态可能被动碰球并改变球路。")
    else:
        print("球路预览：仅此预览关闭机器人碰撞；主环境保留碰撞。")
    data = mujoco.MjData(model)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    qpos = model.jnt_qposadr[joint]
    dof = model.jnt_dofadr[joint]
    rng = np.random.default_rng(args.seed)
    if args.fixed_serve:
        if args.pace_short:
            cfg = replace(
                cfg,
                **{
                    name: (sum(getattr(cfg, name)) / 2,) * 2
                    for name in (
                        "lateral_range",
                        "speed_range",
                        "lateral_speed_range",
                        "vertical_speed_range",
                    )
                },
            )
        else:
            cfg = replace(
                cfg,
                lateral_range=(0.0, 0.0),
                speed_range=(2.9, 2.9),
                receiver_bounce_range=(-0.94, -0.94),
                receiver_peak_range=(0.32, 0.32),
            )
    if not args.pace_short:
        print(
            f"端线发球：X={cfg.launch_x:.2f} m，发射水平速度 "
            f"{cfg.speed_range[0]:.2f}–{cfg.speed_range[1]:.2f} m/s；"
            "先对方半台反弹，再过网、己方半台反弹；无初始旋转。"
        )
    display_dt = 0.01
    display_substeps = round(display_dt / model.opt.timestep)
    observed: deque[tuple[float, float, float]] = deque(maxlen=200)
    apex_positions: deque[np.ndarray] = deque(maxlen=5)
    apex_prediction: np.ndarray | None = None
    true_apex: np.ndarray | None = None
    rebound_peak: np.ndarray | None = None
    has_bounced = False
    last_apex_sample_time = -1.0
    last_ball_vz = 0.0
    reported_apex_error = False

    def launch() -> None:
        nonlocal apex_prediction, true_apex, rebound_peak, has_bounced
        nonlocal last_apex_sample_time, last_ball_vz, reported_apex_error
        mujoco.mj_resetDataKeyframe(model, data, home)
        ball = sample_ball_launch(rng, cfg)
        data.qpos[qpos : qpos + 3] = ball.position
        data.qvel[dof : dof + 3] = ball.linear_velocity
        data.qvel[dof + 3 : dof + 6] = 0.0
        mujoco.mj_forward(model, data)
        observed.clear()
        apex_positions.clear()
        apex_prediction = None
        true_apex = None
        rebound_peak = None
        has_bounced = False
        last_apex_sample_time = -1.0
        last_ball_vz = float(data.qvel[dof + 2])
        reported_apex_error = False

    launch()
    ball_geom = model.geom("ball_geom").id
    ball_body = int(model.geom_bodyid[ball_geom])
    ball_radius = float(model.geom_size[ball_geom, 0])
    table_geom = model.geom("table_top").id
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            started = time.perf_counter()
            if data.time >= 2.0:
                launch()
            if args.pace_short:
                observed.append(tuple(data.qpos[qpos : qpos + 3]))
            if apex_model is not None and (
                last_apex_sample_time < 0 or data.time - last_apex_sample_time >= 0.02 - 1e-9
            ):
                apex_positions.append(data.qpos[qpos : qpos + 3].copy())
                last_apex_sample_time = float(data.time)
                if len(apex_positions) == apex_model.history_len:
                    batch = torch.from_numpy(np.asarray(apex_positions, dtype=np.float32)[None])
                    with torch.inference_mode():
                        apex_prediction = apex_model(batch)[0].cpu().numpy()
            for _ in range(display_substeps):
                if air_drag is not None:
                    data.xfrc_applied[ball_body, :3] = air_drag.force(
                        data.qvel[dof : dof + 3], radius=ball_radius
                    )
                mujoco.mj_step(model, data)
                if apex_model is not None:
                    position = data.qpos[qpos : qpos + 3].copy()
                    vz = float(data.qvel[dof + 2])
                    table_contact = any(
                        {int(contact.geom1), int(contact.geom2)} == {ball_geom, table_geom}
                        for contact in data.contact[: data.ncon]
                    )
                    if not has_bounced and last_ball_vz < 0.0 <= vz and table_contact:
                        has_bounced = True
                        rebound_peak = position
                    elif has_bounced and rebound_peak is not None and vz > 0.0:
                        if position[2] > rebound_peak[2]:
                            rebound_peak = position
                    elif has_bounced and true_apex is None and last_ball_vz > 0.0 >= vz:
                        true_apex = (
                            rebound_peak.copy() if rebound_peak is not None else position.copy()
                        )
                        if apex_prediction is not None and not reported_apex_error:
                            error = float(np.linalg.norm(apex_prediction - true_apex))
                            print(f"本球反弹最高点误差：{error * 100:.1f} cm。")
                            reported_apex_error = True
                    last_ball_vz = vz
            if args.pace_short:
                with viewer.lock():
                    _draw_observed_trajectory(viewer.user_scn, list(observed))
                    if apex_model is not None:
                        _draw_apex_markers(viewer.user_scn, apex_prediction, true_apex)
            viewer.sync()
            remaining = display_dt - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
