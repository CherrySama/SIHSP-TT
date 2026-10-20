"""Offline supervised apex experiment using the existing diagnostic physics path.

This is not an RL runtime. The task sampler and feed validation own simulation;
this module owns dataset splits, position windows, optimisation and held-out
evaluation. Neither the old analytical predictor nor PPO supplies any labels.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import multiprocessing
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from omegaconf import OmegaConf

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.manipulation.table_tennis.apex_predictor import (
    ApexWindows,
    BallApexMLP,
    build_apex_windows,
    load_apex_model,
)
from unilab.tasks.manipulation.table_tennis.ball_aerodynamics import BallAerodynamicsCfg
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    BallLaunch,
    load_pace_short_feed,
    sample_ball_launch,
)
from unilab.tasks.manipulation.table_tennis.feed_validation import validate_direct_feeds


@dataclass(frozen=True)
class ApexTrainingCfg:
    history_len: int
    observation_dt: float
    hidden_sizes: tuple[int, int]
    learning_rate: float
    batch_size: int
    max_epochs: int
    patience: int
    train_serves: int
    validation_serves: int
    test_serves: int
    train_seed: int
    validation_seed: int
    test_seed: int
    model_seed: int
    training_noise_max_std: float
    training_noise_seed: int
    validation_noise_std: float
    validation_noise_seed: int
    test_noise_seed: int
    noise_eval_std: tuple[float, ...]
    early_lead_time: float
    tolerance_m: float
    cpu_threads: int
    collection_workers: int


def load_apex_training_cfg(*, pilot: bool = False) -> ApexTrainingCfg:
    path = Path(__file__).parents[3] / "conf/predictor/ball_apex.yaml"
    values = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(path), resolve=True))
    values["hidden_sizes"] = tuple(values["hidden_sizes"])
    values["noise_eval_std"] = tuple(values["noise_eval_std"])
    cfg = ApexTrainingCfg(**values)
    if pilot:
        cfg = replace(
            cfg,
            train_serves=128,
            validation_serves=32,
            test_serves=32,
            max_epochs=30,
            patience=10,
            train_seed=cfg.train_seed + 100000,
            validation_seed=cfg.validation_seed + 100000,
            test_seed=cfg.test_seed + 100000,
            collection_workers=1,
        )
    if min(cfg.train_serves, cfg.validation_serves, cfg.test_serves, cfg.max_epochs) <= 0:
        raise ValueError("Split sizes and epoch count must be positive")
    if len({cfg.train_seed, cfg.validation_seed, cfg.test_seed}) != 3:
        raise ValueError("Train, validation and test must use different serve seeds")
    return cfg


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _collect_chunk(
    job: tuple[list[BallLaunch], str, float, BallAerodynamicsCfg],
) -> list[dict[str, Any]]:
    """Read-only physical replay worker; ordered results are written by the parent."""
    launches, scene, observation_dt, air = job
    return validate_direct_feeds(
        launches,
        model_file=scene,
        candidate_x=-1.53,
        air_drag=air,
        record_trajectory=True,
        observation_dt=observation_dt,
    )


def collect_apex_records(
    cfg: ApexTrainingCfg, output_dir: Path
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Choose independent serve seeds before generating any history windows."""
    launcher, air = load_pace_short_feed()
    scene = ASSETS_ROOT_PATH / "robots/panthera/scene.xml"
    scene_sha = hashlib.sha256(scene.read_bytes()).hexdigest()
    source_paths = [
        Path(__file__),
        Path(__file__).with_name("apex_predictor.py"),
        Path(__file__).with_name("feed_validation.py"),
        Path(__file__).with_name("feed_events.py"),
        Path(__file__).with_name("ball_aerodynamics.py"),
        Path(__file__).with_name("ball_launcher.py"),
        Path(__file__).parents[3] / "conf/feeds/pace_short.yaml",
        Path(__file__).parents[3] / "conf/predictor/ball_apex.yaml",
        scene,
    ]
    snapshots = output_dir / "source_snapshot"
    snapshots.mkdir()
    source_hashes = {}
    for path in source_paths:
        content = path.read_bytes()
        source_hashes[path.name] = hashlib.sha256(content).hexdigest()
        (snapshots / path.name).write_bytes(content)
    groups: dict[str, list[dict[str, Any]]] = {}
    manifest: dict[str, Any] = {
        "training_config": asdict(cfg),
        "launcher": asdict(launcher),
        "air_drag": asdict(air),
        "scene_sha256": scene_sha,
        "source_sha256": source_hashes,
        "coordinates": "fixed table frame; ball centre in metres",
        "features": "five past/present positions; no velocities, contacts or label times",
        "label": "first free-flight apex after actual receiver table contact",
        "history_order": "oldest_to_newest",
        "splits": {},
    }
    all_initial_states: set[tuple[float, ...]] = set()
    next_id = 0
    requests = (
        ("train", cfg.train_serves, cfg.train_seed),
        ("validation", cfg.validation_serves, cfg.validation_seed),
        ("test", cfg.test_serves, cfg.test_seed),
        ("corners", 16, cfg.test_seed + 1),
    )
    with (
        gzip.open(output_dir / "trajectories.jsonl.gz", "wt") as stream,
        ProcessPoolExecutor(
            max_workers=cfg.collection_workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool,
    ):
        for split, count, seed in requests:
            rng = np.random.default_rng(seed)
            if split == "corners":
                launches = [
                    sample_ball_launch(
                        rng,
                        replace(
                            launcher,
                            lateral_range=(y, y),
                            speed_range=(speed, speed),
                            lateral_speed_range=(vy, vy),
                            vertical_speed_range=(vz, vz),
                        ),
                    )
                    for y, speed, vy, vz in product(
                        launcher.lateral_range,
                        launcher.speed_range,
                        launcher.lateral_speed_range,
                        launcher.vertical_speed_range,
                    )
                ]
            else:
                launches = [sample_ball_launch(rng, launcher) for _ in range(count)]
            for launch in launches:
                initial_state = (*launch.position, *launch.linear_velocity)
                if initial_state in all_initial_states:
                    raise ValueError("The same initial serve occurs in two data splits")
                all_initial_states.add(initial_state)
            started = time.perf_counter()
            jobs = [
                (launches[start : start + 128], str(scene), cfg.observation_dt, air)
                for start in range(0, len(launches), 128)
            ]
            rows = []
            for chunk in pool.map(_collect_chunk, jobs):
                rows.extend(chunk)
                print(f"物理采集 {split}：{len(rows)}/{count}", flush=True)
            for row in rows:
                row.update(trajectory_id=next_id, split=split, seed=seed)
                next_id += 1
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            groups[split] = rows
            manifest["splits"][split] = {
                "seed": seed,
                "serves_requested": count,
                "valid_apex_labels": sum(row["apex_label_valid"] for row in rows),
                "invalid_reasons": dict(
                    Counter(
                        row["apex_label_invalid_reason"]
                        for row in rows
                        if not row["apex_label_valid"]
                    )
                ),
                "trajectory_ids": [row["trajectory_id"] for row in rows],
                "collection_seconds": time.perf_counter() - started,
            }
            print(
                f"采集 {split}：{manifest['splits'][split]['valid_apex_labels']}/{count} "
                f"完整最高点标签，{time.perf_counter() - started:.1f} 秒",
                flush=True,
            )
    if hashlib.sha256(scene.read_bytes()).hexdigest() != scene_sha:
        raise RuntimeError("The scene changed during data collection")
    if any(
        hashlib.sha256(path.read_bytes()).hexdigest() != source_hashes[path.name]
        for path in source_paths
    ):
        raise RuntimeError("Predictor or physics source changed during data collection")
    first = groups["train"][0]
    manifest["physics"] = {
        key: first[key]
        for key in (
            "physics_dt",
            "ball_mass_kg",
            "ball_radius_m",
            "ball_table_friction",
            "ball_table_condim",
            "ball_table_solref",
            "ball_table_solimp",
        )
    }
    _write_json(output_dir / "dataset_manifest.json", manifest)
    return groups, manifest


def prediction_metrics(
    predictions: np.ndarray, windows: ApexWindows, mask: np.ndarray, tolerance_m: float
) -> dict[str, Any]:
    """Mean/RMSE weight serves equally; distance quantiles describe all windows."""
    if not np.any(mask):
        return {"windows": 0, "serves": 0}
    errors = predictions[mask] - windows.targets[mask]
    distances = np.linalg.norm(errors, axis=1)
    ids, inverse = np.unique(windows.serve_ids[mask], return_inverse=True)
    counts = np.bincount(inverse)

    def balanced_mean(values: np.ndarray) -> float:
        return float(np.mean(np.bincount(inverse, weights=values) / counts))

    return {
        "windows": int(len(errors)),
        "serves": int(len(ids)),
        "mean_3d_error_m": balanced_mean(distances),
        "rmse_3d_m": float(np.sqrt(balanced_mean(distances**2))),
        "window_median_3d_error_m": float(np.median(distances)),
        "window_p95_3d_error_m": float(np.quantile(distances, 0.95)),
        "max_3d_error_m": float(distances.max()),
        "axis_rmse_m": [float(np.sqrt(balanced_mean(errors[:, i] ** 2))) for i in range(3)],
        "within_tolerance_rate": balanced_mean((distances <= tolerance_m).astype(float)),
        "tolerance_m": tolerance_m,
    }


def evaluate_apex_model(
    model: BallApexMLP, windows: ApexWindows, cfg: ApexTrainingCfg
) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    with torch.no_grad():
        predictions = model(torch.from_numpy(windows.positions)).cpu().numpy()
    masks = {
        "all": np.ones(len(windows), dtype=bool),
        "before_bounce": windows.before_bounce,
        "after_bounce": ~windows.before_bounce,
        "lead_at_least_150ms": windows.lead_times >= cfg.early_lead_time,
        "left_outer": windows.targets[:, 1] < -0.45,
        "right_outer": windows.targets[:, 1] > 0.45,
    }
    for query in (0.08, 0.16, 0.24, 0.32, 0.40, 0.48, 0.56):
        masks[f"query_{query:.2f}s"] = np.isclose(windows.query_times, query, rtol=0, atol=1e-9)
    return {
        name: prediction_metrics(predictions, windows, mask, cfg.tolerance_m)
        for name, mask in masks.items()
    }, predictions


def fit_apex_model(
    train: ApexWindows,
    validation: ApexWindows,
    cfg: ApexTrainingCfg,
    output_dir: Path,
    *,
    training_records: list[dict[str, Any]],
) -> tuple[BallApexMLP, dict[str, Any]]:
    """Optimise on training windows; only validation chooses epoch/weights."""
    if not len(train) or not len(validation):
        raise ValueError("Training and validation need valid position windows")
    if set(train.serve_ids) & set(validation.serve_ids):
        raise ValueError("A serve cannot be in both training and validation")
    if not np.isfinite(cfg.training_noise_max_std) or cfg.training_noise_max_std < 0:
        raise ValueError("Training noise must be finite and non-negative")
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.model_seed)
    model = BallApexMLP(cfg.history_len, cfg.hidden_sizes)
    x, y = torch.from_numpy(train.positions), torch.from_numpy(train.targets)
    model.fit_normalisation(x, y)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    generator = torch.Generator().manual_seed(cfg.model_seed)
    best_rmse, best_epoch, stale = float("inf"), 0, 0
    best_state = copy.deepcopy(model.state_dict())
    history = []
    started = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        epoch_x = x
        if cfg.training_noise_max_std > 0:
            augmented = build_apex_windows(
                training_records,
                history_len=cfg.history_len,
                observation_dt=cfg.observation_dt,
                noise_std=cfg.training_noise_max_std,
                noise_seed=cfg.training_noise_seed + epoch,
                vary_noise_by_serve=True,
            )
            if not np.array_equal(augmented.serve_ids, train.serve_ids) or not np.array_equal(
                augmented.targets, train.targets
            ):
                raise ValueError("Training augmentation changed trajectory membership or labels")
            epoch_x = torch.from_numpy(augmented.positions)
        order = torch.randperm(len(train), generator=generator)
        squared_error = 0.0
        for batch in order.split(cfg.batch_size):
            optimiser.zero_grad(set_to_none=True)
            predictions = model(epoch_x[batch])
            loss = torch.nn.functional.mse_loss(predictions, y[batch])
            loss.backward()
            optimiser.step()
            squared_error += float(loss.detach()) * len(batch)
        metrics, _ = evaluate_apex_model(model, validation, cfg)
        rmse = metrics["all"]["rmse_3d_m"]
        if rmse < best_rmse - 1e-5:
            best_rmse, best_epoch, stale = rmse, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_mse_m2": squared_error / len(train),
                "validation_rmse_3d_m": rmse,
            }
        )
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch}：验证三维 RMSE {rmse * 1000:.2f} mm", flush=True)
        if stale >= cfg.patience:
            break
    model.load_state_dict(best_state)
    _write_json(output_dir / "training_history.json", history)
    return model, {
        "device": "cpu",
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_validation_rmse_3d_m": best_rmse,
        "training_seconds": time.perf_counter() - started,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "training_noise_max_std_m": cfg.training_noise_max_std,
        "training_noise_seed": cfg.training_noise_seed,
        "validation_selection": "all-window serve-balanced 3D RMSE at fixed validation noise",
        "training_loss": "coordinate MSE",
    }


def load_apex_records(
    dataset_dir: Path, cfg: ApexTrainingCfg
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Reuse complete trajectories, checking split membership before training."""
    manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text())
    data_file = dataset_dir / "trajectories.jsonl.gz"
    if hashlib.sha256(data_file.read_bytes()).hexdigest() != manifest["trajectory_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    groups: dict[str, list[dict[str, Any]]] = {}
    ids: set[int] = set()
    initial_states: set[tuple[float, ...]] = set()
    with gzip.open(data_file, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = int(row["trajectory_id"])
            state = (*row["position"], *row["velocity"])
            if identifier in ids or state in initial_states:
                raise ValueError("Duplicate trajectory or initial state across data splits")
            ids.add(identifier)
            initial_states.add(state)
            groups.setdefault(row["split"], []).append(row)
    expected = {
        "train": (cfg.train_serves, cfg.train_seed),
        "validation": (cfg.validation_serves, cfg.validation_seed),
        "test": (cfg.test_serves, cfg.test_seed),
        "corners": (16, cfg.test_seed + 1),
    }
    if set(groups) != set(expected):
        raise ValueError("Dataset must contain train, validation, test and corners splits")
    for name, (count, seed) in expected.items():
        rows = groups[name]
        if len(rows) != count or (name != "corners" and any(r["seed"] != seed for r in rows)):
            raise ValueError(f"Dataset split {name} does not match configured count/seed")
        if [r["trajectory_id"] for r in rows] != manifest["splits"][name]["trajectory_ids"]:
            raise ValueError(f"Dataset split {name} disagrees with its manifest")
        build_apex_windows(rows, history_len=cfg.history_len, observation_dt=cfg.observation_dt)
    return groups, manifest


def run_apex_training(
    output_dir: Path, cfg: ApexTrainingCfg, *, dataset_dir: Path | None = None
) -> dict[str, Any]:
    """Collect or reuse data, train, freeze, reload and report held-out metrics."""
    if output_dir.exists():
        raise FileExistsError("Choose a new output directory; previous runs are immutable")
    output_dir.mkdir(parents=True)
    if dataset_dir is None:
        groups, manifest = collect_apex_records(cfg, output_dir)
        manifest["trajectory_sha256"] = hashlib.sha256(
            (output_dir / "trajectories.jsonl.gz").read_bytes()
        ).hexdigest()
        _write_json(output_dir / "dataset_manifest.json", manifest)
    else:
        groups, manifest = load_apex_records(dataset_dir, cfg)
        for name in ("trajectories.jsonl.gz", "dataset_manifest.json"):
            shutil.copy2(dataset_dir / name, output_dir / name)
    _write_json(output_dir / "run_config.json", asdict(cfg))
    windows = {
        split: build_apex_windows(
            rows, history_len=cfg.history_len, observation_dt=cfg.observation_dt
        )
        for split, rows in groups.items()
    }
    split_ids = [set(batch.serve_ids) for batch in windows.values()]
    for i, ids in enumerate(split_ids):
        if any(ids & other for other in split_ids[i + 1 :]):
            raise ValueError("A trajectory leaked between data splits")
    validation = build_apex_windows(
        groups["validation"],
        history_len=cfg.history_len,
        observation_dt=cfg.observation_dt,
        noise_std=cfg.validation_noise_std,
        noise_seed=cfg.validation_noise_seed,
    )
    model, training = fit_apex_model(
        windows["train"], validation, cfg, output_dir, training_records=groups["train"]
    )
    checkpoint = output_dir / "ball_apex_mlp.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {"history_len": cfg.history_len, "hidden_sizes": cfg.hidden_sizes},
            "training_config": asdict(cfg),
            "metadata": manifest,
            "training": training,
        },
        checkpoint,
    )
    reloaded = load_apex_model(checkpoint)
    with torch.no_grad():
        probe = torch.from_numpy(windows["validation"].positions[:32])
        torch.testing.assert_close(model(probe), reloaded(probe), rtol=0, atol=0)
    report: dict[str, Any] = {
        "training": training,
        "window_counts": {name: len(batch) for name, batch in windows.items()},
        "trajectory_counts": {
            name: len(np.unique(batch.serve_ids)) for name, batch in windows.items()
        },
        "metric_definition": "serve-balanced mean/RMSE; distance percentiles over windows",
        "checkpoint_reload_identical": True,
        "normalisation_source": "training windows only",
        "corner_set_role": "fixed known boundary diagnostic, not an untouched random test set",
        "test_noise_std_m": {},
    }
    for noise in cfg.noise_eval_std:
        test = build_apex_windows(
            groups["test"],
            history_len=cfg.history_len,
            observation_dt=cfg.observation_dt,
            noise_std=noise,
            noise_seed=cfg.test_noise_seed,
        )
        metrics, predictions = evaluate_apex_model(reloaded, test, cfg)
        report["test_noise_std_m"][str(noise)] = metrics
        np.savez_compressed(
            output_dir / f"test_predictions_{noise:g}m.npz",
            predictions=predictions,
            targets=test.targets,
            serve_ids=test.serve_ids,
            query_times=test.query_times,
            lead_times=test.lead_times,
            before_bounce=test.before_bounce,
        )
    corner_metrics, _ = evaluate_apex_model(reloaded, windows["corners"], cfg)
    report["corners"] = corner_metrics
    train_apex = np.asarray(
        [row["rebound_apex_position"] for row in groups["train"] if row["apex_label_valid"]]
    ).mean(0)
    test = windows["test"]
    report["training_mean_apex_baseline"] = prediction_metrics(
        np.broadcast_to(train_apex, test.targets.shape),
        test,
        np.ones(len(test), dtype=bool),
        cfg.tolerance_m,
    )
    report["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    _write_json(output_dir / "evaluation.json", report)
    print(
        json.dumps(
            {"training": training, "clean_test": report["test_noise_std_m"]["0.0"]["all"]}, indent=2
        ),
        flush=True,
    )
    return report
