"""Causal position-only prediction against physical apex labels."""

import gzip
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("mujoco")

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.manipulation.table_tennis.apex_predictor import (
    ApexWindows,
    BallApexMLP,
    build_apex_windows,
)
from unilab.tasks.manipulation.table_tennis.apex_training import (
    evaluate_apex_model,
    fit_apex_model,
    load_apex_records,
    load_apex_training_cfg,
    prediction_metrics,
)
from unilab.tasks.manipulation.table_tennis.ball_launcher import (
    load_pace_short_feed,
    sample_ball_launch,
)
from unilab.tasks.manipulation.table_tennis.feed_validation import validate_direct_feeds


def test_position_trace_is_fixed_rate_and_reaches_real_apex():
    cfg, air = load_pace_short_feed()
    launch = sample_ball_launch(np.random.default_rng(91), cfg)
    row = validate_direct_feeds(
        [launch],
        model_file=str(ASSETS_ROOT_PATH / "robots/panthera/scene.xml"),
        candidate_x=-0.3,
        air_drag=air,
        record_trajectory=True,
    )[0]
    assert row["apex_label_valid"] and row["apex_label_invalid_reason"] is None
    assert row["rebound_apex_time"] > row["receiver_bounce_time"]
    assert row["rebound_apex_position"][0] < row["receiver_bounce_position"][0]
    times, positions = np.asarray(row["observation_times"]), np.asarray(row["observed_positions"])
    np.testing.assert_allclose(np.diff(times), 0.02, atol=1e-12)
    np.testing.assert_allclose(positions[0], launch.position)
    assert positions.shape == (len(times), 3)
    assert times[-1] <= row["rebound_apex_time"] < times[-1] + 0.02


def test_invalid_feed_has_no_apex_training_label():
    cfg, air = load_pace_short_feed()
    launch = sample_ball_launch(
        np.random.default_rng(91), replace(cfg, vertical_speed_range=(-2.0, -2.0))
    )
    row = validate_direct_feeds(
        [launch],
        model_file=str(ASSETS_ROOT_PATH / "robots/panthera/scene.xml"),
        candidate_x=-1.53,
        air_drag=air,
        record_trajectory=True,
    )[0]
    assert not row["apex_label_valid"]
    assert row["apex_label_invalid_reason"] == "direct_feed_opponent_bounce"


def _trace(trajectory_id=0, offset=0.0):
    times = np.arange(8) * 0.02
    return {
        "trajectory_id": trajectory_id,
        "apex_label_valid": True,
        "observation_times": times.tolist(),
        "observed_positions": (np.arange(24).reshape(8, 3) + offset).tolist(),
        "rebound_apex_position": [-1.7, 0.4, 1.05],
        "rebound_apex_time": 0.3,
        "receiver_bounce_time": 0.1,
    }


def test_windows_are_causal_and_do_not_cross_serve_boundaries():
    first, second = _trace(3), _trace(7, offset=100)
    data = build_apex_windows([first, second])
    np.testing.assert_array_equal(data.serve_ids, [3] * 4 + [7] * 4)
    np.testing.assert_array_equal(data.positions[0], first["observed_positions"][:5])
    np.testing.assert_array_equal(data.positions[4], second["observed_positions"][:5])
    assert data.query_times[0] == pytest.approx(0.08)
    assert np.all(data.lead_times > 0)
    # A changed future observation cannot alter an earlier input window.
    first["observed_positions"][5:] = [[999, 999, 999]] * 3
    first["rebound_apex_position"] = [-2.0, -0.4, 1.2]
    changed = build_apex_windows([first])
    np.testing.assert_array_equal(changed.positions[0], data.positions[0])


def test_observation_noise_is_shared_across_overlapping_windows_and_not_labels():
    row = _trace()
    noisy = build_apex_windows([row], noise_std=0.005, noise_seed=72)
    np.testing.assert_array_equal(noisy.positions[0, 1:], noisy.positions[1, :-1])
    np.testing.assert_allclose(noisy.targets[0], row["rebound_apex_position"])
    assert not np.array_equal(noisy.positions[0], row["observed_positions"][:5])
    with pytest.raises(ValueError, match="Duplicate"):
        build_apex_windows([row, row])
    row["observation_times"][3] += 0.001
    with pytest.raises(ValueError, match="fixed sampling interval"):
        build_apex_windows([row])


def test_training_noise_refreshes_by_epoch_without_changing_labels_or_overlap():
    rows = [_trace(0), _trace(1, 100)]
    clean = build_apex_windows(rows)
    first = build_apex_windows(rows, noise_std=0.005, noise_seed=15, vary_noise_by_serve=True)
    repeat = build_apex_windows(rows, noise_std=0.005, noise_seed=15, vary_noise_by_serve=True)
    second = build_apex_windows(rows, noise_std=0.005, noise_seed=16, vary_noise_by_serve=True)
    np.testing.assert_array_equal(first.positions, repeat.positions)
    np.testing.assert_array_equal(first.positions[0, 1:], first.positions[1, :-1])
    np.testing.assert_array_equal(first.targets, clean.targets)
    np.testing.assert_array_equal(first.serve_ids, clean.serve_ids)
    np.testing.assert_array_equal(first.query_times, clean.query_times)
    assert not np.array_equal(first.positions, second.positions)


def test_noisy_training_selects_on_all_validation_windows_and_clean_normalisation(tmp_path):
    cfg = replace(load_apex_training_cfg(pilot=True), max_epochs=2, batch_size=4)
    rows = [_trace(0), _trace(1, 10)]
    train = build_apex_windows(rows)
    validation = build_apex_windows(
        [_trace(2, 50)], noise_std=cfg.validation_noise_std, noise_seed=cfg.validation_noise_seed
    )
    model, summary = fit_apex_model(train, validation, cfg, tmp_path, training_records=rows)
    torch.testing.assert_close(
        model.input_mean, torch.from_numpy(train.positions).flatten(1).mean(0)
    )
    score = evaluate_apex_model(model, validation, cfg)[0]["all"]["rmse_3d_m"]
    assert summary["best_validation_rmse_3d_m"] == pytest.approx(score)
    assert summary["training_noise_max_std_m"] == 0.005
    with pytest.raises(ValueError, match="both training and validation"):
        fit_apex_model(train, train, cfg, tmp_path, training_records=rows)


def test_checkpoint_loads_model_dimensions_and_normalisation(tmp_path):
    from unilab.tasks.manipulation.table_tennis.apex_predictor import load_apex_model

    model = BallApexMLP(hidden_sizes=(128, 128))
    batch = torch.from_numpy(build_apex_windows([_trace()]).positions)
    model.fit_normalisation(batch, torch.zeros(len(batch), 3))
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {"history_len": 5, "hidden_sizes": [128, 128]},
        },
        checkpoint,
    )
    reloaded = load_apex_model(checkpoint)
    assert reloaded.hidden_sizes == (128, 128)
    torch.testing.assert_close(model(batch), reloaded(batch), rtol=0, atol=0)


def test_validation_preserves_normalisation_and_rejects_wrong_input_shape():
    cfg = load_apex_training_cfg(pilot=True)
    train, validation = build_apex_windows([_trace()]), build_apex_windows([_trace(1, 100)])
    model = BallApexMLP()
    model.fit_normalisation(torch.from_numpy(train.positions), torch.from_numpy(train.targets))
    expected_mean = model.input_mean.clone()
    evaluate_apex_model(model, validation, cfg)
    torch.testing.assert_close(model.input_mean, expected_mean)
    with pytest.raises(ValueError, match="Input must"):
        model(torch.zeros(1, 15))


def test_error_means_weight_whole_serves_equally():
    windows = ApexWindows(
        positions=np.zeros((4, 5, 3), dtype=np.float32),
        targets=np.zeros((4, 3), dtype=np.float32),
        serve_ids=np.array([0, 1, 1, 1]),
        query_times=np.zeros(4),
        lead_times=np.ones(4),
        before_bounce=np.ones(4, dtype=bool),
    )
    predictions = np.array([[1, 0, 0], [3, 0, 0], [3, 0, 0], [3, 0, 0]])
    metrics = prediction_metrics(predictions, windows, np.ones(4, dtype=bool), 2.0)
    assert metrics["mean_3d_error_m"] == pytest.approx(2.0)
    assert metrics["rmse_3d_m"] == pytest.approx(np.sqrt(5))
    assert metrics["within_tolerance_rate"] == pytest.approx(0.5)


def test_saved_dataset_rejects_cross_split_initial_state_leakage(tmp_path):
    cfg = replace(load_apex_training_cfg(), train_serves=1, validation_serves=1, test_serves=1)
    rows = []
    manifest = {"splits": {}}
    for split, count, seed in (
        ("train", 1, cfg.train_seed),
        ("validation", 1, cfg.validation_seed),
        ("test", 1, cfg.test_seed),
        ("corners", 16, cfg.test_seed + 1),
    ):
        ids = []
        for _ in range(count):
            identifier = len(rows)
            row = _trace(identifier)
            row.update(split=split, seed=seed, position=[identifier, 0, 1], velocity=[-5, 0, 1])
            rows.append(row)
            ids.append(identifier)
        manifest["splits"][split] = {"trajectory_ids": ids}

    def save():
        data = tmp_path / "trajectories.jsonl.gz"
        with gzip.open(data, "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        manifest["trajectory_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
        (tmp_path / "dataset_manifest.json").write_text(json.dumps(manifest))

    save()
    groups, _ = load_apex_records(tmp_path, cfg)
    assert len(groups["corners"]) == 16
    rows[1]["position"] = rows[0]["position"]
    save()
    with pytest.raises(ValueError, match="across data splits"):
        load_apex_records(tmp_path, cfg)


def test_apex_label_converges_when_physics_step_is_halved(tmp_path):
    import mujoco

    cfg, air = load_pace_short_feed()
    launch = sample_ball_launch(np.random.default_rng(83), cfg)
    scene = ASSETS_ROOT_PATH / "robots/panthera/scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.opt.timestep /= 2
    finer_scene = tmp_path / "scene_finer.xml"
    mujoco.mj_saveLastXML(str(finer_scene), model)
    # The compiled scene keeps mesh references relative to the original asset directory.
    text = finer_scene.read_text().replace('meshdir="', f'meshdir="{scene.parent}/')
    finer_scene.write_text(text)
    rows = [
        validate_direct_feeds(
            [launch],
            model_file=str(path),
            candidate_x=-1.53,
            air_drag=air,
            record_trajectory=True,
        )[0]
        for path in (scene, finer_scene)
    ]
    assert all(row["apex_label_valid"] for row in rows)
    assert (
        np.linalg.norm(
            np.asarray(rows[0]["rebound_apex_position"]) - rows[1]["rebound_apex_position"]
        )
        < 0.01
    )
