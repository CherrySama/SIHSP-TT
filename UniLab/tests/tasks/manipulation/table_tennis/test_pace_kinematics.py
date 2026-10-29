"""Encoder-only FK against independent backend poses and pose derivatives."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base.backend_factory import create_backend
from unilab.base.scene import SceneCfg
from unilab.tasks.manipulation.table_tennis.pace_feedback import JOINT_NAMES
from unilab.tasks.manipulation.table_tennis.pace_kinematics import PantheraPaddleKinematics


def _matrix(quaternion):
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(-1, 3, 3)


def test_fk_and_velocities_match_backend_without_live_state_changes(monkeypatch):
    pytest.importorskip("unisim.backend.mujoco.backend")
    scene = SceneCfg(model_file=str(ASSETS_ROOT_PATH / "robots/panthera/pace_forehand_scene.xml"))
    backend = create_backend(
        "mujoco",
        scene,
        1,
        0.00025,
        body_state_required=True,
        base_name="rail_carriage",
        tracked_body_names=["rail_carriage", "paddle_frame"],
    )
    try:
        backend.materialize()
        before = {
            key: value.copy() for key, value in backend.get_state(("qpos", "qvel", "ctrl")).items()
        }
        fk = PantheraPaddleKinematics()
        rng = np.random.default_rng(1809)
        q = rng.uniform(
            [-0.75, 1.07, -0.1, -0.1, -0.5, -0.5, 0.8],
            [0.75, 2.07, 0.8, 0.8, 0.5, 0.5, 1.8],
            (17, 7),
        )
        dq = rng.uniform(-2, 2, q.shape)
        old_q, old_dq = q.copy(), dq.copy()
        monkeypatch.setattr(ET, "parse", lambda *_: pytest.fail("online FK parsed asset metadata"))
        result = fk.features(q, dq)
        position, quat = backend.evaluate_body_poses(JOINT_NAMES, q, ["paddle_frame"])
        rotation = _matrix(quat[:, 0])
        np.testing.assert_allclose(result[:, :3], position[:, 0], atol=2e-7)
        np.testing.assert_allclose(result[:, 3:6], rotation[:, :, 2], atol=2e-7)
        h = 1e-4
        pp, qp = backend.evaluate_body_poses(JOINT_NAMES, q + h * dq, ["paddle_frame"])
        pm, qm = backend.evaluate_body_poses(JOINT_NAMES, q - h * dq, ["paddle_frame"])
        velocity = (pp[:, 0] - pm[:, 0]) / (2 * h)
        omega_matrix = ((_matrix(qp[:, 0]) - _matrix(qm[:, 0])) / (2 * h)) @ np.swapaxes(
            rotation, 1, 2
        )
        omega = omega_matrix[:, [2, 0, 1], [1, 2, 0]]
        np.testing.assert_allclose(result[:, 6:9], velocity, atol=4e-6)
        np.testing.assert_allclose(result[:, 9:12], omega, atol=4e-6)
        np.testing.assert_array_equal(fk.features(q, np.zeros_like(dq))[:, 6:], 0)
        np.testing.assert_array_equal(q, old_q)
        np.testing.assert_array_equal(dq, old_dq)
        after = backend.get_state(("qpos", "qvel", "ctrl"))
        for key in before:
            np.testing.assert_array_equal(after[key], before[key])
    finally:
        backend.cleanup_scene_assets()


@pytest.mark.parametrize(
    "q,dq",
    [
        (np.zeros((2, 6)), np.zeros((2, 6))),
        (np.zeros((2, 7)), np.zeros((1, 7))),
        (np.full((1, 7), np.nan), np.zeros((1, 7))),
    ],
)
def test_fk_rejects_malformed_encoder_feedback(q, dq):
    with pytest.raises(ValueError):
        PantheraPaddleKinematics().features(q, dq)


@pytest.mark.parametrize(
    "element,attribute,value",
    [
        ("body[@name='link2']", "quat", "0.7071 0 0 0.7071"),
        ("joint[@name='joint3']", "pos", "0.01 0 0"),
    ],
)
def test_fk_rejects_unsupported_asset_semantics(tmp_path: Path, element, attribute, value):
    tree = ET.parse(ASSETS_ROOT_PATH / "robots/panthera/panthera.xml")
    node = tree.find(f".//{element}")
    assert node is not None
    node.set(attribute, value)
    path = tmp_path / "modified.xml"
    tree.write(path)
    with pytest.raises(ValueError):
        PantheraPaddleKinematics(path)
