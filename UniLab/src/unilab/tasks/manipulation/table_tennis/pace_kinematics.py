"""Encoder-derived paddle features, without simulator state or ball truth.

Compile the current Panthera scalar chain once from its robot asset. Online
evaluation uses only q/dq and cached rigid offsets/axes. This is forward
kinematics, never an inverse-kinematics controller or a reference trajectory.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.manipulation.table_tennis.pace_feedback import JOINT_NAMES


@dataclass(frozen=True)
class _Link:
    offset: np.ndarray
    index: int | None
    axis: np.ndarray
    slide: bool


class PantheraPaddleKinematics:
    """Current asset's zero-anchor, zero-reference chain in the table frame.

    Unsupported body rotations/joint anchors fail closed instead of silently
    interpreting an updated asset incorrectly. Asset parsing is init-only.
    """

    def __init__(self, asset: Path | None = None):
        asset = ASSETS_ROOT_PATH / "robots/panthera/panthera.xml" if asset is None else asset
        root = ET.parse(asset).getroot()
        paths: list[list[ET.Element]] = []

        def find(parent: ET.Element, path: list[ET.Element]) -> None:
            for body in parent.findall("body"):
                current = [*path, body]
                if body.get("name") == "paddle_frame":
                    paths.append(current)
                find(body, current)

        world = root.find("worldbody")
        if world is None:
            raise ValueError("Panthera asset must contain a worldbody")
        find(world, [])
        if len(paths) != 1:
            raise ValueError("Panthera asset requires one paddle_frame chain")
        links, names = [], []
        for body in paths[0]:
            if any(key in body.attrib for key in ("euler", "axisangle", "xyaxes", "zaxis")):
                raise ValueError("Paddle FK requires identity body rotations")
            if not np.array_equal(
                np.fromstring(body.get("quat", "1 0 0 0"), sep=" "), [1, 0, 0, 0]
            ):
                raise ValueError("Paddle FK requires identity body rotations")
            offset = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError("Paddle FK requires finite body offsets")
            joints = body.findall("joint")
            if len(joints) > 1 or body.find("freejoint") is not None or body.get("mocap") == "true":
                raise ValueError("Paddle FK requires one scalar joint per moving body")
            index, axis, slide = None, np.zeros(3), False
            if joints:
                joint = joints[0]
                name = joint.get("name")
                if name not in JOINT_NAMES or name in names:
                    raise ValueError("Paddle FK requires the seven named Panthera joints")
                if float(joint.get("ref", "0")) != 0 or not np.array_equal(
                    np.fromstring(joint.get("pos", "0 0 0"), sep=" "), [0, 0, 0]
                ):
                    raise ValueError("Paddle FK requires zero joint anchors/references")
                kind = joint.get("type", "hinge")
                if kind not in ("hinge", "slide"):
                    raise ValueError("Paddle FK requires hinge/slide joints")
                axis = np.fromstring(joint.get("axis", "0 0 1"), sep=" ")
                if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
                    raise ValueError("Paddle FK requires finite nonzero joint axes")
                axis = axis / np.linalg.norm(axis)
                index, slide = JOINT_NAMES.index(name), kind == "slide"
                names.append(name)
            links.append(_Link(offset, index, axis, slide))
        if tuple(names) != JOINT_NAMES:
            raise ValueError("Paddle FK chain joint order differs from the action/encoder order")
        self._links = tuple(links)

    def features(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Return position, +Z normal, linear velocity, angular velocity (12).

        q/dq order is rail_joint, joint1…joint6, with SI units. Velocity is
        the rigid-chain Jacobian times encoder velocity, not solved dynamics.
        """
        q, dq = np.asarray(q, dtype=np.float64), np.asarray(dq, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 7 or dq.shape != q.shape:
            raise ValueError("Paddle FK requires matching [num_envs, 7] q/dq")
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise ValueError("Paddle FK requires finite encoder feedback")
        rows = len(q)
        position = np.zeros((rows, 3))
        rotation = np.broadcast_to(np.eye(3), (rows, 3, 3)).copy()
        joints = []
        for link in self._links:
            position += np.einsum("nij,j->ni", rotation, link.offset)
            if link.index is None:
                continue
            world_axis = np.einsum("nij,j->ni", rotation, link.axis)
            joints.append((link.index, position.copy(), world_axis, link.slide))
            if link.slide:
                position += world_axis * q[:, link.index, None]
            else:
                x, y, z = link.axis
                cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                cosine = np.cos(q[:, link.index])[:, None, None]
                sine = np.sin(q[:, link.index])[:, None, None]
                local = (
                    cosine * np.eye(3)
                    + sine * cross
                    + (1 - cosine) * np.outer(link.axis, link.axis)
                )
                rotation = rotation @ local
        linear, angular = np.zeros_like(position), np.zeros_like(position)
        for index, origin, axis, slide in joints:
            speed = dq[:, index, None]
            linear += (axis if slide else np.cross(axis, position - origin)) * speed
            if not slide:
                angular += axis * speed
        return np.concatenate((position, rotation[:, :, 2], linear, angular), axis=1).astype(
            np.float32
        )
