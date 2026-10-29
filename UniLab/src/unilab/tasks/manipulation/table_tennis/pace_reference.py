"""Cached robot-free incoming reference through the public SimBackend contract.

This is a no-robot counterfactual from the committed launch, not an observation
or a label already measured in the training world. One shadow world is reused
sequentially, so reset prediction cost grows linearly with the selected batch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from unisim.backend.base import BackendSensorView, PreStepControlOutput, SimBackend

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base.backend_factory import create_backend
from unilab.base.scene import SceneCfg
from unilab.tasks.manipulation.table_tennis.ball_aerodynamics import BallAerodynamicsCfg
from unilab.tasks.manipulation.table_tennis.ball_launcher import load_pace_short_feed


@dataclass(frozen=True)
class IncomingReferenceBatch:
    """Times are seconds since launch; invalid numeric slots are finite zeros.

    ``bounce_position`` is the integrated ball centre when the first own-table
    solved contact is reported. The offline diagnostic instead re-runs forward
    contact detection after integration, and can report the bounce one step
    earlier. Contact-patch geometry decides validity here.
    Always consult ``valid`` before consuming any numeric field.
    """

    apex_position: np.ndarray
    apex_time: np.ndarray
    bounce_position: np.ndarray
    bounce_time: np.ndarray
    valid: np.ndarray
    reason: tuple[str | None, ...]


class PaceIncomingReference:
    """Own one materialized shadow SimBackend; never step the training backend.

    The scene has fixed calibrated physics and zero initial spin. Future main
    scene physical randomization needs explicit synchronization before this
    reference can claim parity; its current API does not provide that bridge.
    """

    def __init__(
        self,
        *,
        physics_dt: float = 0.00025,
        max_seconds: float = 1.8,
        air_drag: BallAerodynamicsCfg | None = None,
    ) -> None:
        if not np.isclose(physics_dt, 0.00025, rtol=0, atol=1e-12):
            raise ValueError("Reference must retain the calibrated 4 kHz physics step")
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be finite and positive")
        self.physics_dt = float(physics_dt)
        self.max_steps = int(np.ceil(max_seconds / physics_dt))
        self.air_drag = load_pace_short_feed()[1] if air_drag is None else air_drag
        self.backend: SimBackend | None = None
        self._table: BackendSensorView | None = None
        self._illegal: BackendSensorView | None = None
        scene = SceneCfg(
            model_file=str(ASSETS_ROOT_PATH / "robots/panthera/pace_reference_scene.xml")
        )
        backend = create_backend(
            "mujoco",
            scene,
            1,
            physics_dt,
            body_state_required=True,
            base_name="ball",
            tracked_body_names=["ball"],
        )
        self.backend = backend
        try:
            backend.materialize()
            self._root = backend.get_root_state_layout("ball")
            self._body_ids = backend.get_body_ids(["ball"])
            self._radius = float(backend.get_geom_size("ball_geom")[0])
            self._table = backend.bind_sensor_data(["reference_table"])
            self._illegal = backend.bind_sensor_data(["reference_net", "reference_floor"])
            state = backend.get_state(("qpos", "qvel", "ctrl"))
            self._qpos = state["qpos"].copy()
            self._qvel = state["qvel"].copy()
            self._control = state["ctrl"].copy()
            backend.set_pre_step_control(self._apply_drag)
            backend.set_post_step_observer(self._observe_physics)
        except BaseException:
            self.close()
            raise

    def _apply_drag(self, backend: SimBackend, control: np.ndarray) -> PreStepControlOutput:
        return PreStepControlOutput(
            ctrl=control,
            body_ids=self._body_ids,
            force=self.air_drag.force(
                backend.get_body_lin_vel_w(self._body_ids), radius=self._radius
            ),
        )

    def close(self) -> None:
        """Detach callbacks and release the sole backend and its scene artifacts."""
        backend, self.backend = self.backend, None
        if backend is not None:
            backend.set_pre_step_control(None)
            backend.set_post_step_observer(None)
            backend.cleanup_scene_assets()
        self._table = self._illegal = None  # Sensor readers can retain their backend.

    def predict(self, positions: np.ndarray, velocities: np.ndarray) -> IncomingReferenceBatch:
        """Predict first own bounce and subsequent free-flight apex from zero spin."""
        if self.backend is None:
            raise RuntimeError("Reference is closed")
        positions = np.asarray(positions, dtype=np.float64)
        velocities = np.asarray(velocities, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3 or velocities.shape != positions.shape:
            raise ValueError("positions and velocities must both have shape (N, 3)")
        if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
            raise ValueError("positions and velocities must be finite")
        count = len(positions)
        apex_position = np.zeros((count, 3), dtype=np.float64)
        apex_time = np.zeros(count, dtype=np.float64)
        bounce_position = np.zeros((count, 3), dtype=np.float64)
        bounce_time = np.zeros(count, dtype=np.float64)
        valid = np.zeros(count, dtype=np.bool_)
        reasons: list[str | None] = []
        for index, (position, velocity) in enumerate(zip(positions, velocities, strict=True)):
            self._qpos[0, list(self._root.qpos_indices)] = (*position, 1.0, 0.0, 0.0, 0.0)
            self._qvel.fill(0)
            self._qvel[0, list(self._root.qvel_indices[:3])] = velocity
            self.backend.set_state(np.array([0], dtype=np.int32), self._qpos, self._qvel)
            self._steps = 0
            self._done = False
            self._reason: str | None = None
            self._bounce_position: np.ndarray | None = None
            self._bounce_time = 0.0
            self._apex_position: np.ndarray | None = None
            self._apex_time = 0.0
            self._free_ascent = False
            self._table_contact = False
            self._previous_position = position.copy()
            self._previous_velocity = velocity.copy()
            while not self._done and self._steps < self.max_steps:
                # Chunk dispatch retains one callback per physical substep.
                self.backend.step(self._control, nsteps=min(80, self.max_steps - self._steps))
            if self._apex_position is not None:
                assert self._bounce_position is not None
                valid[index] = True
                apex_position[index] = self._apex_position
                apex_time[index] = self._apex_time
                bounce_position[index] = self._bounce_position
                bounce_time[index] = self._bounce_time
            elif self._reason is None:
                self._reason = (
                    "no_own_bounce" if self._bounce_position is None else "no_complete_rebound_apex"
                )
            reasons.append(self._reason)
        return IncomingReferenceBatch(
            apex_position,
            apex_time,
            bounce_position,
            bounce_time,
            valid,
            tuple(reasons),
        )

    def _observe_physics(self, backend: SimBackend) -> None:
        if self._done:
            return
        self._steps += 1
        position = backend.get_body_pos_w(self._body_ids)[0, 0].copy()
        velocity = backend.get_body_lin_vel_w(self._body_ids)[0, 0].copy()
        now = self._steps * self.physics_dt
        assert self._illegal is not None and self._table is not None
        illegal = self._illegal.read()[0]
        if np.any(illegal > 0):
            self._reason = "incoming_net_contact" if illegal[0] > 0 else "floor_contact"
            self._done = True
            return
        patch = self._table.read().reshape(4, 7)
        found = patch[:, 0] > 0
        has_table = bool(np.any(found))
        if has_table:
            points, normals = patch[found, 1:4], patch[found, 4:7]
            top = (
                (np.abs(normals[:, 2]) >= 0.9)
                & (np.abs(points[:, 2] - 0.76) <= 0.006)
                & (np.abs(points[:, 0]) <= 1.37)
                & (np.abs(points[:, 1]) <= 0.7625)
            )
            if not np.all(top):
                self._reason, self._done = "non_playing_surface_contact", True
                return
            if not self._table_contact:
                if self._bounce_position is not None:
                    self._reason, self._done = "second_table_bounce", True
                    return
                if np.any(points[:, 0] >= 0):
                    self._reason, self._done = "first_bounce_not_own_half", True
                    return
                self._bounce_position, self._bounce_time = position.copy(), now
        if self._bounce_position is not None:
            if not has_table and velocity[2] > 0:
                self._free_ascent = True
            if self._free_ascent and self._previous_velocity[2] > 0 >= velocity[2]:
                fraction = self._previous_velocity[2] / (self._previous_velocity[2] - velocity[2])
                self._apex_position = self._previous_position + fraction * (
                    position - self._previous_position
                )
                self._apex_time = now - self.physics_dt + fraction * self.physics_dt
                self._done = True
        self._previous_position, self._previous_velocity = position, velocity
        self._table_contact = has_table
