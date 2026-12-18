"""Fused 80-substep (20 ms) Warp/CUDA-Graph stepper for PantheraPaceReturn on mjwarp.

Eliminates the 20 per-millisecond host/device synchronization barriers per 50 Hz
control tick while preserving exact 4 kHz physics integration, 4 kHz rail PD +
TN24 torque-speed envelope + quadratic ball air drag, and 1 kHz contact/feedback
sampling fed into the unmodified ``ReturnEpisodeTracker``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import warp as wp

from unilab.tasks.manipulation.table_tennis.pace_actuators import PaceTN24Envelope
from unilab.tasks.manipulation.table_tennis.pace_feedback import (
    ACCELERATION_SCALES,
    JOINT_NAMES,
    ROBOT_CONTACT_BODIES,
)

if TYPE_CHECKING:
    from unilab.tasks.manipulation.table_tennis.pace_env import PaceReturnInterfaceEnv

_CONTACT_LABELS = ("table", "net", "floor", "handle", "post_pos", "post_neg")
_ROBOT_BODIES = ("rail_carriage", "base_link", "link1", "link2", "link3", "link4", "link5")
_OBSTACLES = (
    "table_leg_1",
    "table_leg_2",
    "table_leg_3",
    "table_leg_4",
    "rail_beam",
    "rail_support_pos",
    "rail_support_neg",
)

# Bit layout for contact_bits
_BIT_TABLE = 1
_BIT_NET = 2
_BIT_FLOOR = 4
_BIT_HANDLE = 8
_BIT_POST_POS = 16
_BIT_POST_NEG = 32
_BIT_NET_POST = 64
_BIT_ROBOT = 128
_BIT_OBSTACLE = 256
_BIT_PADDLE = 512

_BIT_TO_LABEL = (
    (_BIT_TABLE, "table"),
    (_BIT_NET, "net"),
    (_BIT_FLOOR, "floor"),
    (_BIT_HANDLE, "handle"),
    (_BIT_NET_POST, "net_post"),
    (_BIT_ROBOT, "robot"),
    (_BIT_OBSTACLE, "obstacle"),
    (_BIT_PADDLE, "paddle"),
)


@wp.kernel
def _fused_begin_step_kernel(
    step_input: wp.array2d(dtype=wp.float32),
    prev_vel_work: wp.array2d(dtype=wp.float32),
    any_contact_or: wp.array(dtype=wp.int32),
    power_delta: wp.array(dtype=wp.float32),
    accel_delta: wp.array(dtype=wp.float32),
    limit_delta: wp.array(dtype=wp.float32),
    forbidden_bits: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    for j in range(7):
        prev_vel_work[tid, j] = step_input[tid, 7 + j]
    any_contact_or[tid] = 0
    power_delta[tid] = 0.0
    accel_delta[tid] = 0.0
    limit_delta[tid] = 0.0
    forbidden_bits[tid] = 0


@wp.kernel
def _fused_pre_substep_kernel(
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    qfrc_gravcomp: wp.array2d(dtype=wp.float32),
    ctrl: wp.array2d(dtype=wp.float32),
    xfrc_applied: wp.array2d(dtype=wp.spatial_vectorf),
    step_input: wp.array2d(dtype=wp.float32),
    rail_qpos_id: int,
    rail_dof_id: int,
    rail_act_id: int,
    rail_kp: float,
    rail_kd: float,
    rail_f_low: float,
    rail_f_high: float,
    use_tn24: int,
    arm_qpos_ids: wp.array(dtype=wp.int32),
    arm_dof_ids: wp.array(dtype=wp.int32),
    arm_act_ids: wp.array(dtype=wp.int32),
    arm_kp: wp.array(dtype=wp.float32),
    arm_kd: wp.array(dtype=wp.float32),
    arm_eff_low: wp.array(dtype=wp.float32),
    arm_eff_high: wp.array(dtype=wp.float32),
    tn_knot_counts: wp.array(dtype=wp.int32),
    tn_speeds: wp.array2d(dtype=wp.float32),
    tn_torques: wp.array2d(dtype=wp.float32),
    ball_dof_adr: int,
    ball_body_id: int,
    drag_factor: float,
):
    tid = wp.tid()

    # 1. Rail position-PD force control
    rail_tgt = step_input[tid, 0]
    qr = qpos[tid, rail_qpos_id]
    vr = qvel[tid, rail_dof_id]
    fr = wp.clamp(rail_kp * (rail_tgt - qr) - rail_kd * vr, rail_f_low, rail_f_high)
    ctrl[tid, rail_act_id] = fr

    # 2. Six-axis arm position servo (with optional TN24 speed-torque envelope)
    for j in range(6):
        tgt = step_input[tid, 1 + j]
        act_id = arm_act_ids[j]
        if use_tn24 != 0:
            qj = qpos[tid, arm_qpos_ids[j]]
            vj = qvel[tid, arm_dof_ids[j]]
            gj = qfrc_gravcomp[tid, arm_dof_ids[j]]
            kpj = arm_kp[j]
            kdj = arm_kd[j]
            lo = arm_eff_low[j]
            hi = arm_eff_high[j]
            pd = wp.clamp(kpj * (tgt - qj) - kdj * vj, lo, hi)
            req = pd + gj
            n_knots = tn_knot_counts[j]
            if n_knots >= 2:
                s_min = tn_speeds[j, 0]
                s_max = tn_speeds[j, n_knots - 1]
                if vj >= s_min and vj <= s_max:
                    for k in range(n_knots - 1):
                        s0 = tn_speeds[j, k]
                        s1 = tn_speeds[j, k + 1]
                        if vj >= s0 and vj <= s1:
                            t0 = tn_torques[j, k]
                            t1 = tn_torques[j, k + 1]
                            alpha = (vj - s0) / wp.max(s1 - s0, 1.0e-8)
                            hi = wp.min(hi, t0 + alpha * (t1 - t0))
                            break
            applied = wp.clamp(req, lo, hi)
            ctrl[tid, act_id] = qj + (applied - gj + kdj * vj) / kpj
        else:
            ctrl[tid, act_id] = tgt

    # 3. Quadratic aerodynamic ball drag
    vx = qvel[tid, ball_dof_adr + 0]
    vy = qvel[tid, ball_dof_adr + 1]
    vz = qvel[tid, ball_dof_adr + 2]
    spd = wp.sqrt(vx * vx + vy * vy + vz * vz)
    c = drag_factor * spd
    xfrc_applied[tid, ball_body_id] = wp.spatial_vector(c * vx, c * vy, c * vz, 0.0, 0.0, 0.0)


@wp.kernel
def _fused_record_sample_kernel(
    sample_idx: int,
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    xpos: wp.array2d(dtype=wp.vec3f),
    xquat: wp.array2d(dtype=wp.quatf),
    sensordata: wp.array2d(dtype=wp.float32),
    ball_qpos_adr: int,
    ball_dof_adr: int,
    paddle_body_id: int,
    face_alignment: float,
    ball_plus_half_thick: float,
    inv_quality_width: float,
    contact_label_slots: wp.array(dtype=wp.int32),
    robot_contact_slots: wp.array(dtype=wp.int32),
    obstacle_contact_slots: wp.array(dtype=wp.int32),
    paddle_slot: int,
    table_patch_slot: int,
    joint_qpos_ids: wp.array(dtype=wp.int32),
    joint_dof_ids: wp.array(dtype=wp.int32),
    effort_slots: wp.array(dtype=wp.int32),
    total_force_slots: wp.array(dtype=wp.int32),
    ball_force_slots: wp.array(dtype=wp.int32),
    guide_slot: int,
    inv_observe_dt: float,
    inv_acc_scales: wp.array(dtype=wp.float32),
    soft_lower: wp.array(dtype=wp.float32),
    soft_upper: wp.array(dtype=wp.float32),
    inv_half_range: wp.array(dtype=wp.float32),
    prev_vel_work: wp.array2d(dtype=wp.float32),
    sample_bits: wp.array2d(dtype=wp.int32),
    sample_ball_pv: wp.array3d(dtype=wp.float32),
    sample_table_pos: wp.array3d(dtype=wp.float32),
    sample_quality: wp.array2d(dtype=wp.float32),
    any_contact_or: wp.array(dtype=wp.int32),
    power_delta: wp.array(dtype=wp.float32),
    accel_delta: wp.array(dtype=wp.float32),
    limit_delta: wp.array(dtype=wp.float32),
    forbidden_bits: wp.array(dtype=wp.int32),
    end_effort: wp.array2d(dtype=wp.float32),
):
    tid = wp.tid()

    # 1. Ball world position and linear velocity
    bx = qpos[tid, ball_qpos_adr + 0]
    by = qpos[tid, ball_qpos_adr + 1]
    bz = qpos[tid, ball_qpos_adr + 2]
    bvx = qvel[tid, ball_dof_adr + 0]
    bvy = qvel[tid, ball_dof_adr + 1]
    bvz = qvel[tid, ball_dof_adr + 2]
    sample_ball_pv[tid, sample_idx, 0] = bx
    sample_ball_pv[tid, sample_idx, 1] = by
    sample_ball_pv[tid, sample_idx, 2] = bz
    sample_ball_pv[tid, sample_idx, 3] = bvx
    sample_ball_pv[tid, sample_idx, 4] = bvy
    sample_ball_pv[tid, sample_idx, 5] = bvz

    # 2. Paddle world pose & +Z face normal (xquat order verified as w, x, y, z)
    ppos = xpos[tid, paddle_body_id]
    pq = xquat[tid, paddle_body_id]
    qw = pq[0]
    qx = pq[1]
    qy = pq[2]
    qz = pq[3]
    nx = 2.0 * (qx * qz + qw * qy)
    ny = 2.0 * (qy * qz - qw * qx)
    nz = 1.0 - 2.0 * (qx * qx + qy * qy)

    # 3. Contact classification bitmask (exact match to PaceReturnInterfaceEnv._observe_physics)
    bits = int(0)
    for c in range(6):
        if sensordata[tid, contact_label_slots[c]] > 0.0:
            bits = bits | (1 << c)
    if (bits & 48) != 0:
        bits = (bits & (~48)) | 64  # post_pos | post_neg -> net_post

    for r in range(7):
        if sensordata[tid, robot_contact_slots[r]] > 0.0:
            bits = bits | 128
            break
    for o in range(7):
        if sensordata[tid, obstacle_contact_slots[o]] > 0.0:
            bits = bits | 256
            break

    any_pad = int(0)
    all_aligned = int(1)
    for m in range(4):
        base = paddle_slot + 4 * m
        if sensordata[tid, base] > 0.0:
            any_pad = 1
            cnx = sensordata[tid, base + 1]
            cny = sensordata[tid, base + 2]
            cnz = sensordata[tid, base + 3]
            align = wp.abs(cnx * nx + cny * ny + cnz * nz)
            if align < face_alignment:
                all_aligned = 0
    if any_pad != 0:
        if all_aligned != 0:
            bits = bits | 512  # paddle
        else:
            bits = bits | 128  # rim -> robot

    tx = float(0.0)
    ty = float(0.0)
    tz = float(0.0)
    if (bits & 1) != 0:
        for m in range(4):
            tbase = table_patch_slot + 7 * m
            if sensordata[tid, tbase] > 0.0:
                tx = sensordata[tid, tbase + 1]
                ty = sensordata[tid, tbase + 2]
                tz = sensordata[tid, tbase + 3]
                tnz = sensordata[tid, tbase + 6]
                if wp.abs(tnz) < face_alignment:
                    bits = (bits & (~1)) | 256  # side/underside -> obstacle
                break
    sample_table_pos[tid, sample_idx, 0] = tx
    sample_table_pos[tid, sample_idx, 1] = ty
    sample_table_pos[tid, sample_idx, 2] = tz

    dx = bx - ppos[0]
    dy = by - ppos[1]
    dz = bz - ppos[2]
    dist = wp.sqrt(dx * dx + dy * dy + dz * dz)
    err = wp.max(dist - ball_plus_half_thick, 0.0)
    sample_quality[tid, sample_idx] = wp.clamp(1.0 - err * inv_quality_width, 0.0, 1.0)

    sample_bits[tid, sample_idx] = bits
    any_contact_or[tid] = any_contact_or[tid] | bits

    # 4. PaceRobotFeedback accumulation
    p_sq = float(0.0)
    a_sq = float(0.0)
    lim = float(0.0)
    for j in range(7):
        pos_j = qpos[tid, joint_qpos_ids[j]]
        vel_j = qvel[tid, joint_dof_ids[j]]
        eff_j = sensordata[tid, effort_slots[j]]
        acc_j = (vel_j - prev_vel_work[tid, j]) * inv_observe_dt
        prev_vel_work[tid, j] = vel_j
        end_effort[tid, j] = eff_j
        pw = eff_j * vel_j
        p_sq += pw * pw
        an = acc_j * inv_acc_scales[j]
        a_sq += an * an
        ex = wp.max(soft_lower[j] - pos_j, 0.0) + wp.max(pos_j - soft_upper[j], 0.0)
        lim += ex * inv_half_range[j]

    power_delta[tid] = power_delta[tid] + wp.sqrt(p_sq)
    accel_delta[tid] = accel_delta[tid] + a_sq
    limit_delta[tid] = limit_delta[tid] + lim

    fbits = forbidden_bits[tid]
    for b in range(9):
        ts = total_force_slots[b]
        bs = ball_force_slots[b]
        fx = sensordata[tid, ts + 0] - sensordata[tid, bs + 0]
        fy = sensordata[tid, ts + 1] - sensordata[tid, bs + 1]
        fz = sensordata[tid, ts + 2] - sensordata[tid, bs + 2]
        if b == 0:
            fx -= sensordata[tid, guide_slot + 0]
            fy -= sensordata[tid, guide_slot + 1]
            fz -= sensordata[tid, guide_slot + 2]
        if fx * fx + fy * fy + fz * fz > 1.0:
            fbits = fbits | (1 << b)
    forbidden_bits[tid] = fbits


@wp.kernel
def _fused_end_step_kernel(
    xfrc_applied: wp.array2d(dtype=wp.spatial_vectorf),
    ball_body_id: int,
):
    tid = wp.tid()
    xfrc_applied[tid, ball_body_id] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


class PaceMjwarpFusedStepper:
    """Captures all 80 4-kHz substeps of one 50 Hz control tick into a single CUDA Graph."""

    def __init__(self, env: PaceReturnInterfaceEnv) -> None:
        self.env = env
        backend: Any = env.physics_backend
        self.backend = backend
        self.mjw = backend._mujoco_warp
        self.device = backend._device_data.qpos.device
        self.num_envs = env.num_envs
        self.sim_substeps = int(env._cfg.sim_substeps)
        self.observe_substeps = int(env.pace_cfg.physics_observe_substeps)
        self.num_samples = self.sim_substeps // self.observe_substeps

        model = backend._cpu_model
        slots: dict[str, tuple[int, int]] = backend._sensor_slots

        # Joint & actuator indices
        rail_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rail_joint")
        self.rail_qpos_id = int(model.jnt_qposadr[rail_jnt])
        self.rail_dof_id = int(model.jnt_dofadr[rail_jnt])
        self.rail_act_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "rail_force"))

        rail_term = env.action_manager.get_term("rail")
        self.rail_kp = float(rail_term._kp)
        self.rail_kd = float(rail_term._kd)
        self.rail_f_low = float(rail_term._force_lower[0])
        self.rail_f_high = float(rail_term._force_upper[0])

        arm_jnts = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 7)]
        arm_acts = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"joint{i}_position")
            for i in range(1, 7)
        ]
        all_jnts = [rail_jnt, *arm_jnts]

        # Ball & paddle indices
        ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        self.ball_qpos_adr = int(model.jnt_qposadr[ball_jnt])
        self.ball_dof_adr = int(model.jnt_dofadr[ball_jnt])
        self.ball_body_id = int(env._ball_ids[0])
        self.paddle_body_id = int(env._paddle_ids[0])
        self.drag_factor = float(
            -0.5
            * env.air_drag.air_density
            * env.air_drag.drag_coefficient
            * (np.pi * env._ball_radius**2)
        )

        # TN24 motor envelope tables
        tn_env: PaceTN24Envelope | None = getattr(env, "_tn_envelope", None)
        self.use_tn24 = 1 if tn_env is not None else 0
        max_knots = max((len(s) for s, _ in tn_env.curves), default=2) if tn_env is not None else 2
        knot_counts_np = np.zeros(6, dtype=np.int32)
        speeds_np = np.zeros((6, max_knots), dtype=np.float32)
        torques_np = np.zeros((6, max_knots), dtype=np.float32)
        if tn_env is not None:
            for axis, (sp, tq) in enumerate(tn_env.curves):
                knot_counts_np[axis] = len(sp)
                speeds_np[axis, : len(sp)] = sp
                torques_np[axis, : len(tq)] = tq

        feedback = getattr(env, "robot_feedback", None)
        face_half_thick = float(getattr(env, "_face_half_thickness", 0.005))
        qual_width = float(getattr(getattr(env, "training_cfg", None), "contact_quality_width", 0.05))
        self.face_alignment = float(env.pace_cfg.paddle_face_alignment)
        self.ball_plus_half_thick = float(env._ball_radius + face_half_thick)
        self.inv_quality_width = float(1.0 / qual_width)
        observe_dt = float(env.physics_dt * self.observe_substeps)
        self.inv_observe_dt = float(1.0 / observe_dt)

        with wp.ScopedDevice(self.device):
            self.arm_qpos_ids = wp.array(model.jnt_qposadr[arm_jnts].astype(np.int32))
            self.arm_dof_ids = wp.array(model.jnt_dofadr[arm_jnts].astype(np.int32))
            self.arm_act_ids = wp.array(np.asarray(arm_acts, dtype=np.int32))
            self.arm_kp = wp.array(model.actuator_gainprm[arm_acts, 0].astype(np.float32))
            self.arm_kd = wp.array((-model.actuator_biasprm[arm_acts, 2]).astype(np.float32))
            self.arm_eff_low = wp.array(model.jnt_actfrcrange[arm_jnts, 0].astype(np.float32))
            self.arm_eff_high = wp.array(model.jnt_actfrcrange[arm_jnts, 1].astype(np.float32))
            self.tn_knot_counts = wp.array(knot_counts_np)
            self.tn_speeds = wp.array(speeds_np)
            self.tn_torques = wp.array(torques_np)

            self.contact_label_slots = wp.array(
                np.asarray([slots[f"return_{lbl}"][0] for lbl in _CONTACT_LABELS], dtype=np.int32)
            )
            self.robot_contact_slots = wp.array(
                np.asarray([slots[f"return_robot_{b}"][0] for b in _ROBOT_BODIES], dtype=np.int32)
            )
            self.obstacle_contact_slots = wp.array(
                np.asarray([slots[f"return_obstacle_{g}"][0] for g in _OBSTACLES], dtype=np.int32)
            )
            self.paddle_slot = int(slots["return_paddle"][0])
            self.table_patch_slot = int(slots["return_table_patch"][0])

            self.joint_qpos_ids = wp.array(model.jnt_qposadr[all_jnts].astype(np.int32))
            self.joint_dof_ids = wp.array(model.jnt_dofadr[all_jnts].astype(np.int32))
            self.effort_slots = wp.array(
                np.asarray([slots[f"pace_effort_{n}"][0] for n in JOINT_NAMES], dtype=np.int32)
            )
            self.total_force_slots = wp.array(
                np.asarray(
                    [slots[f"pace_total_{n}"][0] for n in ROBOT_CONTACT_BODIES], dtype=np.int32
                )
            )
            self.ball_force_slots = wp.array(
                np.asarray(
                    [slots[f"pace_ball_{n}"][0] for n in ROBOT_CONTACT_BODIES], dtype=np.int32
                )
            )
            self.guide_slot = int(slots["pace_guide"][0])

            if feedback is not None:
                soft_lo = feedback.soft_lower.astype(np.float32)
                soft_hi = feedback.soft_upper.astype(np.float32)
                inv_hr = (1.0 / feedback.half_range).astype(np.float32)
            else:
                soft_lo = np.full(7, -10.0, dtype=np.float32)
                soft_hi = np.full(7, 10.0, dtype=np.float32)
                inv_hr = np.ones(7, dtype=np.float32)
            self.inv_acc_scales = wp.array((1.0 / ACCELERATION_SCALES).astype(np.float32))
            self.soft_lower = wp.array(soft_lo)
            self.soft_upper = wp.array(soft_hi)
            self.inv_half_range = wp.array(inv_hr)

            # Working & output device buffers
            self.step_input_dev = wp.zeros((self.num_envs, 14), dtype=wp.float32)
            self.prev_vel_work = wp.zeros((self.num_envs, 7), dtype=wp.float32)
            self.sample_bits_dev = wp.zeros((self.num_envs, self.num_samples), dtype=wp.int32)
            self.sample_ball_pv_dev = wp.zeros(
                (self.num_envs, self.num_samples, 6), dtype=wp.float32
            )
            self.sample_table_pos_dev = wp.zeros(
                (self.num_envs, self.num_samples, 3), dtype=wp.float32
            )
            self.sample_quality_dev = wp.zeros((self.num_envs, self.num_samples), dtype=wp.float32)
            self.any_contact_or_dev = wp.zeros(self.num_envs, dtype=wp.int32)
            self.power_delta_dev = wp.zeros(self.num_envs, dtype=wp.float32)
            self.accel_delta_dev = wp.zeros(self.num_envs, dtype=wp.float32)
            self.limit_delta_dev = wp.zeros(self.num_envs, dtype=wp.float32)
            self.forbidden_bits_dev = wp.zeros(self.num_envs, dtype=wp.int32)
            self.end_effort_dev = wp.zeros((self.num_envs, 7), dtype=wp.float32)

        # Pinned CPU mirrors for single-sync download
        self.step_input_host = np.zeros((self.num_envs, 14), dtype=np.float32)
        self.sample_bits_host = wp.empty(
            (self.num_envs, self.num_samples), dtype=wp.int32, device="cpu", pinned=True
        )
        self.sample_ball_pv_host = wp.empty(
            (self.num_envs, self.num_samples, 6), dtype=wp.float32, device="cpu", pinned=True
        )
        self.sample_table_pos_host = wp.empty(
            (self.num_envs, self.num_samples, 3), dtype=wp.float32, device="cpu", pinned=True
        )
        self.sample_quality_host = wp.empty(
            (self.num_envs, self.num_samples), dtype=wp.float32, device="cpu", pinned=True
        )
        self.any_contact_or_host = wp.empty(
            self.num_envs, dtype=wp.int32, device="cpu", pinned=True
        )
        self.power_delta_host = wp.empty(
            self.num_envs, dtype=wp.float32, device="cpu", pinned=True
        )
        self.accel_delta_host = wp.empty(
            self.num_envs, dtype=wp.float32, device="cpu", pinned=True
        )
        self.limit_delta_host = wp.empty(
            self.num_envs, dtype=wp.float32, device="cpu", pinned=True
        )
        self.forbidden_bits_host = wp.empty(
            self.num_envs, dtype=wp.int32, device="cpu", pinned=True
        )
        self.end_effort_host = wp.empty(
            (self.num_envs, 7), dtype=wp.float32, device="cpu", pinned=True
        )

        self._bits_np = self.sample_bits_host.numpy()
        self._ball_pv_np = self.sample_ball_pv_host.numpy()
        self._table_pos_np = self.sample_table_pos_host.numpy()
        self._quality_np = self.sample_quality_host.numpy()
        self._any_or_np = self.any_contact_or_host.numpy()
        self._power_np = self.power_delta_host.numpy()
        self._accel_np = self.accel_delta_host.numpy()
        self._limit_np = self.limit_delta_host.numpy()
        self._fbits_np = self.forbidden_bits_host.numpy()
        self._effort_np = self.end_effort_host.numpy()

        self._graph: Any = None
        self._capture_graph()

    def _emit_full_sequence(self) -> None:
        d = self.backend._device_data
        m = self.backend._device_model
        wp.launch(
            _fused_begin_step_kernel,
            dim=self.num_envs,
            inputs=[
                self.step_input_dev,
                self.prev_vel_work,
                self.any_contact_or_dev,
                self.power_delta_dev,
                self.accel_delta_dev,
                self.limit_delta_dev,
                self.forbidden_bits_dev,
            ],
            device=self.device,
        )
        for s in range(self.num_samples):
            for _ in range(self.observe_substeps):
                wp.launch(
                    _fused_pre_substep_kernel,
                    dim=self.num_envs,
                    inputs=[
                        d.qpos,
                        d.qvel,
                        d.qfrc_gravcomp,
                        d.ctrl,
                        d.xfrc_applied,
                        self.step_input_dev,
                        self.rail_qpos_id,
                        self.rail_dof_id,
                        self.rail_act_id,
                        self.rail_kp,
                        self.rail_kd,
                        self.rail_f_low,
                        self.rail_f_high,
                        self.use_tn24,
                        self.arm_qpos_ids,
                        self.arm_dof_ids,
                        self.arm_act_ids,
                        self.arm_kp,
                        self.arm_kd,
                        self.arm_eff_low,
                        self.arm_eff_high,
                        self.tn_knot_counts,
                        self.tn_speeds,
                        self.tn_torques,
                        self.ball_dof_adr,
                        self.ball_body_id,
                        self.drag_factor,
                    ],
                    device=self.device,
                )
                self.mjw.step(m, d)
            wp.launch(
                _fused_record_sample_kernel,
                dim=self.num_envs,
                inputs=[
                    int(s),
                    d.qpos,
                    d.qvel,
                    d.xpos,
                    d.xquat,
                    d.sensordata,
                    self.ball_qpos_adr,
                    self.ball_dof_adr,
                    self.paddle_body_id,
                    self.face_alignment,
                    self.ball_plus_half_thick,
                    self.inv_quality_width,
                    self.contact_label_slots,
                    self.robot_contact_slots,
                    self.obstacle_contact_slots,
                    self.paddle_slot,
                    self.table_patch_slot,
                    self.joint_qpos_ids,
                    self.joint_dof_ids,
                    self.effort_slots,
                    self.total_force_slots,
                    self.ball_force_slots,
                    self.guide_slot,
                    self.inv_observe_dt,
                    self.inv_acc_scales,
                    self.soft_lower,
                    self.soft_upper,
                    self.inv_half_range,
                    self.prev_vel_work,
                    self.sample_bits_dev,
                    self.sample_ball_pv_dev,
                    self.sample_table_pos_dev,
                    self.sample_quality_dev,
                    self.any_contact_or_dev,
                    self.power_delta_dev,
                    self.accel_delta_dev,
                    self.limit_delta_dev,
                    self.forbidden_bits_dev,
                    self.end_effort_dev,
                ],
                device=self.device,
            )
        wp.launch(
            _fused_end_step_kernel,
            dim=self.num_envs,
            inputs=[d.xfrc_applied, self.ball_body_id],
            device=self.device,
        )
        # Refresh tracked frame sensors inside the same graph so observations need zero extra sync!
        if self.backend._tracked_body_names:
            self.mjw.kinematics(m, d)
            self.mjw.com_pos(m, d)
            self.mjw.com_vel(m, d)
            self.mjw.sensor_pos(m, d)
            self.mjw.sensor_vel(m, d)

    def _capture_graph(self) -> None:
        # Warm-compile custom kernels once on a snapshot of current state, then restore state.
        saved = {k: v.copy() for k, v in self.backend.get_state(("qpos", "qvel")).items()}
        with wp.ScopedDevice(self.device):
            self._emit_full_sequence()
            wp.synchronize_device(self.device)
        self.backend.set_state(
            np.arange(self.num_envs, dtype=np.int32),
            qpos=saved["qpos"],
            qvel=saved["qvel"],
        )
        if getattr(self.backend, "_cuda_graph_enabled", False):
            with wp.ScopedDevice(self.device):
                with wp.ScopedCapture(device=self.device) as cap:
                    self._emit_full_sequence()
            self._graph = cap.graph

    def step(self) -> dict[str, Any]:
        env: Any = self.env
        rail_tgt = env.action_manager.get_term("rail").target[:, 0]
        arm_tgt = env.action_manager.get_term("arm").target
        feedback = getattr(env, "robot_feedback", None)

        self.step_input_host[:, 0] = rail_tgt
        self.step_input_host[:, 1:7] = arm_tgt
        if feedback is not None:
            self.step_input_host[:, 7:14] = feedback.previous_velocity
        else:
            self.step_input_host[:, 7:14] = 0.0

        with wp.ScopedDevice(self.device):
            self.step_input_dev.assign(self.step_input_host)
            if self._graph is not None:
                wp.capture_launch(self._graph)
            else:
                self._emit_full_sequence()

            # Single batched async D2H copy + ONE device synchronize for the whole 20 ms tick!
            d = self.backend._device_data
            wp.copy(self.backend._qpos_cache_storage, d.qpos)
            wp.copy(self.backend._qvel_cache_storage, d.qvel)
            wp.copy(self.backend._sensor_cache_storage, d.sensordata)
            wp.copy(self.any_contact_or_host, self.any_contact_or_dev)
            wp.copy(self.sample_bits_host, self.sample_bits_dev)
            wp.copy(self.sample_ball_pv_host, self.sample_ball_pv_dev)
            wp.copy(self.sample_table_pos_host, self.sample_table_pos_dev)
            wp.copy(self.sample_quality_host, self.sample_quality_dev)
            if feedback is not None:
                wp.copy(self.power_delta_host, self.power_delta_dev)
                wp.copy(self.accel_delta_host, self.accel_delta_dev)
                wp.copy(self.limit_delta_host, self.limit_delta_dev)
                wp.copy(self.forbidden_bits_host, self.forbidden_bits_dev)
                wp.copy(self.end_effort_host, self.end_effort_dev)
            wp.synchronize_device(self.device)

        self.backend._time_cache += np.float32(self.sim_substeps * self.backend._sim_dt)
        self.backend._tracked_body_state_dirty = False
        env._sim_step_counter += self.sim_substeps

        self._consume_samples()
        return {}

    def _consume_samples(self) -> None:
        env: Any = self.env
        active = env._tracking_active

        # 1. Update PaceRobotFeedback in pure vectorized NumPy (zero substep loops!)
        feedback = getattr(env, "robot_feedback", None)
        if feedback is not None:
            act_ids = np.flatnonzero(active)
            if len(act_ids):
                feedback.effort[act_ids] = self._effort_np[act_ids]
                feedback.previous_velocity[act_ids] = env.scene["robot"].data.joint_vel[act_ids]
                feedback.sample_count[act_ids] += self.num_samples
                feedback.power_sum[act_ids] += self._power_np[act_ids]
                feedback.acceleration_sum[act_ids] += self._accel_np[act_ids]
                feedback.limit_sum[act_ids] += self._limit_np[act_ids]
                fbits = self._fbits_np[act_ids]
                nonzero_f = np.flatnonzero(fbits != 0)
                if len(nonzero_f):
                    f_envs = act_ids[nonzero_f]
                    f_vals = fbits[nonzero_f][:, None]
                    body_shifts = np.arange(len(ROBOT_CONTACT_BODIES), dtype=np.int32)[None, :]
                    seen = ((f_vals >> body_shifts) & 1) != 0
                    feedback.contact_seen[f_envs] |= seen
                    unsafe = np.any(seen, axis=1)
                    feedback.new_safety_failure[f_envs] |= unsafe & ~feedback.safety_latched[f_envs]
                    feedback.safety_latched[f_envs] |= unsafe

        # 2. Fast-path skip for envs with zero contacts and no active post-hit crossing check
        needs_tracker = active & (
            (self._any_or_np != 0) | env._prev_has_contact | env._tracker_needs_flight_tick
        )
        env.physics_substeps[active & ~needs_tracker] += self.sim_substeps

        check_envs = np.flatnonzero(needs_tracker)
        has_training = hasattr(env, "contact_quality")
        newly_released: list[int] = []
        for idx in check_envs:
            i = int(idx)
            tracker = env.return_trackers[i]
            base_sub = int(env.physics_substeps[i])
            bits_row = self._bits_np[i]
            pv_row = self._ball_pv_np[i]
            tpos_row = self._table_pos_np[i]
            qual_row = self._quality_np[i]
            for s in range(self.num_samples):
                sub_now = base_sub + (s + 1) * self.observe_substeps
                b = int(bits_row[s])
                if b == 0 and not env._prev_has_contact[i] and not (
                    tracker.hit_time is not None
                    and tracker.net_crossing_time is None
                    and not tracker.done
                ):
                    continue
                labels = {name for mask, name in _BIT_TO_LABEL if (b & mask) != 0}
                t_patch = tpos_row[s] if (b & _BIT_TABLE) != 0 else None
                now = sub_now * env.physics_dt
                env._previous_contacts[i] = labels.copy()
                env._prev_has_contact[i] = bool(labels)
                events = tracker.observe(
                    now,
                    pv_row[s, :3],
                    pv_row[s, 3:6],
                    labels,
                    table_contact_position=t_patch,
                )
                if events:
                    env.step_return_events[i].extend(events)
                if (
                    has_training
                    and (b & _BIT_PADDLE) != 0
                    and tracker.hit_time is not None
                    and tracker.outgoing_state is None
                    and not tracker.done
                ):
                    if qual_row[s] > env.contact_quality[i]:
                        env.contact_quality[i] = float(qual_row[s])
            env.physics_substeps[i] = base_sub + self.sim_substeps
            env._tracker_needs_flight_tick[i] = (
                tracker.hit_time is not None
                and tracker.net_crossing_time is None
                and not tracker.done
            )
            if has_training and tracker.outgoing_state is not None and not env._flight_computed[i]:
                newly_released.append(i)

        if newly_released:
            from unilab.tasks.manipulation.table_tennis.pace_flight import predict_return_flight

            outgoing = [env.return_trackers[i].outgoing_state for i in newly_released]
            res = predict_return_flight(
                np.asarray([ev.position for ev in outgoing if ev is not None]),
                np.asarray([ev.velocity for ev in outgoing if ev is not None]),
                env.flight_cfg,
            )
            env.predicted_landing_position[newly_released] = res.landing_position
            env.predicted_net_position[newly_released] = res.net_position
            env.predicted_landing_valid[newly_released] = res.landing_valid
            env.predicted_net_valid[newly_released] = res.net_valid
            env._flight_computed[newly_released] = True
            for row, i in enumerate(newly_released):
                env.prediction_reasons[i].update(
                    landing=res.landing_invalid_reason[row], net=res.net_invalid_reason[row]
                )

        # 3. ContinuousFeedEnv / ContinuousRallyEnv post-step ball recording & rebound checks
        if hasattr(env, "record_ball"):
            for i, tracker in enumerate(env.return_trackers):
                if tracker.done and not env.ball_recorded[i]:
                    env.record_ball(i)
        if hasattr(env, "pending_feed"):
            now_all = env.physics_substeps * env.physics_dt
            serve_limit = (env._cfg.serve_horizon_s or 2.0) + 0.5
            succeeded = [
                i
                for i, tracker in enumerate(env.return_trackers)
                if tracker.success and not env.pending_feed[i]
            ]
            over_limit = np.flatnonzero(~env.serve_timeout & (now_all >= serve_limit))
            timed_out = [int(i) for i in over_limit if not env.return_trackers[int(i)].done]
            if succeeded or timed_out:
                positions = env.scene["ball"].data.root_link_pos_w
                origins = env.scene.env_origins
                for i in succeeded:
                    now = float(now_all[i])
                    tracker = env.return_trackers[i]
                    if env._opponent_bounce_time[i] < 0.0:
                        bounce_ts = next(
                            (e.timestamp for e in reversed(tracker.events) if e.kind == "success"),
                            now,
                        )
                        env._opponent_bounce_time[i] = float(bounce_ts)
                    if len(env.ball_records[i]) >= env.ball_limit:
                        if not env._completion_awarded[i]:
                            env.step_rally_completed[i] = True
                            env._completion_awarded[i] = True
                        continue
                    pos = positions[i] - origins[i]
                    rebounded = pos[2] >= tracker.table_z + tracker.ball_radius + 0.02
                    reached_strike_zone = rebounded and (
                        pos[0] >= env.opponent_strike_x or abs(pos[1]) >= tracker.table_half_width
                    )
                    dwell_reached = (
                        now - env._opponent_bounce_time[i]
                    ) >= env.post_bounce_dwell_cap_s
                    if reached_strike_zone or dwell_reached:
                        env.pending_feed[i] = True
                if timed_out:
                    velocities = env.scene["ball"].data.root_link_lin_vel_w
                    for i in timed_out:
                        now = float(now_all[i])
                        env.serve_timeout[i] = True
                        pos = tuple(float(v) for v in (positions[i] - origins[i]))
                        vel = tuple(float(v) for v in velocities[i])
                        tracker = env.return_trackers[i]
                        tracker._fail("serve_timeout", now, pos, vel)
                        env.step_return_events[i].append(tracker.events[-1])
                        env.record_ball(i, deadline=True)
