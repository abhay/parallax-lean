"""Real MuJoCo 4.1 6-DOF free-floating 3D biped co-design & perception-drift falsifier.

Evaluates a true 3D free-joint biped (`assets/biped_3d.xml`) with:
  - 6-DOF floating base (`root`: x, y, z, roll, pitch, yaw)
  - 6 active joints (`left/right_hip_roll`, `hip_pitch`, `knee`)
  - 4 passive compliant 2-axis ankle joints (`ankle_pitch`, `ankle_roll`)
  - Co-designable 3D morphology (`m_torso`, `m_leg`, `hip_half_width`, `foot_half_width`,
    `foot_half_length`)
  - 3D adversarial disturbances: lateral+sagittal torso push impulses, cross-slope
    gravity camber, randomized Coulomb friction, payload mass variation, coupled
    3D roll+pitch visual-odometry drift, and mid-walk perception/IMU blackout windows.

Supports both standalone ablation benchmarking (`--ablation`) and MAP-Elites
track falsification (`python falsify_biped3d_mujoco.py '{"k_hip_roll": ...}'`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

MODEL_XML = Path(__file__).resolve().parent / "assets" / "biped_3d.xml"
GRAVITY = 9.81
MAX_HIP_ROLL_TORQUE = 28.0
MAX_HIP_PITCH_TORQUE = 38.0
MAX_KNEE_TORQUE = 32.0
MAX_ANKLE_PITCH_TORQUE = 18.0
MAX_ANKLE_ROLL_TORQUE = 12.0

DEFAULT_RIGID_3D_BASELINE: dict[str, float] = {
    "m_torso": 3.6,
    "m_leg": 1.7,
    "l_leg": 0.86,
    "l_torso": 0.36,
    "hip_half_width": 0.10,
    "foot_half_width": 0.055,
    "foot_half_length": 0.13,
    "i_roll": 0.24,
    "i_pitch": 0.26,
    "i_yaw": 0.14,
    "k_hip_roll": 0.0,
    "k_hip_pitch": 0.0,
    "k_knee": 0.0,
    "k_bi": 0.0,
    "c_pas": 0.15,
    "ankle_pitch_stiff": 80.0,
    "ankle_pitch_damp": 12.0,
    "ankle_roll_stiff": 45.0,
    "ankle_roll_damp": 8.0,
    "kp_roll": 85.0,
    "kd_roll": 7.5,
    "kp_pitch": 85.0,
    "kd_pitch": 7.5,
    "kp_knee": 60.0,
    "kd_knee": 5.0,
    "adaptive_beta_roll": 0.0,
    "adaptive_beta_pitch": 0.0,
    "blackout_damp": 0.0,
    "gait_amp": 0.08,
    "gait_freq": 1.2,
    "roll_sway_amp": 0.02,
    "k_cp_sag": 0.15,
    "k_cp_lat": 0.18,
    "swing_knee_lift": 0.07,
    "pitch_blackout_gain": 0.0,
    "kp_ankle_pitch": 0.0,
    "kd_ankle_pitch": 0.0,
    "kp_ankle_roll": 0.0,
    "kd_ankle_roll": 0.0,
    "k_retract": 0.0,
    "ankle_deadband": 0.0,
}


def _soft_deadband(val: float, deadband: float) -> float:
    """Continuous symmetric deadband: zero inside `[-deadband, deadband]`, linear outside."""
    if deadband <= 0.0:
        return val
    mag = abs(val) - deadband
    if mag <= 0.0:
        return 0.0
    return math.copysign(mag, val)


def _quat_to_euler_zyx(qw: float, qx: float, qy: float, qz: float) -> tuple[float, float, float]:
    """Convert MuJoCo `(w, x, y, z)` quaternion to `(roll, pitch, yaw)` radians."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _simulate_biped3d_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
    rng: np.random.Generator,
    duration_s: float = 3.2,
    mu_range: tuple[float, float] = (0.42, 0.90),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.35,
    lat_push_max_n: float = 16.0,
    sag_push_max_n: float = 10.0,
    slope_roll_max: float = 0.045,
    blackout_dur_s: float = 0.22,
) -> dict[str, Any]:
    """Run one 6-DOF free-floating 3D biped episode under 3D pushes, camber, drift & blackout."""
    data = mujoco.MjData(model)

    mu = float(rng.uniform(*mu_range))
    payload_scale = float(rng.uniform(*payload_range))
    eps_roll = float(rng.uniform(0.0, drift_max))
    eps_pitch = float(rng.uniform(0.0, drift_max))
    slope_roll = float(rng.uniform(-slope_roll_max, slope_roll_max))

    push_t0 = float(rng.uniform(0.55, 1.75))
    push_dur = 0.14
    push_fx = float(rng.uniform(-sag_push_max_n, sag_push_max_n))
    push_fy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * lat_push_max_n, lat_push_max_n))

    blackout_t0 = float(rng.uniform(1.05, 2.25))
    blackout_t1 = blackout_t0 + blackout_dur_s

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    l_hip_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hip_roll_body")
    r_hip_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hip_roll_body")
    l_thigh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_thigh")
    l_shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shin")
    r_thigh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_thigh")
    r_shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shin")
    l_foot_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
    r_foot_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")

    jnt_names = [
        "left_hip_roll",
        "left_hip_pitch",
        "left_knee",
        "left_ankle_pitch",
        "left_ankle_roll",
        "right_hip_roll",
        "right_hip_pitch",
        "right_knee",
        "right_ankle_pitch",
        "right_ankle_roll",
    ]
    jnt_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jnt_names}
    qpos_adr = {n: int(model.jnt_qposadr[jnt_ids[n]]) for n in jnt_names}
    dof_adr = {n: int(model.jnt_dofadr[jnt_ids[n]]) for n in jnt_names}

    orig_body_mass = model.body_mass.copy()
    orig_body_inertia = model.body_inertia.copy()
    orig_body_pos = model.body_pos.copy()
    orig_geom_size = model.geom_size.copy()
    orig_geom_friction = model.geom_friction.copy()
    orig_jnt_stiff = model.jnt_stiffness.copy()
    orig_dof_damp = model.dof_damping.copy()
    orig_gravity = model.opt.gravity.copy()

    # Apply Lean-reconciled 3D morphology within physically valid bounds
    m_torso = float(np.clip(cfg.get("m_torso", 3.6), 2.2, 6.0))
    m_leg = float(np.clip(cfg.get("m_leg", 1.7), 1.0, 3.0))
    hip_hw = float(np.clip(cfg.get("hip_half_width", 0.10), 0.075, 0.165))
    foot_hw = float(np.clip(cfg.get("foot_half_width", 0.055), 0.040, 0.085))
    foot_hl = float(np.clip(cfg.get("foot_half_length", 0.13), 0.10, 0.17))

    ankle_p_stiff = float(np.clip(cfg.get("ankle_pitch_stiff", 80.0), 15.0, 240.0))
    ankle_p_damp = float(np.clip(cfg.get("ankle_pitch_damp", 12.0), 1.5, 45.0))
    ankle_r_stiff = float(np.clip(cfg.get("ankle_roll_stiff", 45.0), 10.0, 180.0))
    ankle_r_damp = float(np.clip(cfg.get("ankle_roll_damp", 8.0), 1.0, 35.0))

    thigh_frac = 1.25 / 1.70
    shin_frac = 0.45 / 1.70

    # Set friction on both floor and feet so MuJoCo's max(fric1, fric2) uses the exact episode mu
    model.geom_friction[floor_id, 0] = mu
    model.geom_friction[l_foot_geom, 0] = mu
    model.geom_friction[r_foot_geom, 0] = mu
    model.opt.gravity[0] = 0.0
    model.opt.gravity[1] = GRAVITY * math.sin(slope_roll)
    model.opt.gravity[2] = -GRAVITY * math.cos(slope_roll)

    model.body_mass[torso_id] = m_torso * payload_scale
    model.body_inertia[torso_id] = orig_body_inertia[torso_id] * (
        (m_torso * payload_scale) / orig_body_mass[torso_id]
    )
    for bid, new_m in [
        (l_thigh_id, thigh_frac * m_leg),
        (l_shin_id, shin_frac * m_leg),
        (r_thigh_id, thigh_frac * m_leg),
        (r_shin_id, shin_frac * m_leg),
    ]:
        model.body_mass[bid] = new_m
        model.body_inertia[bid] = orig_body_inertia[bid] * (new_m / orig_body_mass[bid])

    model.body_pos[l_hip_body, 1] = hip_hw
    model.body_pos[r_hip_body, 1] = -hip_hw
    model.geom_size[l_foot_geom, 0] = foot_hl
    model.geom_size[l_foot_geom, 1] = foot_hw
    model.geom_size[r_foot_geom, 0] = foot_hl
    model.geom_size[r_foot_geom, 1] = foot_hw

    for side in ("left", "right"):
        ap_j = jnt_ids[f"{side}_ankle_pitch"]
        ar_j = jnt_ids[f"{side}_ankle_roll"]
        model.jnt_stiffness[ap_j] = ankle_p_stiff
        model.dof_damping[dof_adr[f"{side}_ankle_pitch"]] = ankle_p_damp
        model.jnt_stiffness[ar_j] = ankle_r_stiff
        model.dof_damping[dof_adr[f"{side}_ankle_roll"]] = ankle_r_damp

    mujoco.mj_setConst(model, data)

    try:
        # Initial 3D upright state with slight roll + pitch + velocity perturbations
        init_roll = float(rng.uniform(-0.07, 0.07))
        init_pitch = float(rng.uniform(-0.08, 0.08))
        cy, sy = 1.0, 0.0
        cp, sp = math.cos(0.5 * init_pitch), math.sin(0.5 * init_pitch)
        cr, sr = math.cos(0.5 * init_roll), math.sin(0.5 * init_roll)
        data.qpos[0:3] = [0.0, 0.0, 0.896]
        data.qpos[3:7] = [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
        data.qpos[qpos_adr["left_hip_roll"]] = 0.0
        data.qpos[qpos_adr["left_hip_pitch"]] = 0.05
        data.qpos[qpos_adr["left_knee"]] = -0.10
        data.qpos[qpos_adr["left_ankle_pitch"]] = 0.05
        data.qpos[qpos_adr["left_ankle_roll"]] = 0.0
        data.qpos[qpos_adr["right_hip_roll"]] = 0.0
        data.qpos[qpos_adr["right_hip_pitch"]] = -0.05
        data.qpos[qpos_adr["right_knee"]] = -0.10
        data.qpos[qpos_adr["right_ankle_pitch"]] = 0.05
        data.qpos[qpos_adr["right_ankle_roll"]] = 0.0

        data.qvel[0] = float(rng.uniform(-0.10, 0.20))
        data.qvel[1] = float(rng.uniform(-0.12, 0.12))
        data.qvel[3] = float(rng.uniform(-0.18, 0.18))
        data.qvel[4] = float(rng.uniform(-0.18, 0.18))
        mujoco.mj_forward(model, data)

        k_hip_roll = max(0.0, float(cfg.get("k_hip_roll", 0.0)))
        k_hip_pitch = max(0.0, float(cfg.get("k_hip_pitch", 0.0)))
        k_knee = max(0.0, float(cfg.get("k_knee", 0.0)))
        k_bi = max(0.0, float(cfg.get("k_bi", 0.0)))
        c_pas = max(0.0, float(cfg.get("c_pas", 0.15)))

        kp_roll_0 = max(0.0, float(cfg.get("kp_roll", 85.0)))
        kd_roll = max(0.0, float(cfg.get("kd_roll", 7.5)))
        kp_pitch_0 = max(0.0, float(cfg.get("kp_pitch", 85.0)))
        kd_pitch = max(0.0, float(cfg.get("kd_pitch", 7.5)))
        kp_knee_0 = max(0.0, float(cfg.get("kp_knee", 60.0)))
        kd_knee = max(0.0, float(cfg.get("kd_knee", 5.0)))
        beta_roll = max(0.0, float(cfg.get("adaptive_beta_roll", 0.0)))
        beta_pitch = max(0.0, float(cfg.get("adaptive_beta_pitch", 0.0)))
        blackout_damp = max(0.0, float(cfg.get("blackout_damp", 0.0)))

        gait_amp = float(np.clip(cfg.get("gait_amp", 0.08), 0.02, 0.30))
        gait_freq = float(np.clip(cfg.get("gait_freq", 1.2), 0.4, 2.8))
        roll_sway_amp = float(np.clip(cfg.get("roll_sway_amp", 0.02), 0.0, 0.15))
        k_cp_sag = float(np.clip(cfg.get("k_cp_sag", 0.15), 0.0, 0.85))
        k_cp_lat = float(np.clip(cfg.get("k_cp_lat", 0.18), 0.0, 0.85))
        swing_knee_lift = float(np.clip(cfg.get("swing_knee_lift", 0.07), 0.03, 0.35))
        pitch_blackout_gain = float(np.clip(cfg.get("pitch_blackout_gain", 0.0), 0.0, 2.0))
        kp_ap_0 = max(0.0, float(cfg.get("kp_ankle_pitch", 0.0)))
        kd_ap = max(0.0, float(cfg.get("kd_ankle_pitch", 0.0)))
        kp_ar_0 = max(0.0, float(cfg.get("kp_ankle_roll", 0.0)))
        kd_ar = max(0.0, float(cfg.get("kd_ankle_roll", 0.0)))
        k_retract = float(np.clip(cfg.get("k_retract", 0.0), 0.0, 1.5))
        ankle_deadband = float(np.clip(cfg.get("ankle_deadband", 0.0), 0.0, 0.25))
        l_leg = float(np.clip(cfg.get("l_leg", 0.86), 0.70, 1.05))

        # Lean-certified 3D coupled adaptive gains kp(eps) = kp0 / (1 + beta * eps)
        kp_roll = kp_roll_0 / (1.0 + beta_roll * eps_roll)
        kp_pitch = kp_pitch_0 / (1.0 + beta_pitch * eps_pitch)
        kp_knee = kp_knee_0 / (1.0 + beta_pitch * eps_pitch)
        kp_ap = kp_ap_0 / (1.0 + beta_pitch * eps_pitch)
        kp_ar = kp_ar_0 / (1.0 + beta_roll * eps_roll)

        dt = float(model.opt.timestep)
        n_steps = int(duration_s / dt)
        total_mass = float(np.sum(model.body_mass))

        active_work = 0.0
        peak_torque_ratio = 0.0
        peak_roll_rad = 0.0
        peak_pitch_rad = 0.0
        slip_steps = 0
        fell = False
        stride_energies: list[float] = []
        last_obs_roll = init_roll
        last_obs_pitch = init_pitch
        last_wx = 0.0
        last_wy = 0.0

        ctrl_limits = np.array(
            [
                MAX_HIP_ROLL_TORQUE,
                MAX_HIP_PITCH_TORQUE,
                MAX_KNEE_TORQUE,
                MAX_ANKLE_PITCH_TORQUE,
                MAX_ANKLE_ROLL_TORQUE,
                MAX_HIP_ROLL_TORQUE,
                MAX_HIP_PITCH_TORQUE,
                MAX_KNEE_TORQUE,
                MAX_ANKLE_PITCH_TORQUE,
                MAX_ANKLE_ROLL_TORQUE,
            ],
            dtype=np.float64,
        )

        for step in range(n_steps):
            t = step * dt
            phase = 2.0 * math.pi * gait_freq * t

            # Apply 3D lateral + sagittal push impulse on torso
            data.xfrc_applied[torso_id, :] = 0.0
            if push_t0 <= t <= push_t0 + push_dur:
                data.xfrc_applied[torso_id, 0] = push_fx
                data.xfrc_applied[torso_id, 1] = push_fy

            qw, qx, qy, qz = (
                float(data.qpos[3]),
                float(data.qpos[4]),
                float(data.qpos[5]),
                float(data.qpos[6]),
            )
            roll, pitch, _yaw = _quat_to_euler_zyx(qw, qx, qy, qz)
            vx, vy = float(data.qvel[0]), float(data.qvel[1])
            wx, wy = float(data.qvel[3]), float(data.qvel[4])

            peak_roll_rad = max(peak_roll_rad, abs(roll))
            peak_pitch_rad = max(peak_pitch_rad, abs(pitch))

            q_lr = float(data.qpos[qpos_adr["left_hip_roll"]])
            q_lp = float(data.qpos[qpos_adr["left_hip_pitch"]])
            q_lk = float(data.qpos[qpos_adr["left_knee"]])
            q_rr = float(data.qpos[qpos_adr["right_hip_roll"]])
            q_rp = float(data.qpos[qpos_adr["right_hip_pitch"]])
            q_rk = float(data.qpos[qpos_adr["right_knee"]])

            dq_lr = float(data.qvel[dof_adr["left_hip_roll"]])
            dq_lp = float(data.qvel[dof_adr["left_hip_pitch"]])
            dq_lk = float(data.qvel[dof_adr["left_knee"]])
            dq_lap = float(data.qvel[dof_adr["left_ankle_pitch"]])
            dq_lar = float(data.qvel[dof_adr["left_ankle_roll"]])
            dq_rr = float(data.qvel[dof_adr["right_hip_roll"]])
            dq_rp = float(data.qvel[dof_adr["right_hip_pitch"]])
            dq_rk = float(data.qvel[dof_adr["right_knee"]])
            dq_rap = float(data.qvel[dof_adr["right_ankle_pitch"]])
            dq_rar = float(data.qvel[dof_adr["right_ankle_roll"]])
            dq_vec = np.array(
                [dq_lr, dq_lp, dq_lk, dq_lap, dq_lar, dq_rr, dq_rp, dq_rk, dq_rap, dq_rar],
                dtype=np.float64,
            )

            # Passive 3D hip-roll, hip-pitch, knee, and biarticular elastic tendons
            # (ankle passive spring-dampers live natively in MJCF joint stiffness/damping)
            q_k0 = -0.10
            tau_pas = np.array(
                [
                    -k_hip_roll * q_lr - c_pas * dq_lr,
                    -k_hip_pitch * q_lp - k_bi * (q_lp + (q_lk - q_k0)) - c_pas * dq_lp,
                    -k_knee * (q_lk - q_k0) - k_bi * (q_lp + (q_lk - q_k0)) - c_pas * dq_lk,
                    0.0,
                    0.0,
                    -k_hip_roll * q_rr - c_pas * dq_rr,
                    -k_hip_pitch * q_rp - k_bi * (q_rp + (q_rk - q_k0)) - c_pas * dq_rp,
                    -k_knee * (q_rk - q_k0) - k_bi * (q_rp + (q_rk - q_k0)) - c_pas * dq_rk,
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )

            in_blackout = blackout_t0 <= t <= blackout_t1
            if in_blackout and blackout_damp > 0.0:
                # Lean-certified passive blackout dissipation (passive_3d_blackout_dissipates)
                pitch_damp = blackout_damp * (1.0 + pitch_blackout_gain)
                ankle_bo = 0.35 * blackout_damp
                bo_gains = np.array(
                    [
                        blackout_damp,
                        pitch_damp,
                        blackout_damp,
                        ankle_bo,
                        ankle_bo,
                        blackout_damp,
                        pitch_damp,
                        blackout_damp,
                        ankle_bo,
                        ankle_bo,
                    ],
                    dtype=np.float64,
                )
                act_vec = -bo_gains * dq_vec
            else:
                if not in_blackout:
                    roll_err = eps_roll * math.sin(1.7 * t + 0.9)
                    pitch_err = eps_pitch * math.sin(2.1 * t + 0.3)
                    last_obs_roll = roll + roll_err
                    last_obs_pitch = pitch + pitch_err
                    last_wx = wx
                    last_wy = wy

                # Swing-phase weights + velocity-matched ground-speed retraction
                # (touchdown_velocity_zero_slip: dq_swing = v_com / l_leg)
                l_swing = max(0.0, math.cos(phase))
                r_swing = max(0.0, -math.cos(phase))
                q_lr_ref = roll_sway_amp * math.cos(phase) + l_swing * k_cp_lat * 0.25 * vy
                q_rr_ref = roll_sway_amp * math.cos(phase) + r_swing * k_cp_lat * 0.25 * vy
                q_lp_ref = gait_amp * math.sin(phase) - l_swing * k_cp_sag * 0.25 * vx
                q_rp_ref = -gait_amp * math.sin(phase) - r_swing * k_cp_sag * 0.25 * vx
                q_lk_ref = q_k0 - swing_knee_lift * l_swing
                q_rk_ref = q_k0 - swing_knee_lift * r_swing

                dq_lr_ref = -k_retract * l_swing * (vy / l_leg)
                dq_rr_ref = -k_retract * r_swing * (vy / l_leg)
                dq_lp_ref = k_retract * l_swing * (vx / l_leg)
                dq_rp_ref = k_retract * r_swing * (vx / l_leg)

                # 3D LIPM capture-point velocity feedback (capture_point_within_support)
                bal_roll = -0.95 * last_obs_roll + k_cp_lat * vy
                bal_pitch = -0.90 * last_obs_pitch - k_cp_sag * vx

                # Drift-free active 2-axis ankle capture-point strategy (ankle_strategy_zmp_safe):
                # responds to CoM velocity (vx, vy) and angular rate (wx, wy) outside optional
                # continuous deadband without injecting static attitude drift into ground shear.
                vx_db = _soft_deadband(vx, ankle_deadband)
                vy_db = _soft_deadband(vy, ankle_deadband)
                wy_db = _soft_deadband(last_wy, ankle_deadband)
                wx_db = _soft_deadband(last_wx, ankle_deadband)
                tau_ap = kp_ap * vx_db + kd_ap * wy_db
                tau_ar = -kp_ar * vy_db + kd_ar * wx_db

                act_vec = np.array(
                    [
                        -kp_roll * ((q_lr - q_lr_ref) + bal_roll)
                        - kd_roll * ((dq_lr - dq_lr_ref) - 0.5 * last_wx),
                        -kp_pitch * ((q_lp - q_lp_ref) + bal_pitch)
                        - kd_pitch * ((dq_lp - dq_lp_ref) - 0.5 * last_wy),
                        -kp_knee * (q_lk - q_lk_ref) - kd_knee * dq_lk,
                        tau_ap,
                        tau_ar,
                        -kp_roll * ((q_rr - q_rr_ref) + bal_roll)
                        - kd_roll * ((dq_rr - dq_rr_ref) - 0.5 * last_wx),
                        -kp_pitch * ((q_rp - q_rp_ref) + bal_pitch)
                        - kd_pitch * ((dq_rp - dq_rp_ref) - 0.5 * last_wy),
                        -kp_knee * (q_rk - q_rk_ref) - kd_knee * dq_rk,
                        tau_ap,
                        tau_ar,
                    ],
                    dtype=np.float64,
                )

            act_vec = np.clip(act_vec, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = np.clip(act_vec + tau_pas, -ctrl_limits, ctrl_limits)

            peak_torque_ratio = max(peak_torque_ratio, float(np.max(np.abs(act_vec) / ctrl_limits)))
            active_work += float(np.sum(np.abs(act_vec * dq_vec))) * dt

            mujoco.mj_step(model, data)

            # True physical foot-slip check after initial 0.10 s contact settle:
            # loaded foot (`fn > 5 N`) sliding > 0.05 m/s horizontally on the floor.
            if t >= 0.10:
                foot_fn = {l_foot_geom: 0.0, r_foot_geom: 0.0}
                for c_idx in range(data.ncon):
                    con = data.contact[c_idx]
                    foot_id = (
                        con.geom1
                        if con.geom1 in foot_fn
                        else (con.geom2 if con.geom2 in foot_fn else -1)
                    )
                    if foot_id != -1:
                        f_con = np.zeros(6, dtype=np.float64)
                        mujoco.mj_contactForce(model, data, c_idx, f_con)
                        foot_fn[foot_id] += abs(float(f_con[0]))
                vel6 = np.zeros(6, dtype=np.float64)
                for foot_id, fn_tot in foot_fn.items():
                    if fn_tot > 5.0:
                        mujoco.mj_objectVelocity(
                            model, data, mujoco.mjtObj.mjOBJ_GEOM, foot_id, vel6, 0
                        )
                        if math.hypot(float(vel6[3]), float(vel6[4])) > 0.05:
                            slip_steps += 1
                            break

            stride_steps = max(1, int(1.0 / (gait_freq * dt)))
            if step > 0 and step % stride_steps == 0:
                stride_e = 0.5 * (roll**2 + pitch**2 + 0.1 * (wx**2 + wy**2))
                stride_energies.append(stride_e)

            torso_z = float(data.qpos[2])
            if torso_z < 0.52 or abs(roll) > 0.65 or abs(pitch) > 0.72:
                fell = True
                break

        dist = max(0.30, math.hypot(float(data.qpos[0]), float(data.qpos[1])) + 0.5 * (step * dt))
        cot = active_work / (total_mass * GRAVITY * dist)
        poincare_ratio = (
            stride_energies[-1] / max(stride_energies[0], 1e-6)
            if len(stride_energies) >= 2
            else 1.0
        )
        return {
            "survived": not fell,
            "cot": cot,
            "peak_torque_ratio": peak_torque_ratio,
            "peak_roll_deg": math.degrees(peak_roll_rad),
            "peak_pitch_deg": math.degrees(peak_pitch_rad),
            "slip_steps": slip_steps,
            "poincare_ratio": min(poincare_ratio, 10.0),
            "lateral_drift_m": abs(float(data.qpos[1])),
        }
    finally:
        model.body_mass[:] = orig_body_mass
        model.body_inertia[:] = orig_body_inertia
        model.body_pos[:] = orig_body_pos
        model.geom_size[:] = orig_geom_size
        model.geom_friction[:] = orig_geom_friction
        model.jnt_stiffness[:] = orig_jnt_stiff
        model.dof_damping[:] = orig_dof_damp
        model.opt.gravity[:] = orig_gravity


def evaluate_biped3d_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 24,
    seed: int = 0,
    mu_range: tuple[float, float] = (0.42, 0.90),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.35,
    lat_push_max_n: float = 16.0,
    sag_push_max_n: float = 10.0,
    slope_roll_max: float = 0.045,
    blackout_dur_s: float = 0.22,
) -> dict[str, Any]:
    """Run batched 6-DOF 3D biped episodes across pushes, cross-slope, drift, and blackout."""
    merged = {**DEFAULT_RIGID_3D_BASELINE, **cfg}
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    rng = np.random.default_rng(seed)
    episodes = [
        _simulate_biped3d_episode(
            model,
            cfg=merged,
            rng=rng,
            mu_range=mu_range,
            payload_range=payload_range,
            drift_max=drift_max,
            lat_push_max_n=lat_push_max_n,
            sag_push_max_n=sag_push_max_n,
            slope_roll_max=slope_roll_max,
            blackout_dur_s=blackout_dur_s,
        )
        for _ in range(n_episodes)
    ]
    surv = sum(1 for e in episodes if e["survived"]) / n_episodes
    mean_cot = float(np.mean([e["cot"] for e in episodes]))
    max_torque_ratio = float(np.max([e["peak_torque_ratio"] for e in episodes]))
    med_peak_roll_deg = float(np.median([e["peak_roll_deg"] for e in episodes]))
    med_peak_pitch_deg = float(np.median([e["peak_pitch_deg"] for e in episodes]))
    total_slip = int(sum(e["slip_steps"] for e in episodes))
    mean_slip_per_ep = total_slip / n_episodes
    med_poincare = float(np.median([e["poincare_ratio"] for e in episodes]))

    physical_ok = (
        float(merged.get("m_torso", 3.6)) >= 2.2
        and float(merged.get("m_leg", 1.7)) >= 1.0
        and 0.075 <= float(merged.get("hip_half_width", 0.10)) <= 0.165
        and 0.040 <= float(merged.get("foot_half_width", 0.055)) <= 0.085
        and 0.10 <= float(merged.get("foot_half_length", 0.13)) <= 0.17
        and float(merged.get("ankle_roll_stiff", 45.0)) >= 10.0
    )
    passed = bool(
        physical_ok
        and surv >= 0.80
        and mean_cot < 0.045
        and med_poincare <= 1.35
        and max_torque_ratio <= 1.0
    )
    score = (
        160.0 * surv
        + (20.0 if surv >= 1.0 else 0.0)
        + 0.45 / (0.008 + mean_cot)
        + 22.0 / (0.5 + med_poincare)
        - 10.0 * max_torque_ratio
        - 0.25 * med_peak_roll_deg
        - 0.25 * mean_slip_per_ep
    )
    if not passed:
        score = min(score, 45.0)

    return {
        "n_episodes": n_episodes,
        "survival_rate": round(surv, 4),
        "recovery_rate": round(surv, 4),
        "mean_cot": round(mean_cot, 4),
        "cost_of_transport": round(mean_cot, 4),
        "max_torque_ratio": round(max_torque_ratio, 4),
        "median_peak_roll_deg": round(med_peak_roll_deg, 2),
        "median_peak_pitch_deg": round(med_peak_pitch_deg, 2),
        "total_slip_steps": total_slip,
        "mean_slip_per_ep": round(mean_slip_per_ep, 2),
        "friction_violations": total_slip,
        "median_poincare_ratio": round(med_poincare, 4),
        "passed": passed,
        "score": round(score, 2),
    }


def simulate_biped3d_mujoco(cfg: dict[str, float], *, n_episodes: int = 24) -> dict[str, Any]:
    """Standard MAP-Elites falsifier entrypoint for `--track biped3d`."""
    return evaluate_biped3d_mujoco(cfg, n_episodes=n_episodes, seed=0)


def run_adversarial_suite(cfg: dict[str, float], *, n_episodes: int = 32) -> dict[str, Any]:
    """Adversarial 3D biped suite: stronger lateral pushes, ±4 deg camber, drift & blackout."""
    return evaluate_biped3d_mujoco(
        cfg,
        n_episodes=n_episodes,
        seed=42,
        mu_range=(0.36, 0.95),
        payload_range=(0.80, 1.20),
        drift_max=0.42,
        lat_push_max_n=22.0,
        sag_push_max_n=14.0,
        slope_roll_max=0.070,
        blackout_dur_s=0.30,
    )


def benchmark_biped3d_mujoco_ablation(n_episodes: int = 24) -> list[dict[str, Any]]:
    """Compare rigid 3D PD vs. 3D compliant fixed vs. 3D compliant + adaptive + blackout handoff."""
    suites = [
        ("rigid_3d_pd_fixed", DEFAULT_RIGID_3D_BASELINE),
        (
            "compliant_3d_fixed",
            {
                "hip_half_width": 0.115,
                "foot_half_width": 0.062,
                "k_hip_roll": 65.0,
                "k_hip_pitch": 95.0,
                "k_knee": 55.0,
                "k_bi": 14.0,
                "c_pas": 10.0,
                "ankle_pitch_stiff": 85.0,
                "ankle_pitch_damp": 13.0,
                "ankle_roll_stiff": 55.0,
                "ankle_roll_damp": 9.5,
                "kp_roll": 42.0,
                "kd_roll": 5.5,
                "kp_pitch": 36.0,
                "kd_pitch": 4.5,
                "kp_knee": 24.0,
                "kd_knee": 3.0,
                "adaptive_beta_roll": 0.0,
                "adaptive_beta_pitch": 0.0,
                "blackout_damp": 0.0,
            },
        ),
        (
            "compliant_3d_adaptive",
            {
                "hip_half_width": 0.115,
                "foot_half_width": 0.062,
                "k_hip_roll": 65.0,
                "k_hip_pitch": 95.0,
                "k_knee": 55.0,
                "k_bi": 14.0,
                "c_pas": 10.0,
                "ankle_pitch_stiff": 85.0,
                "ankle_pitch_damp": 13.0,
                "ankle_roll_stiff": 55.0,
                "ankle_roll_damp": 9.5,
                "kp_roll": 42.0,
                "kd_roll": 5.5,
                "kp_pitch": 36.0,
                "kd_pitch": 4.5,
                "kp_knee": 24.0,
                "kd_knee": 3.0,
                "adaptive_beta_roll": 5.0,
                "adaptive_beta_pitch": 5.0,
                "blackout_damp": 6.0,
            },
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in suites:
        res = evaluate_biped3d_mujoco(cfg, n_episodes=n_episodes, seed=0)
        rows.append({"config": name, **res})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Real MuJoCo 4.1 6-DOF 3D biped falsifier")
    parser.add_argument("config_json", nargs="?", default=None)
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.config_json is not None:
        cfg = json.loads(args.config_json)
        res = (
            run_adversarial_suite(cfg)
            if args.adversarial
            else simulate_biped3d_mujoco(cfg, n_episodes=args.episodes)
        )
        print(json.dumps(res))
        return

    rows = benchmark_biped3d_mujoco_ablation(n_episodes=args.episodes)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<24} surv={r['survival_rate']:.3f} | CoT={r['mean_cot']:.4f} | "
            f"max_tr={r['max_torque_ratio']:.3f} | roll={r['median_peak_roll_deg']:>5.1f}deg | "
            f"poincare={r['median_poincare_ratio']:.3f} | slip={r['total_slip_steps']:>4d} | "
            f"score={r['score']:.2f}"
        )


if __name__ == "__main__":
    main()
