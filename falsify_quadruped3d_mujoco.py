"""Real MuJoCo 4.1 closed-loop 3D perception -> 12-DOF quadruped diagonal-trot falsifier.

Evaluates a general, hardware-agnostic, free-floating 6-DOF 12-DOF-leg quadruped
(`assets/quadruped_3d.xml`: 4 legs x (hip_abd, hip_pitch, knee_pitch)) executing
forward diagonal-trot locomotion over 12 randomized 3D uneven terrain step tiles
along +X under:
  - Forward trotting progress gate (`mean_forward_x_m >= 2.00 m` over 5.0 s)
  - Lateral & sagittal torso push impulses + yaw torque disturbance kicks
  - Cross-slope gravity camber, payload mass scaling, and paired floor/tile/foot friction
  - Verified-GCT perception coupling: `s_floor` caps elevation drift `eps_z` under
    near-wall anchor scale degeneracy; `use_spatial_rope` prevents temporal drift
    growth; `k_window` & `compact_bank_cap` set closed-loop observation latency
  - Mid-trot 3-axis perception/IMU blackout windows with 4-leg passive dissipation
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from falsify_biped3d_mujoco import _quat_to_euler_zyx
from falsify_coupled3d_mujoco import _compute_gct_perception_profile

MODEL_XML = Path(__file__).resolve().parent / "assets" / "quadruped_3d.xml"
GRAVITY = 9.81
N_TILES = 12
TILE_X0 = 0.65
TILE_STRIDE = 0.40
TILE_HALF_X = 0.20
TILE_HALF_Z = 0.04

L_THIGH = 0.22
L_SHIN = 0.22
FOOT_RADIUS = 0.022

MAX_ABD_TORQUE = 24.0
MAX_HIP_TORQUE = 36.0
MAX_KNEE_TORQUE = 36.0

# (leg_prefix, x_sign, y_sign, diag_phase_offset)
# FL + RR form diagonal pair A (offset 0.0); FR + RL form diagonal pair B (offset 0.5).
LEG_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("fl", 1.0, 1.0, 0.0),
    ("fr", 1.0, -1.0, 0.5),
    ("rl", -1.0, 1.0, 0.5),
    ("rr", -1.0, -1.0, 0.0),
)

DEFAULT_RIGID_QUADRUPED3D_BASELINE: dict[str, float] = {
    # Verified-GCT perception parameters (unpatched baseline: low s_floor, temporal RoPE)
    "k_window": 16.0,
    "compact_bank_cap": 256.0,
    "s_floor": 0.20,
    "use_spatial_rope": 0.0,
    # Hardware-agnostic 12-DOF quadruped morphology
    "m_trunk": 7.2,
    "m_leg": 1.2,
    "half_length": 0.21,
    "half_width": 0.125,
    "z_stand": 0.32,
    # Passive joint compliance (rigid baseline = zero passive tendons)
    "k_abd_pas": 0.0,
    "k_hip_pas": 0.0,
    "k_knee_pas": 0.0,
    "c_pas": 0.15,
    # Active joint PD gains
    "kp_abd": 85.0,
    "kd_abd": 3.4,
    "kp_hip": 98.0,
    "kd_hip": 4.0,
    "kp_knee": 102.0,
    "kd_knee": 4.2,
    # Trunk roll/pitch/yaw posture & yaw steering gains
    "kp_roll_z": 0.20,
    "kd_roll_z": 0.025,
    "kp_pitch_z": 0.24,
    "kd_pitch_z": 0.030,
    "kp_yaw": 0.35,
    "kd_yaw": 0.06,
    "tau_yaw_cap": 16.0,
    # Adaptive 3-axis perception-drift scheduling + 4-leg blackout damping (off in baseline)
    "adaptive_beta_roll": 0.0,
    "adaptive_beta_pitch": 0.0,
    "adaptive_beta_yaw": 0.0,
    "blackout_damp": 0.0,
    # Diagonal trot gait & terrain clearance parameters
    "v_target": 0.82,
    "trot_freq": 2.25,
    "duty_factor": 0.54,
    "stride_amp": 0.105,
    "swing_lift": 0.024,
    "k_step_lift": 0.25,
    "step_clear_margin": 0.002,
    "k_cp_sag": 0.06,
    "k_cp_lat": 0.08,
    "k_yaw_steer": 0.10,
}

VERIFIED_COMPLIANT_QUADRUPED3D_SEED: dict[str, float] = {
    **DEFAULT_RIGID_QUADRUPED3D_BASELINE,
    "k_window": 8.0,
    "compact_bank_cap": 128.0,
    "s_floor": 1.0,
    "use_spatial_rope": 1.0,
    "half_length": 0.22,
    "half_width": 0.140,
    "z_stand": 0.325,
    "k_abd_pas": 2.0,
    "k_hip_pas": 2.0,
    "k_knee_pas": 2.5,
    "c_pas": 0.30,
    "kp_abd": 85.0,
    "kd_abd": 4.0,
    "kp_hip": 100.0,
    "kd_hip": 4.5,
    "kp_knee": 105.0,
    "kd_knee": 4.5,
    "kp_roll_z": 0.24,
    "kd_roll_z": 0.036,
    "kp_pitch_z": 0.28,
    "kd_pitch_z": 0.040,
    "kp_yaw": 0.45,
    "kd_yaw": 0.08,
    "tau_yaw_cap": 12.0,
    "adaptive_beta_roll": 2.4,
    "adaptive_beta_pitch": 2.4,
    "adaptive_beta_yaw": 2.2,
    "blackout_damp": 4.5,
    "v_target": 0.88,
    "trot_freq": 2.25,
    "duty_factor": 0.54,
    "stride_amp": 0.110,
    "swing_lift": 0.055,
    "k_step_lift": 1.10,
    "step_clear_margin": 0.028,
    "k_cp_sag": 0.08,
    "k_cp_lat": 0.18,
    "k_yaw_steer": 0.24,
}


def _terrain_height_at(x: float, tile_heights: np.ndarray) -> float:
    """Return exact physical terrain elevation at world x across the 12 step tiles."""
    if x < TILE_X0 - TILE_HALF_X:
        return 0.0
    idx = int(math.floor((x - (TILE_X0 - TILE_HALF_X)) / TILE_STRIDE))
    if 0 <= idx < len(tile_heights):
        return float(tile_heights[idx])
    return 0.0


def _solve_leg_ik(x_des: float, z_des: float) -> tuple[float, float]:
    """Closed-form 2-link analytical IK in the hip pitch plane (`l1 = l2 = 0.22 m`)."""
    r = math.hypot(x_des, z_des)
    if r > 0.415:
        scale = 0.415 / r
        x_des *= scale
        z_des *= scale
        r = 0.415
    elif r < 0.135:
        scale = 0.135 / max(r, 1e-6)
        x_des *= scale
        z_des *= scale
        r = 0.135
    cos_k = (r * r - L_THIGH * L_THIGH - L_SHIN * L_SHIN) / (2.0 * L_THIGH * L_SHIN)
    cos_k = max(-0.985, min(0.985, cos_k))
    q_knee = -math.acos(cos_k)
    q_hip = math.atan2(-x_des, -z_des) - math.atan2(
        L_SHIN * math.sin(q_knee), L_THIGH + L_SHIN * math.cos(q_knee)
    )
    q_hip = max(-1.40, min(1.70, q_hip))
    q_knee = max(-2.50, min(-0.30, q_knee))
    return q_hip, q_knee


def _simulate_quadruped3d_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
    rng: np.random.Generator,
    duration_s: float = 5.0,
    mu_range: tuple[float, float] = (0.48, 0.92),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.075,
    lat_push_max_n: float = 42.0,
    sag_push_max_n: float = 24.0,
    yaw_push_max_nm: float = 7.5,
    slope_roll_max: float = 0.065,
    step_height_max: float = 0.052,
    raw_z_err_max: float = 0.022,
    blackout_dur_s: float = 0.26,
) -> dict[str, Any]:
    """Run one 5.0 s 12-DOF quadruped diagonal-trot episode over uneven 3D step tiles."""
    data = mujoco.MjData(model)

    mu = float(rng.uniform(*mu_range))
    payload_scale = float(rng.uniform(*payload_range))
    eps_roll_0 = float(rng.uniform(0.0, drift_max))
    eps_pitch_0 = float(rng.uniform(0.0, drift_max))
    eps_yaw_0 = float(rng.uniform(0.0, 0.90 * drift_max))
    slope_roll = float(rng.uniform(-slope_roll_max, slope_roll_max))

    anchor_scale_ep = float(rng.uniform(0.20, 0.95))
    raw_z_err = float(rng.uniform(0.0, raw_z_err_max)) if raw_z_err_max > 0.0 else 0.0
    eps_z, obs_hold_steps, drift_time_growth, vo_scale_factor = _compute_gct_perception_profile(
        cfg,
        anchor_scale_ep=anchor_scale_ep,
        raw_z_err=raw_z_err,
    )

    # Randomized 3D uneven terrain tiles (gentle entry tile, then full uneven steps)
    tile_heights = rng.uniform(0.0, step_height_max, size=N_TILES)
    tile_heights[0] *= 0.65

    push_t0 = float(rng.uniform(0.95, 2.85))
    push_dur = 0.16
    push_fx = float(rng.uniform(-sag_push_max_n, sag_push_max_n))
    push_fy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * lat_push_max_n, lat_push_max_n))

    yaw_push_t0 = float(rng.uniform(1.30, 3.60))
    yaw_push_dur = 0.18
    push_tz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * yaw_push_max_nm, yaw_push_max_nm))

    blackout_t0 = float(rng.uniform(1.55, 3.45))
    blackout_t1 = blackout_t0 + blackout_dur_s

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    tile_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tile_{k}") for k in range(N_TILES)
    ]
    tile_id_set = set(tile_ids)
    trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")

    abd_body_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_abd_body")
        for leg, _, _, _ in LEG_SPECS
    }
    thigh_body_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_thigh")
        for leg, _, _, _ in LEG_SPECS
    }
    shin_body_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_shin")
        for leg, _, _, _ in LEG_SPECS
    }
    foot_geom_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot")
        for leg, _, _, _ in LEG_SPECS
    }
    foot_geom_set = set(foot_geom_ids.values())

    jnt_names = [f"{leg}_{dof}" for leg, _, _, _ in LEG_SPECS for dof in ("abd", "hip", "knee")]
    jnt_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jnt_names}
    qpos_adr = {n: int(model.jnt_qposadr[jnt_ids[n]]) for n in jnt_names}
    dof_adr = {n: int(model.jnt_dofadr[jnt_ids[n]]) for n in jnt_names}

    orig_body_mass = model.body_mass.copy()
    orig_body_inertia = model.body_inertia.copy()
    orig_body_pos = model.body_pos.copy()
    orig_geom_pos = model.geom_pos.copy()
    orig_geom_friction = model.geom_friction.copy()
    orig_jnt_stiff = model.jnt_stiffness.copy()
    orig_dof_damp = model.dof_damping.copy()
    orig_gravity = model.opt.gravity.copy()

    m_trunk = float(np.clip(cfg.get("m_trunk", 7.2), 4.5, 11.0))
    m_leg = float(np.clip(cfg.get("m_leg", 1.2), 0.7, 2.2))
    half_length = float(np.clip(cfg.get("half_length", 0.21), 0.16, 0.28))
    half_width = float(np.clip(cfg.get("half_width", 0.125), 0.095, 0.185))
    z_stand = float(np.clip(cfg.get("z_stand", 0.32), 0.25, 0.365))

    k_abd_pas = float(np.clip(cfg.get("k_abd_pas", 0.0), 0.0, 20.0))
    k_hip_pas = float(np.clip(cfg.get("k_hip_pas", 0.0), 0.0, 25.0))
    k_knee_pas = float(np.clip(cfg.get("k_knee_pas", 0.0), 0.0, 25.0))
    c_pas = float(np.clip(cfg.get("c_pas", 0.15), 0.05, 4.0))

    kp_abd = float(np.clip(cfg.get("kp_abd", 62.0), 25.0, 180.0))
    kd_abd = float(np.clip(cfg.get("kd_abd", 3.0), 1.0, 14.0))
    kp_hip = float(np.clip(cfg.get("kp_hip", 66.0), 30.0, 200.0))
    kd_hip = float(np.clip(cfg.get("kd_hip", 3.4), 1.0, 16.0))
    kp_knee = float(np.clip(cfg.get("kp_knee", 68.0), 30.0, 200.0))
    kd_knee = float(np.clip(cfg.get("kd_knee", 3.5), 1.0, 16.0))

    kp_roll_z = float(np.clip(cfg.get("kp_roll_z", 0.20), 0.02, 0.55))
    kd_roll_z = float(np.clip(cfg.get("kd_roll_z", 0.025), 0.002, 0.15))
    kp_pitch_z = float(np.clip(cfg.get("kp_pitch_z", 0.24), 0.02, 0.60))
    kd_pitch_z = float(np.clip(cfg.get("kd_pitch_z", 0.030), 0.002, 0.16))
    kp_yaw = float(np.clip(cfg.get("kp_yaw", 0.35), 0.02, 0.90))
    kd_yaw = float(np.clip(cfg.get("kd_yaw", 0.06), 0.002, 0.25))
    tau_yaw_cap = float(np.clip(cfg.get("tau_yaw_cap", 16.0), 3.0, 24.0))

    beta_roll = float(np.clip(cfg.get("adaptive_beta_roll", 0.0), 0.0, 16.0))
    beta_pitch = float(np.clip(cfg.get("adaptive_beta_pitch", 0.0), 0.0, 16.0))
    beta_yaw = float(np.clip(cfg.get("adaptive_beta_yaw", 0.0), 0.0, 16.0))
    blackout_damp = float(np.clip(cfg.get("blackout_damp", 0.0), 0.0, 16.0))

    v_target = float(np.clip(cfg.get("v_target", 0.65), 0.35, 1.35))
    trot_freq = float(np.clip(cfg.get("trot_freq", 2.40), 1.60, 3.60))
    duty_factor = float(np.clip(cfg.get("duty_factor", 0.56), 0.48, 0.70))
    stride_amp = float(np.clip(cfg.get("stride_amp", 0.075), 0.04, 0.15))
    swing_lift = float(np.clip(cfg.get("swing_lift", 0.026), 0.015, 0.12))
    k_step_lift = float(np.clip(cfg.get("k_step_lift", 0.35), 0.0, 2.5))
    step_clear_margin = float(np.clip(cfg.get("step_clear_margin", 0.002), 0.0, 0.065))
    k_cp_sag = float(np.clip(cfg.get("k_cp_sag", 0.06), 0.0, 0.35))
    k_cp_lat = float(np.clip(cfg.get("k_cp_lat", 0.08), 0.0, 0.45))
    k_yaw_steer = float(np.clip(cfg.get("k_yaw_steer", 0.10), 0.0, 0.45))

    try:
        # Apply paired friction uniformly across floor, all 12 terrain tiles, and all 4 feet
        model.geom_friction[floor_id, 0] = mu
        for k, tid in enumerate(tile_ids):
            model.geom_friction[tid, 0] = mu
            model.geom_pos[tid, 2] = float(tile_heights[k]) - TILE_HALF_Z
        for fid in foot_geom_ids.values():
            model.geom_friction[fid, 0] = mu

        # Cross-slope gravity camber
        model.opt.gravity[0] = 0.0
        model.opt.gravity[1] = -GRAVITY * math.sin(slope_roll)
        model.opt.gravity[2] = -GRAVITY * math.cos(slope_roll)

        # Morphology scaling (payload + Lean-declared trunk/leg mass & wheelbase/track)
        trunk_ratio = (m_trunk * payload_scale) / max(float(orig_body_mass[trunk_id]), 1e-6)
        model.body_mass[trunk_id] = m_trunk * payload_scale
        model.body_inertia[trunk_id] = orig_body_inertia[trunk_id] * trunk_ratio

        leg_scale = m_leg / 1.2
        for leg, x_sign, y_sign, _ in LEG_SPECS:
            ab = abd_body_ids[leg]
            th = thigh_body_ids[leg]
            sh = shin_body_ids[leg]
            model.body_pos[ab, 0] = x_sign * half_length
            model.body_pos[ab, 1] = y_sign * half_width
            model.body_mass[ab] = orig_body_mass[ab] * leg_scale
            model.body_inertia[ab] = orig_body_inertia[ab] * leg_scale
            model.body_mass[th] = orig_body_mass[th] * leg_scale
            model.body_inertia[th] = orig_body_inertia[th] * leg_scale
            model.body_mass[sh] = orig_body_mass[sh] * leg_scale
            model.body_inertia[sh] = orig_body_inertia[sh] * leg_scale

            # Passive compliance & damping
            model.jnt_stiffness[jnt_ids[f"{leg}_abd"]] = k_abd_pas
            model.jnt_stiffness[jnt_ids[f"{leg}_hip"]] = k_hip_pas
            model.jnt_stiffness[jnt_ids[f"{leg}_knee"]] = k_knee_pas
            model.dof_damping[dof_adr[f"{leg}_abd"]] = 0.35 + c_pas
            model.dof_damping[dof_adr[f"{leg}_hip"]] = 0.30 + c_pas
            model.dof_damping[dof_adr[f"{leg}_knee"]] = 0.25 + c_pas

        total_mass = float(np.sum(model.body_mass))

        # Initialize robot standing cleanly at z_stand with analytical nominal IK
        q_hip_0, q_knee_0 = _solve_leg_ik(0.0, -(z_stand - FOOT_RADIUS))
        data.qpos[:] = 0.0
        data.qpos[2] = z_stand + 0.004
        data.qpos[3] = 1.0
        for leg, _, _, _ in LEG_SPECS:
            data.qpos[qpos_adr[f"{leg}_abd"]] = 0.0
            data.qpos[qpos_adr[f"{leg}_hip"]] = q_hip_0
            data.qpos[qpos_adr[f"{leg}_knee"]] = q_knee_0
        data.qvel[:] = 0.0
        data.qvel[0] = 0.35 * v_target
        mujoco.mj_forward(model, data)

        dt = float(model.opt.timestep)
        n_steps = int(round(duration_s / dt))

        # Per-leg Verified-GCT perceived terrain under foot, peak lookahead, and landing tile
        h_est_leg: dict[str, float] = {leg: 0.0 for leg, _, _, _ in LEG_SPECS}
        h_td_leg: dict[str, float] = {leg: 0.0 for leg, _, _, _ in LEG_SPECS}
        h_under_leg: dict[str, float] = {leg: 0.0 for leg, _, _, _ in LEG_SPECS}
        h_bias_sign = {
            leg: -1.0 if float(rng.uniform()) < 0.80 else 1.0 for leg, _, _, _ in LEG_SPECS
        }
        drift_phase_r = float(rng.uniform(0.0, 2.0 * math.pi))
        drift_phase_p = float(rng.uniform(0.0, 2.0 * math.pi))
        drift_phase_y = float(rng.uniform(0.0, 2.0 * math.pi))

        last_roll_meas = 0.0
        last_pitch_meas = 0.0
        last_yaw_meas = 0.0
        last_wx_meas = 0.0
        last_wy_meas = 0.0
        last_wz_meas = 0.0
        last_vx_meas = float(data.qvel[0])
        last_vy_meas = 0.0

        # Smooth first-order target filter prevents step-discontinuity torque spikes
        q_cmd_filt: dict[str, list[float]] = {
            leg: [0.0, q_hip_0, q_knee_0] for leg, _, _, _ in LEG_SPECS
        }
        alpha_filt = 0.32

        active_work = 0.0
        peak_torque_ratio = 0.0
        peak_roll_rad = 0.0
        peak_pitch_rad = 0.0
        peak_yaw_rad = 0.0
        slip_steps = 0
        toe_stubs = 0
        stride_energies: list[float] = []
        fell = False
        vel6 = np.zeros(6, dtype=np.float64)

        t_st = duty_factor / trot_freq
        t_sw = (1.0 - duty_factor) / trot_freq

        for step in range(n_steps):
            t = step * dt
            in_blackout = blackout_t0 <= t <= blackout_t1

            # True 3D trunk pose & velocities
            roll, pitch, yaw = _quat_to_euler_zyx(
                float(data.qpos[3]),
                float(data.qpos[4]),
                float(data.qpos[5]),
                float(data.qpos[6]),
            )
            wx = float(data.qvel[3])
            wy = float(data.qvel[4])
            wz = float(data.qvel[5])
            cos_y = math.cos(yaw)
            sin_y = math.sin(yaw)
            vx_body = cos_y * float(data.qvel[0]) + sin_y * float(data.qvel[1])
            vy_body = -sin_y * float(data.qvel[0]) + cos_y * float(data.qvel[1])

            peak_roll_rad = max(peak_roll_rad, abs(roll))
            peak_pitch_rad = max(peak_pitch_rad, abs(pitch))
            peak_yaw_rad = max(peak_yaw_rad, abs(yaw))

            # Time-growing perception drift (eliminated when `use_spatial_rope = 1.0`)
            # and near-wall anchor scale amplification (bounded by `s_floor`).
            drift_mult = (1.0 + drift_time_growth * t) * vo_scale_factor
            eps_r_t = eps_roll_0 * drift_mult * math.sin(1.4 * t + drift_phase_r)
            eps_p_t = eps_pitch_0 * drift_mult * math.sin(1.7 * t + drift_phase_p)
            eps_y_t = eps_yaw_0 * drift_mult * math.sin(1.1 * t + drift_phase_y)

            if not in_blackout:
                last_roll_meas = roll + eps_r_t
                last_pitch_meas = pitch + eps_p_t
                last_yaw_meas = yaw + eps_y_t
                last_wx_meas = wx
                last_wy_meas = wy
                last_wz_meas = wz
                last_vx_meas = vx_body
                last_vy_meas = vy_body

                # Streaming Verified-GCT terrain lookahead at bounded ring-bank cadence
                if step % obs_hold_steps == 0:
                    trunk_x = float(data.qpos[0])
                    for leg, x_sign, y_sign, _ in LEG_SPECS:
                        x_hip_w = (
                            trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
                        )
                        x_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 0])
                        h_under = _terrain_height_at(x_foot_w, tile_heights)
                        x_td_w = x_hip_w + stride_amp * cos_y
                        h_td = _terrain_height_at(x_td_w, tile_heights)
                        # Sample full swing corridor from current foot to touchdown + lookahead
                        h_ahead = max(
                            h_under,
                            h_td,
                            _terrain_height_at(0.5 * (x_foot_w + x_td_w), tile_heights),
                            _terrain_height_at(x_hip_w + 0.04, tile_heights),
                            _terrain_height_at(x_hip_w + 0.14, tile_heights),
                        )
                        # Near-wall scale collapse systematically underestimates step risers
                        h_err = h_bias_sign[leg] * eps_z * (1.0 + 0.35 * drift_time_growth * t)
                        h_est_leg[leg] = max(0.0, h_ahead + h_err)
                        h_td_leg[leg] = max(0.0, h_td + h_err)
                        h_under_leg[leg] = max(0.0, h_under + 0.5 * h_err)

            # 3-axis adaptive perception-drift gain scheduling (`quad_3axis_adaptive_drift_cap`)
            eff_eps_r = abs(eps_r_t)
            eff_eps_p = abs(eps_p_t)
            eff_eps_y = abs(eps_y_t)
            bo_scale = 1.0 / (1.0 + 0.20 * blackout_damp) if in_blackout else 1.0

            kp_r_eff = (kp_roll_z / (1.0 + beta_roll * eff_eps_r)) * bo_scale
            kp_p_eff = (kp_pitch_z / (1.0 + beta_pitch * eff_eps_p)) * bo_scale
            kp_y_eff = (kp_yaw / (1.0 + beta_yaw * eff_eps_y)) * bo_scale

            dz_roll = kp_r_eff * last_roll_meas + kd_roll_z * last_wx_meas
            dz_pitch = kp_p_eff * last_pitch_meas + kd_pitch_z * last_wy_meas
            dz_roll = max(-0.075, min(0.075, dz_roll))
            dz_pitch = max(-0.080, min(0.080, dz_pitch))

            yaw_cmd = kp_y_eff * last_yaw_meas + kd_yaw * last_wz_meas
            yaw_cap_norm = tau_yaw_cap / 24.0
            yaw_cmd = max(-0.22 * yaw_cap_norm, min(0.22 * yaw_cap_norm, yaw_cmd))

            # Estimate mean stance terrain height and proprioceptive trunk height
            h_mean = 0.25 * sum(h_under_leg.values())
            trunk_z_actual = float(data.qpos[2])

            # External physical disturbances (lateral + sagittal push, yaw torque kick)
            data.xfrc_applied[trunk_id, :] = 0.0
            if push_t0 <= t <= push_t0 + push_dur:
                data.xfrc_applied[trunk_id, 0] = push_fx
                data.xfrc_applied[trunk_id, 1] = push_fy
            if yaw_push_t0 <= t <= yaw_push_t0 + yaw_push_dur:
                data.xfrc_applied[trunk_id, 5] = push_tz

            # Smooth velocity ramp over first 0.25 s; match half-stride to kinematic no-slip speed
            ramp = min(1.0, t / 0.25)
            v_cmd = v_target * ramp
            kin_half = 0.5 * v_cmd * t_st
            eff_stride = 0.45 * kin_half + 0.55 * stride_amp * (0.4 + 0.6 * ramp)
            vx_err = max(-0.5, min(0.5, v_cmd - last_vx_meas))

            # Continuous touchdown / lift-off endpoints shared across stance & swing
            x_td_base = max(0.03, min(0.145, eff_stride + k_cp_sag * (last_vx_meas - v_cmd)))
            x_lo_base = -max(0.03, min(0.145, eff_stride + 0.04 * vx_err))
            v_st_nom = (x_td_base - x_lo_base) / max(t_st, 1e-3)

            for leg_idx, (leg, x_sign, y_sign, phase_off) in enumerate(LEG_SPECS):
                phi = (t * trot_freq + phase_off) % 1.0
                in_stance = phi < duty_factor

                h_start = h_under_leg[leg]
                h_peak = max(h_start, h_est_leg[leg])
                h_end = h_td_leg[leg]
                dh_step = max(0.0, h_peak - h_start)
                # Hip world Z via trunk height + IMU roll/pitch attitude
                z_hip_est = (
                    trunk_z_actual
                    - x_sign * half_length * math.sin(last_pitch_meas)
                    + y_sign * half_width * math.sin(last_roll_meas)
                )

                # Differential yaw sweep offset applied smoothly to both endpoints
                x_yaw_off = -y_sign * 0.14 * yaw_cmd
                x_td = x_td_base + x_yaw_off
                x_lo = x_lo_base + x_yaw_off

                if in_stance:
                    u_st = phi / duty_factor
                    x_des = x_td + (x_lo - x_td) * u_st
                    # Keep trunk at z_stand above mean terrain while pressing onto the foot tile
                    preload = 0.018 * math.sin(math.pi * u_st)
                    z_trunk_err = (z_stand + h_mean) - trunk_z_actual
                    z_leg = (
                        (z_hip_est - h_start)
                        + 0.70 * z_trunk_err
                        + preload
                        - y_sign * dz_roll
                        + x_sign * dz_pitch
                    )
                    z_leg = max(0.18, min(0.39, z_leg))
                    z_des = -(z_leg - FOOT_RADIUS)

                    q_abd_des = (
                        0.45 * max(-0.20, min(0.20, k_cp_lat * last_vy_meas))
                        + 0.38 * (kp_r_eff / max(kp_roll_z, 1e-6)) * last_roll_meas
                        + x_sign * 0.65 * yaw_cmd
                    )
                else:
                    u_sw = (phi - duty_factor) / (1.0 - duty_factor)
                    # Cubic Hermite swing trajectory with ground-speed matching at lift-off & TD
                    u2 = u_sw * u_sw
                    u3 = u2 * u_sw
                    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                    h10 = u3 - 2.0 * u2 + u_sw
                    h01 = -2.0 * u3 + 3.0 * u2
                    h11 = u3 - u2
                    m_vel = -0.55 * v_st_nom * t_sw
                    x_des = h00 * x_lo + h10 * m_vel + h01 * x_td + h11 * m_vel

                    # Fast-rising plateau swing arc clears vertical step risers BEFORE forward sweep
                    # (`quad_step_clearance_certified`)
                    s_xy = 0.5 * (1.0 - math.cos(math.pi * u_sw))
                    h_base = h_start + (h_end - h_start) * s_xy
                    clear_h = swing_lift + step_clear_margin + k_step_lift * dh_step
                    clear_h = max(0.014, min(0.165, clear_h))
                    lift_env = math.sin(math.pi * u_sw) ** 0.45
                    z_foot_w_des = (
                        h_base + (h_peak - h_base) * lift_env + clear_h * lift_env + FOOT_RADIUS
                    )
                    z_des = max(-0.37, min(-0.135, z_foot_w_des - z_hip_est))

                    y_place = k_cp_lat * last_vy_meas - x_sign * k_yaw_steer * max(
                        -0.40, min(0.40, last_yaw_meas)
                    )
                    q_abd_des = math.atan2(y_place, max(0.20, z_stand))

                q_abd_des = max(-0.42, min(0.42, q_abd_des))
                q_hip_des, q_knee_des = _solve_leg_ik(x_des, z_des)

                # Smooth target filter eliminates discontinuous phase-boundary torque spikes
                qf = q_cmd_filt[leg]
                qf[0] += alpha_filt * (q_abd_des - qf[0])
                qf[1] += alpha_filt * (q_hip_des - qf[1])
                qf[2] += alpha_filt * (q_knee_des - qf[2])

                q_a = float(data.qpos[qpos_adr[f"{leg}_abd"]])
                dq_a = float(data.qvel[dof_adr[f"{leg}_abd"]])
                q_h = float(data.qpos[qpos_adr[f"{leg}_hip"]])
                dq_h = float(data.qvel[dof_adr[f"{leg}_hip"]])
                q_k = float(data.qpos[qpos_adr[f"{leg}_knee"]])
                dq_k = float(data.qvel[dof_adr[f"{leg}_knee"]])

                c_bo = blackout_damp if in_blackout else 0.0
                tau_a = kp_abd * (qf[0] - q_a) - (kd_abd + 0.55 * c_bo) * dq_a
                tau_h = kp_hip * (qf[1] - q_h) - (kd_hip + 0.70 * c_bo) * dq_h
                tau_k = kp_knee * (qf[2] - q_k) - (kd_knee + 0.70 * c_bo) * dq_k

                tau_a = max(-MAX_ABD_TORQUE, min(MAX_ABD_TORQUE, tau_a))
                tau_h = max(-MAX_HIP_TORQUE, min(MAX_HIP_TORQUE, tau_h))
                tau_k = max(-MAX_KNEE_TORQUE, min(MAX_KNEE_TORQUE, tau_k))
                peak_torque_ratio = max(
                    peak_torque_ratio,
                    abs(tau_a) / MAX_ABD_TORQUE,
                    abs(tau_h) / MAX_HIP_TORQUE,
                    abs(tau_k) / MAX_KNEE_TORQUE,
                )

                base_act = leg_idx * 3
                data.ctrl[base_act + 0] = tau_a
                data.ctrl[base_act + 1] = tau_h
                data.ctrl[base_act + 2] = tau_k

                active_work += (
                    max(0.0, tau_a * dq_a) + max(0.0, tau_h * dq_h) + max(0.0, tau_k * dq_k)
                ) * dt

            mujoco.mj_step(model, data)

            if step % 4 == 0:
                skidded = False
                for c_idx in range(data.ncon):
                    con = data.contact[c_idx]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 in foot_geom_set:
                        foot_id, other_id = g1, g2
                    elif g2 in foot_geom_set:
                        foot_id, other_id = g2, g1
                    else:
                        continue
                    f_con = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(model, data, c_idx, f_con)
                    fn_c = abs(float(f_con[0]))
                    if fn_c <= 5.0:
                        continue
                    mujoco.mj_objectVelocity(
                        model, data, mujoco.mjtObj.mjOBJ_GEOM, foot_id, vel6, 0
                    )
                    if other_id in tile_id_set and abs(float(con.frame[0])) > 0.68 and fn_c > 12.0:
                        if float(vel6[3]) > 0.15:
                            toe_stubs += 1
                    if not skidded:
                        r_rel = con.pos - data.geom_xpos[foot_id]
                        v_patch = vel6[3:6] + np.cross(vel6[0:3], r_rel)
                        if math.hypot(float(v_patch[0]), float(v_patch[1])) > 0.16:
                            skidded = True
                if skidded:
                    slip_steps += 1

            stride_steps = max(1, int(1.0 / (trot_freq * dt)))
            if step > 0 and step % stride_steps == 0:
                stride_e = 0.5 * (roll**2 + pitch**2 + yaw**2 + 0.08 * (wx**2 + wy**2 + wz**2))
                stride_energies.append(stride_e)

            trunk_z = float(data.qpos[2])
            if trunk_z < 0.15 or abs(roll) > 0.72 or abs(pitch) > 0.72 or abs(yaw) > 0.85:
                fell = True
                break

        forward_x = float(data.qpos[0])
        dist = max(0.30, forward_x)
        cot = active_work / (total_mass * GRAVITY * dist)
        poincare_ratio = (
            stride_energies[-1] / max(stride_energies[0], 1e-6)
            if len(stride_energies) >= 2
            else 1.0
        )
        return {
            "survived": not fell,
            "forward_x_m": forward_x,
            "cot": cot,
            "peak_torque_ratio": peak_torque_ratio,
            "peak_roll_deg": math.degrees(peak_roll_rad),
            "peak_pitch_deg": math.degrees(peak_pitch_rad),
            "peak_yaw_deg": math.degrees(peak_yaw_rad),
            "slip_steps": slip_steps,
            "toe_stubs": toe_stubs,
            "poincare_ratio": min(poincare_ratio, 10.0),
            "lateral_drift_m": abs(float(data.qpos[1])),
            "eps_z_mm": eps_z * 1000.0,
        }
    finally:
        model.body_mass[:] = orig_body_mass
        model.body_inertia[:] = orig_body_inertia
        model.body_pos[:] = orig_body_pos
        model.geom_pos[:] = orig_geom_pos
        model.geom_friction[:] = orig_geom_friction
        model.jnt_stiffness[:] = orig_jnt_stiff
        model.dof_damping[:] = orig_dof_damp
        model.opt.gravity[:] = orig_gravity


def evaluate_quadruped3d_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 20,
    seed: int = 0,
    mu_range: tuple[float, float] = (0.48, 0.92),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.075,
    lat_push_max_n: float = 42.0,
    sag_push_max_n: float = 24.0,
    yaw_push_max_nm: float = 7.5,
    slope_roll_max: float = 0.065,
    step_height_max: float = 0.052,
    raw_z_err_max: float = 0.022,
    blackout_dur_s: float = 0.26,
) -> dict[str, Any]:
    """Run batched 12-DOF quadruped diagonal-trot episodes over uneven terrain + GCT drift."""
    merged = {**DEFAULT_RIGID_QUADRUPED3D_BASELINE, **cfg}
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    rng = np.random.default_rng(seed)
    episodes = [
        _simulate_quadruped3d_episode(
            model,
            cfg=merged,
            rng=rng,
            mu_range=mu_range,
            payload_range=payload_range,
            drift_max=drift_max,
            lat_push_max_n=lat_push_max_n,
            sag_push_max_n=sag_push_max_n,
            yaw_push_max_nm=yaw_push_max_nm,
            slope_roll_max=slope_roll_max,
            step_height_max=step_height_max,
            raw_z_err_max=raw_z_err_max,
            blackout_dur_s=blackout_dur_s,
        )
        for _ in range(n_episodes)
    ]
    surv = sum(1 for e in episodes if e["survived"]) / n_episodes
    mean_forward_x = float(np.mean([e["forward_x_m"] for e in episodes]))
    min_forward_x = float(np.min([e["forward_x_m"] for e in episodes]))
    mean_cot = float(np.mean([e["cot"] for e in episodes]))
    max_torque_ratio = float(np.max([e["peak_torque_ratio"] for e in episodes]))
    med_peak_roll_deg = float(np.median([e["peak_roll_deg"] for e in episodes]))
    med_peak_pitch_deg = float(np.median([e["peak_pitch_deg"] for e in episodes]))
    med_peak_yaw_deg = float(np.median([e["peak_yaw_deg"] for e in episodes]))
    total_slip = int(sum(e["slip_steps"] for e in episodes))
    mean_slip_per_ep = total_slip / n_episodes
    total_toe_stubs = int(sum(e["toe_stubs"] for e in episodes))
    med_poincare = float(np.median([e["poincare_ratio"] for e in episodes]))
    mean_eps_z_mm = float(np.mean([e["eps_z_mm"] for e in episodes]))

    physical_ok = (
        4.5 <= float(merged.get("m_trunk", 7.2)) <= 11.0
        and 0.7 <= float(merged.get("m_leg", 1.2)) <= 2.2
        and 0.16 <= float(merged.get("half_length", 0.21)) <= 0.28
        and 0.095 <= float(merged.get("half_width", 0.125)) <= 0.185
        and 0.25 <= float(merged.get("z_stand", 0.32)) <= 0.365
        and float(merged.get("s_floor", 0.20)) >= 0.05
    )
    passed = bool(
        physical_ok
        and surv >= 0.80
        and mean_forward_x >= 2.00
        and med_peak_yaw_deg <= 25.0
        and mean_cot < 2.00
        and max_torque_ratio <= 1.0
    )
    score = (
        160.0 * surv
        + (20.0 if surv >= 1.0 else 0.0)
        + 16.0 * min(mean_forward_x, 4.5)
        + 30.0 / (0.25 + mean_cot)
        + 14.0 / (0.6 + med_poincare)
        - 10.0 * max_torque_ratio
        - 0.40 * med_peak_yaw_deg
        - 0.015 * mean_slip_per_ep
        - 1.5 * (total_toe_stubs / n_episodes)
    )
    if not passed:
        score = min(score, 45.0)

    return {
        "n_episodes": n_episodes,
        "survival_rate": round(surv, 4),
        "recovery_rate": round(surv, 4),
        "mean_forward_x_m": round(mean_forward_x, 3),
        "min_forward_x_m": round(min_forward_x, 3),
        "mean_cot": round(mean_cot, 4),
        "cost_of_transport": round(mean_cot, 4),
        "max_torque_ratio": round(max_torque_ratio, 4),
        "median_peak_roll_deg": round(med_peak_roll_deg, 2),
        "median_peak_pitch_deg": round(med_peak_pitch_deg, 2),
        "median_peak_yaw_deg": round(med_peak_yaw_deg, 2),
        "total_slip_steps": total_slip,
        "mean_slip_per_ep": round(mean_slip_per_ep, 2),
        "total_toe_stubs": total_toe_stubs,
        "mean_eps_z_mm": round(mean_eps_z_mm, 2),
        "friction_violations": total_slip,
        "median_poincare_ratio": round(med_poincare, 4),
        "passed": passed,
        "score": round(score, 2),
    }


def simulate_quadruped3d_mujoco(cfg: dict[str, float], *, n_episodes: int = 20) -> dict[str, Any]:
    """Standard MAP-Elites falsifier entrypoint for `--track quadruped3d`."""
    return evaluate_quadruped3d_mujoco(cfg, n_episodes=n_episodes, seed=0)


def run_adversarial_suite(cfg: dict[str, float], *, n_episodes: int = 24) -> dict[str, Any]:
    """Adversarial quadruped3d suite: 6.8 cm uneven steps, strong pushes/yaw kicks, blackout."""
    return evaluate_quadruped3d_mujoco(
        cfg,
        n_episodes=n_episodes,
        seed=42,
        mu_range=(0.42, 0.95),
        payload_range=(0.80, 1.20),
        drift_max=0.095,
        lat_push_max_n=58.0,
        sag_push_max_n=32.0,
        yaw_push_max_nm=10.5,
        slope_roll_max=0.085,
        step_height_max=0.068,
        raw_z_err_max=0.028,
        blackout_dur_s=0.34,
    )


def benchmark_quadruped3d_mujoco_ablation(n_episodes: int = 16) -> list[dict[str, Any]]:
    """Compare rigid unpatched baseline vs. unpatched GCT vs. Verified-GCT quadruped trot."""
    suites = [
        ("rigid_unpatched_quad_trot", DEFAULT_RIGID_QUADRUPED3D_BASELINE),
        (
            "unpatched_gct_quad_trot",
            {
                **VERIFIED_COMPLIANT_QUADRUPED3D_SEED,
                "s_floor": 0.20,
                "use_spatial_rope": 0.0,
                "step_clear_margin": 0.002,
                "swing_lift": 0.026,
            },
        ),
        ("verified_gct_quadruped3d_seed", VERIFIED_COMPLIANT_QUADRUPED3D_SEED),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in suites:
        res = evaluate_quadruped3d_mujoco(cfg, n_episodes=n_episodes, seed=0)
        rows.append({"config": name, **res})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Real MuJoCo 4.1 12-DOF quadruped diagonal-trot + Verified-GCT falsifier"
    )
    parser.add_argument("config_json", nargs="?", default=None)
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.config_json is not None:
        cfg = json.loads(args.config_json)
        res = (
            run_adversarial_suite(cfg)
            if args.adversarial
            else simulate_quadruped3d_mujoco(cfg, n_episodes=args.episodes)
        )
        print(json.dumps(res))
        return

    rows = benchmark_quadruped3d_mujoco_ablation(n_episodes=args.episodes)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<30} surv={r['survival_rate']:.3f} | x={r['mean_forward_x_m']:>5.2f}m | "
            f"CoT={r['mean_cot']:.4f} | yaw={r['median_peak_yaw_deg']:>4.1f}deg | "
            f"stubs={r['total_toe_stubs']:>3d} | eps_z={r['mean_eps_z_mm']:>4.1f}mm | "
            f"tau={r['max_torque_ratio']:.2f} | pass={str(r['passed']):<5} | score={r['score']:.2f}"
        )


if __name__ == "__main__":
    main()
