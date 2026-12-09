"""Real MuJoCo 4.1 closed-loop 3D perception -> 12-DOF forward walking falsifier.

Evaluates a true 6-DOF free-floating 12-DOF-leg 3D walking biped
(`assets/biped_3d_walk.xml`: hip_yaw, hip_roll, hip_pitch, knee, ankle_pitch,
ankle_roll x 2) traversing 12 randomized 3D uneven terrain step tiles along +X
under:
  - True forward walking progress gate (`mean_forward_x >= 1.50 m` over 5.0 s)
  - Yaw torque disturbance impulses + lateral & sagittal torso pushes
  - Cross-slope gravity camber, payload mass scaling, and paired floor/tile/foot friction
  - Verified-GCT perception coupling: `s_floor` caps elevation drift `eps_z` under
    near-wall anchor scale degeneracy; `use_spatial_rope` prevents temporal drift
    growth; `k_window` & `compact_bank_cap` set closed-loop observation latency
  - Mid-walk 3-axis perception/IMU blackout windows
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from falsify_biped3d_mujoco import _quat_to_euler_zyx, _soft_deadband

MODEL_XML = Path(__file__).resolve().parent / "assets" / "biped_3d_walk.xml"
GRAVITY = 9.81
N_TILES = 12
TILE_X0 = 0.55
TILE_STRIDE = 0.36
TILE_HALF_X = 0.18
TILE_HALF_Z = 0.03

MAX_HIP_YAW_TORQUE = 18.0
MAX_HIP_ROLL_TORQUE = 28.0
MAX_HIP_PITCH_TORQUE = 42.0
MAX_KNEE_TORQUE = 36.0
MAX_ANKLE_PITCH_TORQUE = 22.0
MAX_ANKLE_ROLL_TORQUE = 14.0

DEFAULT_RIGID_COUPLED3D_BASELINE: dict[str, float] = {
    # Verified-GCT perception parameters (unpatched baseline: low s_floor, temporal RoPE)
    "k_window": 16.0,
    "compact_bank_cap": 256.0,
    "s_floor": 0.20,
    "use_spatial_rope": 0.0,
    # 3D biped morphology
    "m_torso": 4.2,
    "m_leg": 1.7,
    "l_leg": 0.86,
    "l_torso": 0.36,
    "hip_half_width": 0.10,
    "foot_half_width": 0.055,
    "foot_half_length": 0.13,
    "i_roll": 0.24,
    "i_pitch": 0.26,
    "i_yaw": 0.14,
    # Passive compliance (rigid baseline = zero passive elastic tendons)
    "k_hip_yaw": 0.0,
    "k_hip_roll": 0.0,
    "k_hip_pitch": 0.0,
    "k_knee": 0.0,
    "k_bi": 0.0,
    "c_pas": 0.15,
    "ankle_pitch_stiff": 18.0,
    "ankle_pitch_damp": 4.0,
    "ankle_roll_stiff": 50.0,
    "ankle_roll_damp": 8.0,
    # Active 3D walking PD + yaw stabilization (unpatched baseline lacks yaw cone cap)
    "kp_yaw": 45.0,
    "kd_yaw": 5.0,
    "tau_yaw_cap": 18.0,
    "yaw_sw_align": 0.0,
    "k_yaw_steer": 0.0,
    "kp_roll": 90.0,
    "kd_roll": 9.0,
    "kp_pitch": 95.0,
    "kd_pitch": 10.0,
    "kp_knee": 80.0,
    "kd_knee": 6.5,
    "kp_ankle_pitch": 26.0,
    "kd_ankle_pitch": 3.0,
    "kp_ankle_roll": 24.0,
    "kd_ankle_roll": 3.0,
    "ankle_deadband": 0.0,
    # Adaptive 3-axis perception-drift scheduling + blackout damping (off in baseline)
    "adaptive_beta_roll": 0.0,
    "adaptive_beta_pitch": 0.0,
    "adaptive_beta_yaw": 0.0,
    "blackout_damp": 0.0,
    "pitch_blackout_gain": 0.0,
    # Forward 3D walking gait & terrain clearance parameters
    "v_target": 0.60,
    "gait_amp": 0.36,
    "gait_freq": 1.80,
    "roll_sway_amp": 0.035,
    "pitch_lean_ref": 0.10,
    "ankle_pushoff": 7.0,
    "swing_knee_lift": 0.42,
    "k_step_lift": 5.0,
    "step_clear_margin": 0.002,
    "k_cp_sag": 0.50,
    "k_cp_lat": 0.32,
    "k_retract": 0.0,
}

# Verified-GCT + compliant adaptive baseline used for ablation comparison
VERIFIED_COMPLIANT_COUPLED3D_SEED: dict[str, float] = {
    **DEFAULT_RIGID_COUPLED3D_BASELINE,
    "k_window": 8.0,
    "compact_bank_cap": 128.0,
    "s_floor": 1.0,
    "use_spatial_rope": 1.0,
    "hip_half_width": 0.10,
    "foot_half_width": 0.056,
    "foot_half_length": 0.132,
    "k_hip_yaw": 0.0,
    "k_hip_roll": 2.0,
    "k_hip_pitch": 0.0,
    "k_knee": 2.0,
    "k_bi": 0.0,
    "c_pas": 0.2,
    "ankle_pitch_stiff": 14.0,
    "ankle_pitch_damp": 3.5,
    "ankle_roll_stiff": 50.0,
    "ankle_roll_damp": 8.0,
    "kp_yaw": 40.0,
    "kd_yaw": 5.5,
    "tau_yaw_cap": 12.0,
    "yaw_sw_align": 0.0,
    "k_yaw_steer": 0.0,
    "kp_roll": 88.0,
    "kd_roll": 9.0,
    "kp_pitch": 95.0,
    "kd_pitch": 10.0,
    "kp_knee": 85.0,
    "kd_knee": 7.0,
    "kp_ankle_pitch": 28.0,
    "kd_ankle_pitch": 3.0,
    "kp_ankle_roll": 24.0,
    "kd_ankle_roll": 3.0,
    "ankle_deadband": 0.0,
    "adaptive_beta_roll": 2.2,
    "adaptive_beta_pitch": 2.2,
    "adaptive_beta_yaw": 2.0,
    "blackout_damp": 6.5,
    "pitch_blackout_gain": 0.5,
    "v_target": 0.55,
    "gait_amp": 0.40,
    "gait_freq": 2.00,
    "roll_sway_amp": 0.032,
    "pitch_lean_ref": 0.075,
    "ankle_pushoff": 6.0,
    "swing_knee_lift": 0.50,
    "k_step_lift": 8.0,
    "step_clear_margin": 0.020,
    "k_cp_sag": 0.55,
    "k_cp_lat": 0.36,
    "k_retract": 0.0,
}


def _terrain_height_at(x: float, tile_heights: np.ndarray) -> float:
    """Return exact physical terrain elevation at world x across the 12 step tiles."""
    if x < TILE_X0 - TILE_HALF_X:
        return 0.0
    idx = int(math.floor((x - (TILE_X0 - TILE_HALF_X)) / TILE_STRIDE))
    if 0 <= idx < len(tile_heights):
        return float(tile_heights[idx])
    return 0.0


def _compute_gct_perception_profile(
    cfg: dict[str, float],
    *,
    anchor_scale_ep: float,
    raw_z_err: float,
) -> tuple[float, int, float, float]:
    """Map Lean-declared Verified-GCT parameters to physical perception metrics.

    Returns:
      - eps_z: effective step-elevation error bound (m) via `floored_scale_elevation_error_bound`
      - obs_hold_steps: perception hold ticks via `ring_bank_bounded_perception_latency`
      - drift_time_growth: temporal RoPE drift rate (0 when `use_spatial_rope >= 0.5`)
      - vo_scale_factor: visual-odometry pose drift amplification under near-wall scale collapse
    """
    s_floor = float(np.clip(cfg.get("s_floor", 0.20), 0.05, 2.0))
    k_window = int(np.clip(round(cfg.get("k_window", 16.0)), 2, 64))
    bank_cap = int(np.clip(round(cfg.get("compact_bank_cap", 256.0)), 16, 1024))
    use_spatial_rope = float(cfg.get("use_spatial_rope", 0.0)) >= 0.5

    eff_scale = max(s_floor, anchor_scale_ep)
    # Very narrow windows (< 4) lose geometric parallax baseline and inflate depth residual
    window_penalty = 1.0 + max(0.0, 4.0 - float(k_window)) * 0.25
    eps_z = (raw_z_err / eff_scale) * window_penalty

    # Near-wall scale collapse (eff_scale << 1.0) amplifies VO pose drift proportionally
    vo_scale_factor = (1.0 / min(1.0, eff_scale)) * window_penalty

    # Constant-memory KV budget -> bounded inference latency in 2 ms simulation ticks
    kv_tokens = (2 + k_window) * 16 + bank_cap
    obs_hold_steps = max(1, int(1 + kv_tokens // 140))

    drift_time_growth = 0.0 if use_spatial_rope else 0.22
    return eps_z, obs_hold_steps, drift_time_growth, vo_scale_factor


def _simulate_coupled3d_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
    rng: np.random.Generator,
    duration_s: float = 5.0,
    mu_range: tuple[float, float] = (0.48, 0.92),
    payload_range: tuple[float, float] = (0.88, 1.12),
    drift_max: float = 0.045,
    lat_push_max_n: float = 10.0,
    sag_push_max_n: float = 8.0,
    yaw_push_max_nm: float = 1.8,
    slope_roll_max: float = 0.025,
    step_height_max: float = 0.026,
    raw_z_err_max: float = 0.014,
    blackout_dur_s: float = 0.22,
) -> dict[str, Any]:
    """Run one 5.0 s 12-DOF forward 3D walking episode over uneven 3D step tiles."""
    data = mujoco.MjData(model)

    mu = float(rng.uniform(*mu_range))
    payload_scale = float(rng.uniform(*payload_range))
    eps_roll_0 = float(rng.uniform(0.0, drift_max))
    eps_pitch_0 = float(rng.uniform(0.0, drift_max))
    eps_yaw_0 = float(rng.uniform(0.0, 0.85 * drift_max))
    slope_roll = float(rng.uniform(-slope_roll_max, slope_roll_max))

    anchor_scale_ep = float(rng.uniform(0.22, 0.95))
    raw_z_err = float(rng.uniform(0.0, raw_z_err_max)) if raw_z_err_max > 0.0 else 0.0
    eps_z, obs_hold_steps, drift_time_growth, vo_scale_factor = _compute_gct_perception_profile(
        cfg,
        anchor_scale_ep=anchor_scale_ep,
        raw_z_err=raw_z_err,
    )

    # Randomized 3D uneven terrain tiles (strictly bounded step-ups/step-downs)
    tile_heights = rng.uniform(0.0, step_height_max, size=N_TILES)
    # Keep first tile gentle so robot accelerates cleanly onto the uneven course
    tile_heights[0] *= 0.6

    push_t0 = float(rng.uniform(0.95, 2.85))
    push_dur = 0.14
    push_fx = float(rng.uniform(-sag_push_max_n, sag_push_max_n))
    push_fy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.40 * lat_push_max_n, lat_push_max_n))

    yaw_push_t0 = float(rng.uniform(1.30, 3.60))
    yaw_push_dur = 0.16
    push_tz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * yaw_push_max_nm, yaw_push_max_nm))

    blackout_t0 = float(rng.uniform(1.60, 3.50))
    blackout_t1 = blackout_t0 + blackout_dur_s

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    tile_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tile_{k}") for k in range(N_TILES)
    ]
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    l_hip_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hip_yaw_body")
    r_hip_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hip_yaw_body")
    l_thigh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_thigh")
    l_shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shin")
    r_thigh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_thigh")
    r_shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shin")
    l_foot_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
    r_foot_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")

    jnt_names = [
        "left_hip_yaw",
        "left_hip_roll",
        "left_hip_pitch",
        "left_knee",
        "left_ankle_pitch",
        "left_ankle_roll",
        "right_hip_yaw",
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
    orig_geom_pos = model.geom_pos.copy()
    orig_geom_size = model.geom_size.copy()
    orig_geom_friction = model.geom_friction.copy()
    orig_jnt_stiff = model.jnt_stiffness.copy()
    orig_dof_damp = model.dof_damping.copy()
    orig_gravity = model.opt.gravity.copy()

    m_torso = float(np.clip(cfg.get("m_torso", 4.2), 2.5, 6.5))
    m_leg = float(np.clip(cfg.get("m_leg", 1.7), 1.0, 3.0))
    hip_hw = float(np.clip(cfg.get("hip_half_width", 0.105), 0.080, 0.165))
    foot_hw = float(np.clip(cfg.get("foot_half_width", 0.055), 0.042, 0.085))
    foot_hl = float(np.clip(cfg.get("foot_half_length", 0.13), 0.10, 0.17))

    ankle_p_stiff = float(np.clip(cfg.get("ankle_pitch_stiff", 80.0), 15.0, 240.0))
    ankle_p_damp = float(np.clip(cfg.get("ankle_pitch_damp", 12.0), 1.5, 45.0))
    ankle_r_stiff = float(np.clip(cfg.get("ankle_roll_stiff", 45.0), 10.0, 180.0))
    ankle_r_damp = float(np.clip(cfg.get("ankle_roll_damp", 8.0), 1.0, 35.0))

    thigh_frac = 1.25 / 1.70
    shin_frac = 0.45 / 1.70

    # Apply exact friction across floor, every terrain tile, and both feet
    model.geom_friction[floor_id, 0] = mu
    model.geom_friction[l_foot_geom, 0] = mu
    model.geom_friction[r_foot_geom, 0] = mu
    for tid, h_tile in zip(tile_ids, tile_heights, strict=True):
        model.geom_friction[tid, 0] = mu
        model.geom_pos[tid, 2] = float(h_tile) - TILE_HALF_Z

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
        model.jnt_stiffness[jnt_ids[f"{side}_ankle_pitch"]] = ankle_p_stiff
        model.dof_damping[dof_adr[f"{side}_ankle_pitch"]] = ankle_p_damp
        model.jnt_stiffness[jnt_ids[f"{side}_ankle_roll"]] = ankle_r_stiff
        model.dof_damping[dof_adr[f"{side}_ankle_roll"]] = ankle_r_damp

    mujoco.mj_setConst(model, data)

    try:
        init_roll = float(rng.uniform(-0.04, 0.04))
        init_pitch = float(rng.uniform(-0.03, 0.06))
        init_yaw = float(rng.uniform(-0.05, 0.05))
        cy, sy = math.cos(0.5 * init_yaw), math.sin(0.5 * init_yaw)
        cp, sp = math.cos(0.5 * init_pitch), math.sin(0.5 * init_pitch)
        cr, sr = math.cos(0.5 * init_roll), math.sin(0.5 * init_roll)

        q_k0 = 0.22
        q_hp0 = -0.5 * q_k0
        data.qpos[0:3] = [0.0, 0.0, 0.882]
        data.qpos[3:7] = [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
        data.qpos[qpos_adr["left_hip_yaw"]] = 0.0
        data.qpos[qpos_adr["left_hip_roll"]] = 0.0
        data.qpos[qpos_adr["left_hip_pitch"]] = q_hp0
        data.qpos[qpos_adr["left_knee"]] = q_k0
        data.qpos[qpos_adr["left_ankle_pitch"]] = -0.5 * q_k0
        data.qpos[qpos_adr["left_ankle_roll"]] = 0.0
        data.qpos[qpos_adr["right_hip_yaw"]] = 0.0
        data.qpos[qpos_adr["right_hip_roll"]] = 0.0
        data.qpos[qpos_adr["right_hip_pitch"]] = q_hp0
        data.qpos[qpos_adr["right_knee"]] = q_k0
        data.qpos[qpos_adr["right_ankle_pitch"]] = -0.5 * q_k0
        data.qpos[qpos_adr["right_ankle_roll"]] = 0.0

        data.qvel[0] = float(rng.uniform(0.38, 0.48))
        data.qvel[1] = float(rng.uniform(-0.04, 0.04))
        data.qvel[3] = float(rng.uniform(-0.06, 0.06))
        data.qvel[4] = float(rng.uniform(-0.06, 0.06))
        data.qvel[5] = float(rng.uniform(-0.08, 0.08))
        mujoco.mj_forward(model, data)

        k_hip_yaw = max(0.0, float(cfg.get("k_hip_yaw", 0.0)))
        k_hip_roll = max(0.0, float(cfg.get("k_hip_roll", 0.0)))
        k_hip_pitch = max(0.0, float(cfg.get("k_hip_pitch", 0.0)))
        k_knee = max(0.0, float(cfg.get("k_knee", 0.0)))
        k_bi = max(0.0, float(cfg.get("k_bi", 0.0)))
        c_pas = max(0.0, float(cfg.get("c_pas", 0.20)))

        kp_yaw_0 = max(0.0, float(cfg.get("kp_yaw", 45.0)))
        kd_yaw = max(0.0, float(cfg.get("kd_yaw", 5.0)))
        tau_yaw_cap = float(np.clip(cfg.get("tau_yaw_cap", 18.0), 1.5, MAX_HIP_YAW_TORQUE))
        yaw_sw_align = float(np.clip(cfg.get("yaw_sw_align", 0.0), 0.0, 1.0))
        k_yaw_steer = float(np.clip(cfg.get("k_yaw_steer", 0.0), -0.6, 0.6))
        kp_roll_0 = max(0.0, float(cfg.get("kp_roll", 85.0)))
        kd_roll = max(0.0, float(cfg.get("kd_roll", 7.5)))
        kp_pitch_0 = max(0.0, float(cfg.get("kp_pitch", 85.0)))
        kd_pitch = max(0.0, float(cfg.get("kd_pitch", 7.5)))
        kp_knee_0 = max(0.0, float(cfg.get("kp_knee", 65.0)))
        kd_knee = max(0.0, float(cfg.get("kd_knee", 5.5)))
        kp_ap_0 = max(0.0, float(cfg.get("kp_ankle_pitch", 0.0)))
        kd_ap = max(0.0, float(cfg.get("kd_ankle_pitch", 0.0)))
        kp_ar_0 = max(0.0, float(cfg.get("kp_ankle_roll", 0.0)))
        kd_ar = max(0.0, float(cfg.get("kd_ankle_roll", 0.0)))

        beta_roll = max(0.0, float(cfg.get("adaptive_beta_roll", 0.0)))
        beta_pitch = max(0.0, float(cfg.get("adaptive_beta_pitch", 0.0)))
        beta_yaw = max(0.0, float(cfg.get("adaptive_beta_yaw", 0.0)))
        blackout_damp = max(0.0, float(cfg.get("blackout_damp", 0.0)))
        pitch_blackout_gain = float(np.clip(cfg.get("pitch_blackout_gain", 0.0), 0.0, 2.0))

        v_target = float(np.clip(cfg.get("v_target", 0.48), 0.20, 0.90))
        gait_amp = float(np.clip(cfg.get("gait_amp", 0.22), 0.06, 0.48))
        gait_freq = float(np.clip(cfg.get("gait_freq", 1.55), 0.70, 2.80))
        roll_sway_amp = float(np.clip(cfg.get("roll_sway_amp", 0.045), 0.0, 0.16))
        pitch_lean_ref = float(np.clip(cfg.get("pitch_lean_ref", 0.05), 0.0, 0.16))
        ankle_pushoff = float(np.clip(cfg.get("ankle_pushoff", 6.0), 0.0, 20.0))
        swing_knee_lift = float(np.clip(cfg.get("swing_knee_lift", 0.30), 0.08, 0.75))
        k_step_lift = float(np.clip(cfg.get("k_step_lift", 4.0), 0.0, 14.0))
        step_clear_margin = float(np.clip(cfg.get("step_clear_margin", 0.004), 0.0, 0.06))
        k_cp_sag = float(np.clip(cfg.get("k_cp_sag", 0.22), 0.0, 0.85))
        k_cp_lat = float(np.clip(cfg.get("k_cp_lat", 0.20), 0.0, 0.85))
        k_retract = float(np.clip(cfg.get("k_retract", 0.0), 0.0, 1.5))
        ankle_deadband = float(np.clip(cfg.get("ankle_deadband", 0.0), 0.0, 0.25))
        l_leg = float(np.clip(cfg.get("l_leg", 0.86), 0.70, 1.05))

        dt = float(model.opt.timestep)
        n_steps = int(duration_s / dt)
        total_mass = float(np.sum(model.body_mass))

        ctrl_limits = np.array(
            [
                MAX_HIP_YAW_TORQUE,
                MAX_HIP_ROLL_TORQUE,
                MAX_HIP_PITCH_TORQUE,
                MAX_KNEE_TORQUE,
                MAX_ANKLE_PITCH_TORQUE,
                MAX_ANKLE_ROLL_TORQUE,
                MAX_HIP_YAW_TORQUE,
                MAX_HIP_ROLL_TORQUE,
                MAX_HIP_PITCH_TORQUE,
                MAX_KNEE_TORQUE,
                MAX_ANKLE_PITCH_TORQUE,
                MAX_ANKLE_ROLL_TORQUE,
            ],
            dtype=np.float64,
        )

        active_work = 0.0
        peak_torque_ratio = 0.0
        peak_roll_rad = 0.0
        peak_pitch_rad = 0.0
        peak_yaw_rad = 0.0
        slip_steps = 0
        toe_stubs = 0
        fell = False
        stride_energies: list[float] = []

        last_obs_roll = init_roll
        last_obs_pitch = init_pitch
        last_obs_yaw = init_yaw
        last_wx = 0.0
        last_wy = 0.0
        last_wz = 0.0
        last_h_est = 0.0

        tile_id_set = set(tile_ids)

        for step in range(n_steps):
            t = step * dt
            phase = 2.0 * math.pi * gait_freq * t

            # Apply translational + yaw torque disturbance impulses
            data.xfrc_applied[torso_id, :] = 0.0
            if push_t0 <= t <= push_t0 + push_dur:
                data.xfrc_applied[torso_id, 0] = push_fx
                data.xfrc_applied[torso_id, 1] = push_fy
            if yaw_push_t0 <= t <= yaw_push_t0 + yaw_push_dur:
                data.xfrc_applied[torso_id, 5] = push_tz

            qw, qx, qy, qz = (
                float(data.qpos[3]),
                float(data.qpos[4]),
                float(data.qpos[5]),
                float(data.qpos[6]),
            )
            roll, pitch, yaw = _quat_to_euler_zyx(qw, qx, qy, qz)
            vx_w, vy_w = float(data.qvel[0]), float(data.qvel[1])
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            v_fwd = cos_y * vx_w + sin_y * vy_w
            v_lat = -sin_y * vx_w + cos_y * vy_w
            wx, wy, wz = float(data.qvel[3]), float(data.qvel[4]), float(data.qvel[5])

            peak_roll_rad = max(peak_roll_rad, abs(roll))
            peak_pitch_rad = max(peak_pitch_rad, abs(pitch))
            peak_yaw_rad = max(peak_yaw_rad, abs(yaw))

            q_ly = float(data.qpos[qpos_adr["left_hip_yaw"]])
            q_lr = float(data.qpos[qpos_adr["left_hip_roll"]])
            q_lp = float(data.qpos[qpos_adr["left_hip_pitch"]])
            q_lk = float(data.qpos[qpos_adr["left_knee"]])
            q_lap = float(data.qpos[qpos_adr["left_ankle_pitch"]])
            q_ry = float(data.qpos[qpos_adr["right_hip_yaw"]])
            q_rr = float(data.qpos[qpos_adr["right_hip_roll"]])
            q_rp = float(data.qpos[qpos_adr["right_hip_pitch"]])
            q_rk = float(data.qpos[qpos_adr["right_knee"]])
            q_rap = float(data.qpos[qpos_adr["right_ankle_pitch"]])

            dq_vec = np.array(
                [
                    float(data.qvel[dof_adr["left_hip_yaw"]]),
                    float(data.qvel[dof_adr["left_hip_roll"]]),
                    float(data.qvel[dof_adr["left_hip_pitch"]]),
                    float(data.qvel[dof_adr["left_knee"]]),
                    float(data.qvel[dof_adr["left_ankle_pitch"]]),
                    float(data.qvel[dof_adr["left_ankle_roll"]]),
                    float(data.qvel[dof_adr["right_hip_yaw"]]),
                    float(data.qvel[dof_adr["right_hip_roll"]]),
                    float(data.qvel[dof_adr["right_hip_pitch"]]),
                    float(data.qvel[dof_adr["right_knee"]]),
                    float(data.qvel[dof_adr["right_ankle_pitch"]]),
                    float(data.qvel[dof_adr["right_ankle_roll"]]),
                ],
                dtype=np.float64,
            )

            # Passive 3D hip-yaw, hip-roll, hip-pitch, knee, and biarticular tendons
            # centered at upright knee-flexed equilibrium (q_hp0, q_k0)
            tau_pas = np.array(
                [
                    -k_hip_yaw * q_ly - c_pas * dq_vec[0],
                    -k_hip_roll * q_lr - c_pas * dq_vec[1],
                    -k_hip_pitch * (q_lp - q_hp0)
                    - k_bi * ((q_lp - q_hp0) + (q_lk - q_k0))
                    - c_pas * dq_vec[2],
                    -k_knee * (q_lk - q_k0)
                    - k_bi * ((q_lp - q_hp0) + (q_lk - q_k0))
                    - c_pas * dq_vec[3],
                    0.0,
                    0.0,
                    -k_hip_yaw * q_ry - c_pas * dq_vec[6],
                    -k_hip_roll * q_rr - c_pas * dq_vec[7],
                    -k_hip_pitch * (q_rp - q_hp0)
                    - k_bi * ((q_rp - q_hp0) + (q_rk - q_k0))
                    - c_pas * dq_vec[8],
                    -k_knee * (q_rk - q_k0)
                    - k_bi * ((q_rp - q_hp0) + (q_rk - q_k0))
                    - c_pas * dq_vec[9],
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )

            # Time-varying effective drift: floored scale + Spatial-Grid RoPE keep VO drift
            # bounded (`floored_scale_elevation_error_bound`, Spatial-Grid RoPE invariance),
            # whereas unpatched GCT (`s_floor < 1`, temporal RoPE) amplifies drift near walls.
            latency_drift_scale = 1.0 + 0.08 * max(0, obs_hold_steps - 1)
            drift_scale = vo_scale_factor * (1.0 + drift_time_growth * t) * latency_drift_scale
            eps_roll = eps_roll_0 * drift_scale
            eps_pitch = eps_pitch_0 * drift_scale
            eps_yaw = eps_yaw_0 * drift_scale

            kp_roll = kp_roll_0 / (1.0 + beta_roll * eps_roll)
            kp_pitch = kp_pitch_0 / (1.0 + beta_pitch * eps_pitch)
            kp_knee = kp_knee_0 / (1.0 + beta_pitch * eps_pitch)
            kp_yaw = kp_yaw_0 / (1.0 + beta_yaw * eps_yaw)
            kp_ap = kp_ap_0 / (1.0 + beta_pitch * eps_pitch)
            kp_ar = kp_ar_0 / (1.0 + beta_roll * eps_roll)

            in_blackout = blackout_t0 <= t <= blackout_t1
            if not in_blackout:
                # High-rate onboard IMU (500 Hz outside blackout) tracks attitude + rates
                # corrupted by GCT visual-odometry drift; streaming 3D vision (`Verified-GCT`)
                # updates upcoming terrain elevation `last_h_est` every `obs_hold_steps` ticks
                # per `ring_bank_bounded_perception_latency`.
                last_obs_roll = roll + eps_roll * math.sin(1.7 * t + 0.9)
                last_obs_pitch = pitch + eps_pitch * math.sin(2.1 * t + 0.3)
                last_obs_yaw = yaw + eps_yaw * math.sin(1.3 * t + 0.5)
                last_wx, last_wy, last_wz = wx, wy, wz
                if step % obs_hold_steps == 0:
                    lookahead_x = float(data.qpos[0]) + 0.26 * cos_y
                    h_true = _terrain_height_at(lookahead_x, tile_heights)
                    last_h_est = max(0.0, h_true + eps_z * math.sin(2.9 * t + 0.7))

            # During a mid-walk perception/IMU blackout, external observations freeze;
            # 3-axis passive blackout dissipation (`passive_3axis_blackout_dissipates`)
            # attenuates stale-attitude gains and injects dissipative joint damping while
            # proprioceptive stepping continues safely without buckling the stance knee.
            bo_gain_scale = (
                1.0 / (1.0 + 0.14 * blackout_damp) if (in_blackout and blackout_damp > 0.0) else 1.0
            )
            bo_extra_damp = 0.35 * blackout_damp if (in_blackout and blackout_damp > 0.0) else 0.0
            bo_pitch_extra = bo_extra_damp * (1.0 + pitch_blackout_gain)

            # SIMBICON 3D forward walking FSM:
            # Half-cycle swing selection (`sin(phase) > 0` => left swings, right is stance).
            # Within each half-step `u in [0, 1]`, `lift_env = sin(pi * u)` lifts the swing
            # knee smoothly over perceived 3D terrain steps (`h_cmd = h_est + step_clear_margin`)
            # while the stance leg holds torso roll/pitch/yaw and propels CoM forward along +X.
            l_is_swing = math.sin(phase) > 0.0
            u = (phase % math.pi) / math.pi
            lift_env = math.sin(math.pi * u)

            # Terrain-aware swing clearance: h_cmd = h_est + step_clear_margin
            # (step_clearance_prevents_toe_stub)
            h_cmd = last_h_est + step_clear_margin
            step_lift = swing_knee_lift + k_step_lift * h_cmd

            v_err = v_fwd - v_target
            v_err_db = _soft_deadband(v_err, ankle_deadband)
            v_lat_db = _soft_deadband(v_lat, ankle_deadband)
            wy_db = _soft_deadband(last_wy, ankle_deadband)
            wx_db = _soft_deadband(last_wx, ankle_deadband)

            # Capture-point swing foot placement + ground-speed retraction near touchdown
            swing_hp_target = float(
                np.clip(-gait_amp - k_cp_sag * v_err - 0.42 * step_lift * lift_env, -0.95, 0.25)
            )
            swing_hr_target = float(np.clip(k_cp_lat * v_lat, -0.35, 0.35))
            dq_hp_retract = k_retract * max(0.0, u - 0.55) * (v_fwd / l_leg)
            dq_hr_retract = -k_retract * max(0.0, u - 0.55) * (v_lat / l_leg)

            kp_y_eff = kp_yaw * bo_gain_scale
            kp_r_eff = kp_roll * bo_gain_scale
            kp_p_eff = kp_pitch * bo_gain_scale

            act_list: list[float] = []
            for is_sw, sgn_lat, qy_s, qr_s, qp_s, qk_s, qap_s, qar_s, base_i in [
                (
                    l_is_swing,
                    1.0,
                    q_ly,
                    q_lr,
                    q_lp,
                    q_lk,
                    q_lap,
                    float(data.qpos[qpos_adr["left_ankle_roll"]]),
                    0,
                ),
                (
                    not l_is_swing,
                    -1.0,
                    q_ry,
                    q_rr,
                    q_rp,
                    q_rk,
                    q_rap,
                    float(data.qpos[qpos_adr["right_ankle_roll"]]),
                    6,
                ),
            ]:
                dqy_s = dq_vec[base_i + 0]
                dqr_s = dq_vec[base_i + 1]
                dqp_s = dq_vec[base_i + 2]
                dqk_s = dq_vec[base_i + 3]
                dqap_s = dq_vec[base_i + 4]
                dqar_s = dq_vec[base_i + 5]
                if is_sw:
                    # Swing leg: clear 3D steps, track capture point + differential yaw steering
                    swing_hp_leg = float(
                        np.clip(swing_hp_target + sgn_lat * k_yaw_steer * last_obs_yaw, -0.95, 0.25)
                    )
                    tau_y = (
                        -min(kp_y_eff, 28.0) * (qy_s + yaw_sw_align * last_obs_yaw)
                        - (0.70 * kd_yaw + bo_extra_damp) * dqy_s
                    )
                    tau_r = -0.75 * kp_r_eff * (
                        qr_s - (swing_hr_target + sgn_lat * roll_sway_amp * 1.2 * lift_env)
                    ) - (0.62 * kd_roll + bo_extra_damp) * (dqr_s - dq_hr_retract)
                    tau_p = -0.78 * kp_p_eff * (qp_s - swing_hp_leg) - (
                        0.60 * kd_pitch + bo_pitch_extra
                    ) * (dqp_s - dq_hp_retract)
                    tau_k = (
                        -0.80 * kp_knee * (qk_s - (q_k0 + step_lift * lift_env))
                        - (0.74 * kd_knee + bo_extra_damp) * dqk_s
                    )
                    qap_flat = -(last_obs_pitch + qp_s + qk_s) - 0.08 * lift_env
                    tau_ap = -25.0 * (qap_s - qap_flat) - (2.5 + 0.5 * bo_extra_damp) * dqap_s
                    tau_ar = -20.0 * (qar_s + last_obs_roll) - (2.0 + 0.5 * bo_extra_damp) * dqar_s
                else:
                    # Stance leg: stabilize 3D torso roll, pitch (lean forward), and cone-capped
                    # yaw heading (`yaw_friction_torque_cone_safe` prevents stance spin-out)
                    tau_y = float(
                        np.clip(
                            kp_y_eff * last_obs_yaw
                            + kd_yaw * last_wz
                            - 0.18 * kp_y_eff * qy_s
                            - (0.45 * kd_yaw + bo_extra_damp) * dqy_s,
                            -tau_yaw_cap,
                            tau_yaw_cap,
                        )
                    )
                    tau_r = (
                        kp_r_eff * (last_obs_roll - sgn_lat * roll_sway_amp)
                        + kd_roll * last_wx
                        - 0.17 * kp_r_eff * qr_s
                        - bo_extra_damp * dqr_s
                    )
                    tau_p = (
                        kp_p_eff * (last_obs_pitch - pitch_lean_ref)
                        + kd_pitch * last_wy
                        - bo_pitch_extra * dqp_s
                    )
                    tau_k = -kp_knee * (qk_s - q_k0) - (kd_knee + bo_extra_damp) * dqk_s
                    tau_ap = (
                        -ankle_pushoff * max(0.0, u - 0.35)
                        + kp_ap * v_err_db
                        + kd_ap * wy_db
                        - (3.0 + 0.5 * bo_extra_damp) * dqap_s
                    )
                    tau_ar = (
                        -kp_ar * v_lat_db + kd_ar * wx_db - (3.0 + 0.5 * bo_extra_damp) * dqar_s
                    )
                act_list.extend([tau_y, tau_r, tau_p, tau_k, tau_ap, tau_ar])

            act_vec = np.array(act_list, dtype=np.float64)

            act_vec = np.clip(act_vec, -ctrl_limits, ctrl_limits)
            data.ctrl[:] = np.clip(act_vec + tau_pas, -ctrl_limits, ctrl_limits)

            peak_torque_ratio = max(peak_torque_ratio, float(np.max(np.abs(act_vec) / ctrl_limits)))
            active_work += float(np.sum(np.abs(act_vec * dq_vec))) * dt

            mujoco.mj_step(model, data)

            # True contact-point foot-skid & uneven-terrain toe-stub telemetry after initial settle
            if t >= 0.12:
                skidded = False
                vel6 = np.zeros(6, dtype=np.float64)
                for c_idx in range(data.ncon):
                    con = data.contact[c_idx]
                    g1, g2 = con.geom1, con.geom2
                    if g1 in (l_foot_geom, r_foot_geom):
                        foot_id, other_id = g1, g2
                    elif g2 in (l_foot_geom, r_foot_geom):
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
                    # Detect horizontal riser impact (toe-stub) of a forward-moving swing foot
                    if other_id in tile_id_set and abs(float(con.frame[0])) > 0.72 and fn_c > 12.0:
                        if float(vel6[3]) > 0.15:
                            toe_stubs += 1
                    # Rigid-body contact-patch slip: v_patch = v_geom + omega x (p_con - p_geom)
                    if not skidded:
                        r_rel = con.pos - data.geom_xpos[foot_id]
                        v_patch = vel6[3:6] + np.cross(vel6[0:3], r_rel)
                        if math.hypot(float(v_patch[0]), float(v_patch[1])) > 0.12:
                            skidded = True
                if skidded:
                    slip_steps += 1

            stride_steps = max(1, int(1.0 / (gait_freq * dt)))
            if step > 0 and step % stride_steps == 0:
                stride_e = 0.5 * (
                    roll**2 + (pitch - pitch_lean_ref) ** 2 + yaw**2 + 0.1 * (wx**2 + wy**2 + wz**2)
                )
                stride_energies.append(stride_e)

            torso_z = float(data.qpos[2])
            if torso_z < 0.50 or abs(roll) > 0.65 or abs(pitch) > 0.72 or abs(yaw) > 0.78:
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
        model.geom_size[:] = orig_geom_size
        model.geom_friction[:] = orig_geom_friction
        model.jnt_stiffness[:] = orig_jnt_stiff
        model.dof_damping[:] = orig_dof_damp
        model.opt.gravity[:] = orig_gravity


def evaluate_coupled3d_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 20,
    seed: int = 0,
    mu_range: tuple[float, float] = (0.48, 0.92),
    payload_range: tuple[float, float] = (0.88, 1.12),
    drift_max: float = 0.045,
    lat_push_max_n: float = 10.0,
    sag_push_max_n: float = 8.0,
    yaw_push_max_nm: float = 1.8,
    slope_roll_max: float = 0.025,
    step_height_max: float = 0.026,
    raw_z_err_max: float = 0.014,
    blackout_dur_s: float = 0.22,
) -> dict[str, Any]:
    """Run batched 12-DOF forward 3D walking episodes over uneven terrain + GCT drift."""
    merged = {**DEFAULT_RIGID_COUPLED3D_BASELINE, **cfg}
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    rng = np.random.default_rng(seed)
    episodes = [
        _simulate_coupled3d_episode(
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
        float(merged.get("m_torso", 3.6)) >= 2.2
        and float(merged.get("m_leg", 1.7)) >= 1.0
        and 0.080 <= float(merged.get("hip_half_width", 0.105)) <= 0.165
        and 0.042 <= float(merged.get("foot_half_width", 0.055)) <= 0.085
        and 0.10 <= float(merged.get("foot_half_length", 0.13)) <= 0.17
        and float(merged.get("s_floor", 0.20)) >= 0.05
    )
    passed = bool(
        physical_ok
        and surv >= 0.80
        and mean_forward_x >= 1.50
        and med_peak_yaw_deg <= 30.0
        and mean_cot < 2.20
        and max_torque_ratio <= 1.0
    )
    score = (
        160.0 * surv
        + (20.0 if surv >= 1.0 else 0.0)
        + 18.0 * min(mean_forward_x, 3.2)
        + 32.0 / (0.30 + mean_cot)
        + 14.0 / (0.6 + med_poincare)
        - 10.0 * max_torque_ratio
        - 0.35 * med_peak_yaw_deg
        - 0.015 * mean_slip_per_ep
        - 1.2 * (total_toe_stubs / n_episodes)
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


def simulate_coupled3d_mujoco(cfg: dict[str, float], *, n_episodes: int = 20) -> dict[str, Any]:
    """Standard MAP-Elites falsifier entrypoint for `--track coupled3d`."""
    return evaluate_coupled3d_mujoco(cfg, n_episodes=n_episodes, seed=0)


def run_adversarial_suite(cfg: dict[str, float], *, n_episodes: int = 24) -> dict[str, Any]:
    """Adversarial coupled3d suite: taller uneven steps, stronger yaw/lat pushes, blackout."""
    return evaluate_coupled3d_mujoco(
        cfg,
        n_episodes=n_episodes,
        seed=42,
        mu_range=(0.42, 0.95),
        payload_range=(0.84, 1.16),
        drift_max=0.065,
        lat_push_max_n=14.0,
        sag_push_max_n=10.0,
        yaw_push_max_nm=2.5,
        slope_roll_max=0.035,
        step_height_max=0.036,
        raw_z_err_max=0.020,
        blackout_dur_s=0.28,
    )


def benchmark_coupled3d_mujoco_ablation(n_episodes: int = 16) -> list[dict[str, Any]]:
    """Compare rigid unpatched baseline vs. Verified-GCT compliant adaptive 3D walker."""
    suites = [
        ("rigid_unpatched_3d_walk", DEFAULT_RIGID_COUPLED3D_BASELINE),
        (
            "unpatched_gct_compliant_walk",
            {
                **VERIFIED_COMPLIANT_COUPLED3D_SEED,
                "s_floor": 0.20,
                "use_spatial_rope": 0.0,
                "step_clear_margin": 0.004,
            },
        ),
        ("verified_gct_coupled3d_seed", VERIFIED_COMPLIANT_COUPLED3D_SEED),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in suites:
        res = evaluate_coupled3d_mujoco(cfg, n_episodes=n_episodes, seed=0)
        rows.append({"config": name, **res})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Real MuJoCo 4.1 12-DOF 3D walking + Verified-GCT uneven-terrain falsifier"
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
            else simulate_coupled3d_mujoco(cfg, n_episodes=args.episodes)
        )
        print(json.dumps(res))
        return

    rows = benchmark_coupled3d_mujoco_ablation(n_episodes=args.episodes)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<28} surv={r['survival_rate']:.3f} | x={r['mean_forward_x_m']:>5.2f}m | "
            f"CoT={r['mean_cot']:.4f} | yaw={r['median_peak_yaw_deg']:>4.1f}deg | "
            f"stubs={r['total_toe_stubs']:>3d} | eps_z={r['mean_eps_z_mm']:>4.1f}mm | "
            f"pass={str(r['passed']):<5} | score={r['score']:.2f}"
        )


if __name__ == "__main__":
    main()
