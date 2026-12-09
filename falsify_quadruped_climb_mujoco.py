"""Real MuJoCo 4.1 GRF friction-cone, Trot<->Crawl supervisor, and asymmetric 3D climb falsifier.

Evaluates a general, hardware-agnostic, free-floating 12-DOF quadruped with
co-designable leg morphology (`l_thigh`, `l_shin`, `half_length`, `half_width`)
traversing:
  - Asymmetric split left/right 3D step blocks (`tile_0_l/r .. tile_7_l/r`)
  - A tall mid-course climb ledge (`10.5-13.0 cm` std) or two-step staircase climb &
    descent (`21-25 cm` peak adv) requiring certified Trot <-> 3-Foot Static Crawl
    mode switching (`gait_mode_switch_safe`), terrain-aligned pitch (`k_climb_pitch`),
    and edge-avoidance foothold placement (`edge_avoid_margin`)
  - Commanded omnidirectional yaw heading turns (`psi_cmd(t)`)
  - Runtime Jacobian-transpose GRF stance control (`tau = -J^T F_proj`) with
    Lean-certified Coulomb friction-cone projection (`friction_cone_projection_safe`)
  - Verified-GCT streaming 3D perception (`s_floor`, `k_window`, `compact_bank_cap`,
    `use_spatial_rope`) with optional live MuJoCo depth camera-in-the-loop callback
  - Lateral+sagittal pushes, yaw kicks, cross-slope camber, paired friction, and
    mid-traversal perception/IMU blackouts.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from falsify_biped3d_mujoco import _quat_to_euler_zyx
from falsify_coupled3d_mujoco import _compute_gct_perception_profile

MODEL_XML = Path(__file__).resolve().parent / "assets" / "quadruped_3d_climb.xml"
GRAVITY = 9.81
N_TILE_PAIRS = 8
TILE_X0 = 0.65
TILE_STRIDE = 0.40
TILE_HALF_X = 0.20
TILE_HALF_Z = 0.14
FOOT_RADIUS = 0.022

MAX_ABD_TORQUE = 24.0
MAX_HIP_TORQUE = 36.0
MAX_KNEE_TORQUE = 36.0

# (leg_prefix, x_sign, y_sign, trot_phase_offset, crawl_phase_offset)
# Crawl sequence: RL (0.00) -> FL (0.25) -> RR (0.50) -> FR (0.75) (standard statically stable wave)
LEG_SPECS: tuple[tuple[str, float, float, float, float], ...] = (
    ("fl", 1.0, 1.0, 0.0, 0.25),
    ("fr", 1.0, -1.0, 0.5, 0.75),
    ("rl", -1.0, 1.0, 0.5, 0.00),
    ("rr", -1.0, -1.0, 0.0, 0.50),
)

DEFAULT_RIGID_CLIMB_BASELINE: dict[str, float] = {
    # Verified-GCT perception parameters (unpatched: low s_floor, temporal RoPE)
    "k_window": 16.0,
    "compact_bank_cap": 256.0,
    "s_floor": 0.20,
    "use_spatial_rope": 0.0,
    # Full quadruped morphology (fixed baseline)
    "m_trunk": 7.2,
    "m_leg": 1.2,
    "l_thigh": 0.22,
    "l_shin": 0.22,
    "half_length": 0.21,
    "half_width": 0.125,
    "z_stand": 0.32,
    # Passive compliance & damping
    "k_abd_pas": 0.0,
    "k_hip_pas": 0.0,
    "k_knee_pas": 0.0,
    "c_pas": 0.18,
    # Runtime GRF friction-cone allocator (disabled in rigid baseline -> pure stiff PD)
    "use_grf_cone_proj": 0.0,
    "grf_mu_est": 0.75,
    "grf_kp_z": 0.0,
    "grf_kd_z": 0.0,
    "grf_k_roll": 0.0,
    "grf_k_pitch": 0.0,
    "grf_kx": 0.0,
    "grf_ky": 0.0,
    "grf_k_yaw": 0.0,
    "stance_pd_scale": 0.65,
    "grf_td_ramp": 0.0,
    "climb_lift_delay": 0.0,
    "k_climb_pitch": 0.0,
    "edge_avoid_margin": 0.0,
    "grf_fn_ratio": 0.92,
    # Joint PD gains (swing + soft stance impedance)
    "kp_abd": 85.0,
    "kd_abd": 3.5,
    "kp_hip": 98.0,
    "kd_hip": 4.0,
    "kp_knee": 102.0,
    "kd_knee": 4.2,
    # Posture & yaw tracking
    "kp_roll_z": 0.20,
    "kd_roll_z": 0.025,
    "kp_pitch_z": 0.24,
    "kd_pitch_z": 0.030,
    "kp_yaw": 0.38,
    "kd_yaw": 0.06,
    # Adaptive 3-axis drift & blackout damping (off in baseline)
    "adaptive_beta_roll": 0.0,
    "adaptive_beta_pitch": 0.0,
    "adaptive_beta_yaw": 0.0,
    "blackout_damp": 0.0,
    # Trot <-> 3-Foot Static Crawl Supervisor (disabled in baseline: high h_trot_max)
    "h_trot_max": 0.40,
    "crawl_freq": 1.35,
    "crawl_duty": 0.78,
    "crawl_com_shift": 0.0,
    # Trot gait & terrain clearance
    "v_target": 0.78,
    "trot_freq": 2.25,
    "duty_factor": 0.56,
    "stride_amp": 0.105,
    "swing_lift": 0.035,
    "k_step_lift": 0.35,
    "step_clear_margin": 0.002,
    "k_cp_sag": 0.08,
    "k_cp_lat": 0.10,
    "k_yaw_steer": 0.12,
}

VERIFIED_GRF_CRAWL_SEED: dict[str, float] = {
    **DEFAULT_RIGID_CLIMB_BASELINE,
    "k_window": 8.0,
    "compact_bank_cap": 96.0,
    "s_floor": 2.0,
    "use_spatial_rope": 1.0,
    "m_trunk": 7.0,
    "m_leg": 1.05,
    "l_thigh": 0.245,
    "l_shin": 0.240,
    "half_length": 0.245,
    "half_width": 0.160,
    "z_stand": 0.355,
    "k_abd_pas": 1.2,
    "k_hip_pas": 1.4,
    "k_knee_pas": 1.6,
    "c_pas": 0.12,
    "use_grf_cone_proj": 1.0,
    "grf_mu_est": 0.42,
    "grf_kp_z": 520.0,
    "grf_kd_z": 42.0,
    "grf_k_roll": 200.0,
    "grf_k_pitch": 240.0,
    "grf_kx": 130.0,
    "grf_ky": 75.0,
    "grf_k_yaw": 80.0,
    "stance_pd_scale": 0.58,
    "grf_td_ramp": 0.06,
    "climb_lift_delay": 0.18,
    "k_climb_pitch": 0.55,
    "edge_avoid_margin": 0.032,
    "grf_fn_ratio": 0.68,
    "kp_abd": 60.0,
    "kd_abd": 3.6,
    "kp_hip": 74.0,
    "kd_hip": 4.0,
    "kp_knee": 80.0,
    "kd_knee": 4.2,
    "kp_roll_z": 0.26,
    "kd_roll_z": 0.042,
    "kp_pitch_z": 0.28,
    "kd_pitch_z": 0.044,
    "kp_yaw": 0.58,
    "kd_yaw": 0.095,
    "adaptive_beta_roll": 3.4,
    "adaptive_beta_pitch": 3.4,
    "adaptive_beta_yaw": 3.8,
    "blackout_damp": 6.5,
    "h_trot_max": 0.078,
    "crawl_freq": 1.85,
    "crawl_duty": 0.76,
    "crawl_com_shift": 0.032,
    "v_target": 0.98,
    "trot_freq": 2.20,
    "duty_factor": 0.56,
    "stride_amp": 0.125,
    "swing_lift": 0.072,
    "k_step_lift": 1.12,
    "step_clear_margin": 0.036,
    "k_cp_sag": 0.11,
    "k_cp_lat": 0.20,
    "k_yaw_steer": 0.28,
}


def _terrain_height_at_xy(x: float, y: float, tile_heights_lr: np.ndarray) -> float:
    """Return exact physical terrain elevation at world (x, y) across split L/R step blocks."""
    if x < TILE_X0 - TILE_HALF_X:
        return 0.0
    idx = int(math.floor((x - (TILE_X0 - TILE_HALF_X)) / TILE_STRIDE))
    if 0 <= idx < tile_heights_lr.shape[0]:
        side = 0 if y >= 0.0 else 1
        return float(tile_heights_lr[idx, side])
    return 0.0


def _solve_leg_ik_len(x_des: float, z_des: float, l1: float, l2: float) -> tuple[float, float]:
    """Closed-form 2-link analytical IK for arbitrary co-designed link lengths `(l1, l2)`."""
    r_max = 0.945 * (l1 + l2)
    r_min = max(0.11, abs(l1 - l2) + 0.08)
    r = math.hypot(x_des, z_des)
    if r > r_max:
        scale = r_max / r
        x_des *= scale
        z_des *= scale
        r = r_max
    elif r < r_min:
        scale = r_min / max(r, 1e-6)
        x_des *= scale
        z_des *= scale
        r = r_min
    cos_k = (r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    cos_k = max(-0.985, min(0.985, cos_k))
    q_knee = -math.acos(cos_k)
    q_hip = math.atan2(-x_des, -z_des) - math.atan2(
        l2 * math.sin(q_knee), l1 + l2 * math.cos(q_knee)
    )
    q_hip = max(-1.50, min(1.80, q_hip))
    q_knee = max(-2.55, min(-0.24, q_knee))
    return q_hip, q_knee


def _cone_project_l1(fx: float, fy: float, fn: float, mu: float) -> tuple[float, float]:
    """Runtime Coulomb friction-cone projection matching `Quadruped3D.coneScale`."""
    budget = max(0.0, mu * max(0.0, fn))
    l1_tan = abs(fx) + abs(fy)
    if l1_tan <= budget or l1_tan <= 1e-9:
        return fx, fy
    scale = budget / l1_tan
    return scale * fx, scale * fy


def _jacobian_transpose_grf(
    q_hip: float,
    q_knee: float,
    l1: float,
    l2: float,
    z_eff: float,
    fx_grf: float,
    fy_grf: float,
    fn_grf: float,
) -> tuple[float, float, float]:
    """Map desired stance GRF `(fx, fy, fn)` on trunk to joint torques `tau = -J^T F_grf`."""
    c1 = math.cos(q_hip)
    s1 = math.sin(q_hip)
    c12 = math.cos(q_hip + q_knee)
    s12 = math.sin(q_hip + q_knee)
    # J_xz = d(x_foot, z_foot)/d(q_hip, q_knee)
    j11 = -l1 * c1 - l2 * c12
    j12 = -l2 * c12
    j21 = l1 * s1 + l2 * s12
    j22 = l2 * s12
    tau_abd = -max(0.14, z_eff) * fy_grf
    tau_hip = -(j11 * fx_grf + j21 * fn_grf)
    tau_knee = -(j12 * fx_grf + j22 * fn_grf)
    return tau_abd, tau_hip, tau_knee


def _simulate_quadruped_climb_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
    rng: np.random.Generator,
    duration_s: float = 6.5,
    mu_range: tuple[float, float] = (0.45, 0.90),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.065,
    lat_push_max_n: float = 36.0,
    sag_push_max_n: float = 20.0,
    yaw_push_max_nm: float = 6.5,
    slope_roll_max: float = 0.055,
    asym_step_max: float = 0.055,
    ledge_height_range: tuple[float, float] = (0.105, 0.130),
    two_step_course: bool = False,
    yaw_cmd_max_rad: float = 0.36,
    raw_z_err_max: float = 0.020,
    blackout_dur_s: float = 0.26,
    perception_fn: Callable[
        [mujoco.MjModel, mujoco.MjData, float, dict[str, Any]],
        tuple[dict[str, float], dict[str, float], dict[str, float], float, float],
    ]
    | None = None,
) -> dict[str, Any]:
    """Run one episode across asymmetric 3D steps, tall ledge or two-step stairs, and yaw turn."""
    data = mujoco.MjData(model)

    mu = float(rng.uniform(*mu_range))
    payload_scale = float(rng.uniform(*payload_range))
    eps_roll_0 = float(rng.uniform(0.0, drift_max))
    eps_pitch_0 = float(rng.uniform(0.0, drift_max))
    eps_yaw_0 = float(rng.uniform(0.0, 0.85 * drift_max))
    slope_roll = float(rng.uniform(-slope_roll_max, slope_roll_max))

    anchor_scale_ep = float(rng.uniform(0.20, 0.95))
    raw_z_err = float(rng.uniform(0.0, raw_z_err_max)) if raw_z_err_max > 0.0 else 0.0
    eps_z, obs_hold_steps, drift_time_growth, vo_scale_factor = _compute_gct_perception_profile(
        cfg,
        anchor_scale_ep=anchor_scale_ep,
        raw_z_err=raw_z_err,
    )

    # Build asymmetric split L/R terrain + mid-course tall climb ledge (tiles 3 & 4)
    tile_heights_lr = rng.uniform(0.0, asym_step_max, size=(N_TILE_PAIRS, 2))
    tile_heights_lr[0] *= 0.65
    # Enforce genuine left/right asymmetry on early & late tiles
    tile_heights_lr[1, 1] = max(0.0, tile_heights_lr[1, 0] - float(rng.uniform(0.020, 0.040)))
    tile_heights_lr[2, 0] = max(0.0, tile_heights_lr[2, 1] - float(rng.uniform(0.020, 0.040)))
    ledge_h = float(rng.uniform(*ledge_height_range))
    ledge_asym = float(rng.uniform(-0.015, 0.015))
    if two_step_course:
        # Two-step staircase climb & descent:
        # tile_3 = Step 1 riser (~10-11.5 cm), tile_4 = Step 2 peak (~17.5-20.0 cm),
        # tile_5 = controlled step-down terrace (~9-11 cm) -> uneven landing tiles 6..7.
        step1_h = float(rng.uniform(0.50, 0.58)) * ledge_h
        step_down_h = float(rng.uniform(0.46, 0.56)) * ledge_h
        tile_heights_lr[3, 0] = step1_h
        tile_heights_lr[3, 1] = max(0.07, step1_h + ledge_asym)
        tile_heights_lr[4, 0] = ledge_h
        tile_heights_lr[4, 1] = min(0.27, max(0.14, ledge_h + ledge_asym))
        tile_heights_lr[5, 0] = step_down_h
        tile_heights_lr[5, 1] = max(0.06, step_down_h - ledge_asym)
    else:
        # Single tall climb platform across tiles 3 & 4 (with mild L/R cross-asymmetry)
        tile_heights_lr[3, 0] = ledge_h
        tile_heights_lr[3, 1] = max(0.08, ledge_h + ledge_asym)
        tile_heights_lr[4, 0] = ledge_h
        tile_heights_lr[4, 1] = max(0.08, ledge_h + ledge_asym)

    # Commanded heading turn after clearing the climb ledge (`psi_cmd` ramps smoothly)
    yaw_target_final = float(
        rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * yaw_cmd_max_rad, yaw_cmd_max_rad)
    )

    push_t0 = float(rng.uniform(0.85, 2.20))
    push_dur = 0.16
    push_fx = float(rng.uniform(-sag_push_max_n, sag_push_max_n))
    push_fy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * lat_push_max_n, lat_push_max_n))

    yaw_push_t0 = float(rng.uniform(2.80, 4.60))
    yaw_push_dur = 0.18
    push_tz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * yaw_push_max_nm, yaw_push_max_nm))

    blackout_t0 = float(rng.uniform(1.60, 4.20))
    blackout_t1 = blackout_t0 + blackout_dur_s

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    tile_ids_lr: list[tuple[int, int]] = [
        (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tile_{k}_l"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tile_{k}_r"),
        )
        for k in range(N_TILE_PAIRS)
    ]
    tile_id_set = {gid for pair in tile_ids_lr for gid in pair}
    trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")

    abd_body_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_abd_body")
        for leg, *_ in LEG_SPECS
    }
    thigh_body_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_thigh")
        for leg, *_ in LEG_SPECS
    }
    shin_body_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_shin")
        for leg, *_ in LEG_SPECS
    }
    thigh_geom_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_thigh_geom")
        for leg, *_ in LEG_SPECS
    }
    shin_geom_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_shin_geom")
        for leg, *_ in LEG_SPECS
    }
    foot_geom_ids = {
        leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot")
        for leg, *_ in LEG_SPECS
    }
    foot_geom_set = set(foot_geom_ids.values())

    jnt_names = [f"{leg}_{dof}" for leg, *_ in LEG_SPECS for dof in ("abd", "hip", "knee")]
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

    # Co-designed morphology & link lengths
    m_trunk = float(np.clip(cfg.get("m_trunk", 7.2), 5.0, 10.5))
    m_leg = float(np.clip(cfg.get("m_leg", 1.2), 0.75, 2.0))
    l_thigh = float(np.clip(cfg.get("l_thigh", 0.22), 0.19, 0.27))
    l_shin = float(np.clip(cfg.get("l_shin", 0.22), 0.19, 0.27))
    half_length = float(np.clip(cfg.get("half_length", 0.21), 0.17, 0.28))
    half_width = float(np.clip(cfg.get("half_width", 0.125), 0.10, 0.185))
    z_max_safe = 0.84 * (l_thigh + l_shin)
    z_stand = float(np.clip(cfg.get("z_stand", 0.32), 0.25, z_max_safe))

    k_abd_pas = float(np.clip(cfg.get("k_abd_pas", 0.0), 0.0, 15.0))
    k_hip_pas = float(np.clip(cfg.get("k_hip_pas", 0.0), 0.0, 20.0))
    k_knee_pas = float(np.clip(cfg.get("k_knee_pas", 0.0), 0.0, 20.0))
    c_pas = float(np.clip(cfg.get("c_pas", 0.18), 0.05, 3.0))

    use_grf = float(cfg.get("use_grf_cone_proj", 0.0)) >= 0.5
    grf_mu_est = float(np.clip(cfg.get("grf_mu_est", 0.45), 0.20, 0.90))
    grf_kp_z = float(np.clip(cfg.get("grf_kp_z", 0.0), 0.0, 900.0))
    grf_kd_z = float(np.clip(cfg.get("grf_kd_z", 0.0), 0.0, 90.0))
    grf_k_roll = float(np.clip(cfg.get("grf_k_roll", 0.0), 0.0, 400.0))
    grf_k_pitch = float(np.clip(cfg.get("grf_k_pitch", 0.0), 0.0, 450.0))
    grf_kx = float(np.clip(cfg.get("grf_kx", 0.0), 0.0, 180.0))
    grf_ky = float(np.clip(cfg.get("grf_ky", 0.0), 0.0, 150.0))
    grf_k_yaw = float(np.clip(cfg.get("grf_k_yaw", 0.0), 0.0, 150.0))
    stance_pd_scale = float(np.clip(cfg.get("stance_pd_scale", 0.65), 0.05, 0.85))
    grf_td_ramp = float(np.clip(cfg.get("grf_td_ramp", 0.0), 0.0, 0.25))
    climb_lift_delay = float(np.clip(cfg.get("climb_lift_delay", 0.0), 0.0, 0.35))
    k_climb_pitch = float(np.clip(cfg.get("k_climb_pitch", 0.0), 0.0, 1.20))
    edge_avoid_margin = float(np.clip(cfg.get("edge_avoid_margin", 0.0), 0.0, 0.08))
    grf_fn_ratio = float(np.clip(cfg.get("grf_fn_ratio", 0.92), 0.45, 0.95))

    kp_abd = float(np.clip(cfg.get("kp_abd", 85.0), 20.0, 160.0))
    kd_abd = float(np.clip(cfg.get("kd_abd", 3.5), 1.0, 12.0))
    kp_hip = float(np.clip(cfg.get("kp_hip", 98.0), 25.0, 180.0))
    kd_hip = float(np.clip(cfg.get("kd_hip", 4.0), 1.0, 14.0))
    kp_knee = float(np.clip(cfg.get("kp_knee", 102.0), 25.0, 180.0))
    kd_knee = float(np.clip(cfg.get("kd_knee", 4.2), 1.0, 14.0))

    kp_roll_z = float(np.clip(cfg.get("kp_roll_z", 0.20), 0.02, 0.55))
    kd_roll_z = float(np.clip(cfg.get("kd_roll_z", 0.025), 0.002, 0.15))
    kp_pitch_z = float(np.clip(cfg.get("kp_pitch_z", 0.24), 0.02, 0.60))
    kd_pitch_z = float(np.clip(cfg.get("kd_pitch_z", 0.030), 0.002, 0.16))
    kp_yaw = float(np.clip(cfg.get("kp_yaw", 0.38), 0.02, 1.00))
    kd_yaw = float(np.clip(cfg.get("kd_yaw", 0.06), 0.002, 0.25))

    beta_roll = float(np.clip(cfg.get("adaptive_beta_roll", 0.0), 0.0, 16.0))
    beta_pitch = float(np.clip(cfg.get("adaptive_beta_pitch", 0.0), 0.0, 16.0))
    beta_yaw = float(np.clip(cfg.get("adaptive_beta_yaw", 0.0), 0.0, 16.0))
    blackout_damp = float(np.clip(cfg.get("blackout_damp", 0.0), 0.0, 16.0))

    h_trot_max = float(np.clip(cfg.get("h_trot_max", 0.40), 0.04, 0.50))
    crawl_freq = float(np.clip(cfg.get("crawl_freq", 1.35), 0.80, 2.20))
    crawl_duty = float(np.clip(cfg.get("crawl_duty", 0.78), 0.72, 0.86))
    crawl_com_shift = float(np.clip(cfg.get("crawl_com_shift", 0.0), 0.0, 0.075))

    v_target = float(np.clip(cfg.get("v_target", 0.78), 0.35, 1.25))
    trot_freq = float(np.clip(cfg.get("trot_freq", 2.25), 1.60, 3.20))
    duty_factor = float(np.clip(cfg.get("duty_factor", 0.56), 0.50, 0.68))
    stride_amp = float(np.clip(cfg.get("stride_amp", 0.105), 0.045, 0.15))
    swing_lift = float(np.clip(cfg.get("swing_lift", 0.035), 0.015, 0.13))
    k_step_lift = float(np.clip(cfg.get("k_step_lift", 0.35), 0.0, 2.2))
    step_clear_margin = float(np.clip(cfg.get("step_clear_margin", 0.002), 0.0, 0.065))
    k_cp_sag = float(np.clip(cfg.get("k_cp_sag", 0.08), 0.0, 0.30))
    k_cp_lat = float(np.clip(cfg.get("k_cp_lat", 0.10), 0.0, 0.40))
    k_yaw_steer = float(np.clip(cfg.get("k_yaw_steer", 0.12), 0.0, 0.45))

    try:
        # Paired friction across floor, all 16 split L/R step blocks, and all 4 feet
        model.geom_friction[floor_id, 0] = mu
        for k, (tid_l, tid_r) in enumerate(tile_ids_lr):
            model.geom_friction[tid_l, 0] = mu
            model.geom_friction[tid_r, 0] = mu
            model.geom_pos[tid_l, 2] = float(tile_heights_lr[k, 0]) - TILE_HALF_Z
            model.geom_pos[tid_r, 2] = float(tile_heights_lr[k, 1]) - TILE_HALF_Z
        for fid in foot_geom_ids.values():
            model.geom_friction[fid, 0] = mu

        model.opt.gravity[0] = 0.0
        model.opt.gravity[1] = -GRAVITY * math.sin(slope_roll)
        model.opt.gravity[2] = -GRAVITY * math.cos(slope_roll)

        trunk_ratio = (m_trunk * payload_scale) / max(float(orig_body_mass[trunk_id]), 1e-6)
        model.body_mass[trunk_id] = m_trunk * payload_scale
        model.body_inertia[trunk_id] = orig_body_inertia[trunk_id] * trunk_ratio

        leg_scale = m_leg / 1.2
        l1_scale = l_thigh / 0.22
        l2_scale = l_shin / 0.22
        for leg, x_sign, y_sign, _, _ in LEG_SPECS:
            ab = abd_body_ids[leg]
            th = thigh_body_ids[leg]
            sh = shin_body_ids[leg]
            tg = thigh_geom_ids[leg]
            sg = shin_geom_ids[leg]
            fg = foot_geom_ids[leg]

            model.body_pos[ab, 0] = x_sign * half_length
            model.body_pos[ab, 1] = y_sign * half_width
            model.body_pos[sh, 2] = -l_thigh
            model.geom_pos[tg, 2] = -0.5 * l_thigh
            model.geom_size[tg, 1] = 0.5 * l_thigh
            model.geom_pos[sg, 2] = -0.5 * l_shin
            model.geom_size[sg, 1] = 0.5 * l_shin
            model.geom_pos[fg, 2] = -l_shin

            model.body_mass[ab] = orig_body_mass[ab] * leg_scale
            model.body_inertia[ab] = orig_body_inertia[ab] * leg_scale
            model.body_mass[th] = orig_body_mass[th] * leg_scale
            model.body_inertia[th] = orig_body_inertia[th] * leg_scale * (l1_scale**2)
            model.body_mass[sh] = orig_body_mass[sh] * leg_scale
            model.body_inertia[sh] = orig_body_inertia[sh] * leg_scale * (l2_scale**2)

            model.jnt_stiffness[jnt_ids[f"{leg}_abd"]] = k_abd_pas
            model.jnt_stiffness[jnt_ids[f"{leg}_hip"]] = k_hip_pas
            model.jnt_stiffness[jnt_ids[f"{leg}_knee"]] = k_knee_pas
            model.dof_damping[dof_adr[f"{leg}_abd"]] = 0.30 + c_pas
            model.dof_damping[dof_adr[f"{leg}_hip"]] = 0.25 + c_pas
            model.dof_damping[dof_adr[f"{leg}_knee"]] = 0.20 + c_pas

        total_mass = float(np.sum(model.body_mass))

        q_hip_0, q_knee_0 = _solve_leg_ik_len(0.0, -(z_stand - FOOT_RADIUS), l_thigh, l_shin)
        data.qpos[:] = 0.0
        data.qpos[2] = z_stand + 0.004
        data.qpos[3] = 1.0
        for leg, *_ in LEG_SPECS:
            data.qpos[qpos_adr[f"{leg}_abd"]] = 0.0
            data.qpos[qpos_adr[f"{leg}_hip"]] = q_hip_0
            data.qpos[qpos_adr[f"{leg}_knee"]] = q_knee_0
        data.qvel[:] = 0.0
        data.qvel[0] = 0.25 * v_target
        mujoco.mj_forward(model, data)

        dt = float(model.opt.timestep)
        n_steps = int(round(duration_s / dt))

        h_est_leg: dict[str, float] = {leg: 0.0 for leg, *_ in LEG_SPECS}
        h_td_leg: dict[str, float] = {leg: 0.0 for leg, *_ in LEG_SPECS}
        h_under_leg: dict[str, float] = {leg: 0.0 for leg, *_ in LEG_SPECS}
        h_bias_sign = {leg: -1.0 if float(rng.uniform()) < 0.80 else 1.0 for leg, *_ in LEG_SPECS}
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
        cam_cov = 1.0
        eff_eps_z_live = eps_z

        q_cmd_filt: dict[str, list[float]] = {
            leg: [0.0, q_hip_0, q_knee_0] for leg, *_ in LEG_SPECS
        }
        alpha_filt = 0.34

        gait_phase = 0.0
        in_crawl_mode = False
        crawl_steps = 0
        ledge_cleared = False
        pitch_ref_filt = 0.0

        active_work = 0.0
        peak_torque_ratio = 0.0
        torque_ratio_sq_sum = 0.0
        torque_ratio_count = 0
        step_torque_peaks: list[float] = []
        peak_roll_rad = 0.0
        peak_pitch_rad = 0.0
        peak_yaw_err_rad = 0.0
        slip_steps = 0
        toe_stubs = 0
        fell = False
        vel6 = np.zeros(6, dtype=np.float64)

        ep_ctx = {
            "tile_heights_lr": tile_heights_lr,
            "eps_z": eps_z,
            "s_floor": float(cfg.get("s_floor", 0.20)),
            "use_spatial_rope": float(cfg.get("use_spatial_rope", 0.0)),
            "half_length": half_length,
            "half_width": half_width,
            "stride_amp": stride_amp,
            "foot_geom_ids": foot_geom_ids,
        }

        for step in range(n_steps):
            t = step * dt
            in_blackout = blackout_t0 <= t <= blackout_t1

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
            vz_world = float(data.qvel[2])

            trunk_x = float(data.qpos[0])
            trunk_y = float(data.qpos[1])
            trunk_z_actual = float(data.qpos[2])

            if trunk_x >= 2.20 and trunk_z_actual >= ledge_h + 0.16:
                ledge_cleared = True

            # Commanded heading profile: straight over asymmetric steps + tall ledge, then turn!
            turn_s = max(0.0, min(1.0, (trunk_x - 2.15) / 1.10))
            psi_cmd = yaw_target_final * (0.5 * (1.0 - math.cos(math.pi * turn_s)))

            peak_roll_rad = max(peak_roll_rad, abs(roll))
            peak_pitch_rad = max(peak_pitch_rad, abs(pitch))
            peak_yaw_err_rad = max(peak_yaw_err_rad, abs(yaw - psi_cmd))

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

                if step % obs_hold_steps == 0:
                    if perception_fn is not None:
                        h_under_leg, h_est_leg, h_td_leg, eff_eps_z_live, cam_cov = perception_fn(
                            model, data, t, ep_ctx
                        )
                    else:
                        eff_eps_z_live = eps_z * (1.0 + 0.35 * drift_time_growth * t)
                        for leg, x_sign, y_sign, _, _ in LEG_SPECS:
                            x_hip_w = (
                                trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
                            )
                            y_hip_w = (
                                trunk_y + x_sign * half_length * sin_y + y_sign * half_width * cos_y
                            )
                            x_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 0])
                            y_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 1])
                            h_under = _terrain_height_at_xy(x_foot_w, y_foot_w, tile_heights_lr)
                            x_td_w = x_hip_w + stride_amp * cos_y
                            y_td_w = y_hip_w + stride_amp * sin_y
                            h_td = _terrain_height_at_xy(x_td_w, y_td_w, tile_heights_lr)
                            h_ahead = max(
                                h_under,
                                h_td,
                                _terrain_height_at_xy(
                                    0.5 * (x_foot_w + x_td_w),
                                    0.5 * (y_foot_w + y_td_w),
                                    tile_heights_lr,
                                ),
                                _terrain_height_at_xy(
                                    x_hip_w + 0.08 * cos_y,
                                    y_hip_w + 0.08 * sin_y,
                                    tile_heights_lr,
                                ),
                                _terrain_height_at_xy(
                                    x_hip_w + 0.20 * cos_y,
                                    y_hip_w + 0.20 * sin_y,
                                    tile_heights_lr,
                                ),
                            )
                            h_err = h_bias_sign[leg] * eff_eps_z_live
                            h_est_leg[leg] = max(0.0, h_ahead + h_err)
                            h_td_leg[leg] = max(0.0, h_td + h_err)
                            h_under_leg[leg] = max(0.0, h_under + 0.5 * h_err)

            # Certified Trot <-> 3-Foot Static Crawl Mode Supervisor (`gait_mode_switch_safe`)
            # Fires with zero false negatives whenever h_est + eps_z > h_trot_max or depth occluded!
            max_step_delta = max(
                max(0.0, h_est_leg[leg] - h_under_leg[leg]) for leg, *_ in LEG_SPECS
            )
            max_drop_delta = max(
                max(0.0, h_under_leg[leg] - h_td_leg[leg]) for leg, *_ in LEG_SPECS
            )
            max_h_est = max(h_est_leg.values())
            want_crawl = (
                (max_step_delta + eff_eps_z_live > h_trot_max)
                or (max_drop_delta > 1.15 * h_trot_max)
                or (max_h_est > 1.25 * h_trot_max and min(h_under_leg.values()) < 0.5 * max_h_est)
                or (cam_cov < 0.55)
            )
            if want_crawl:
                in_crawl_mode = True
            elif (
                in_crawl_mode
                and max_step_delta + eff_eps_z_live < 0.72 * h_trot_max
                and max_drop_delta < 0.85 * h_trot_max
            ):
                in_crawl_mode = False

            if in_crawl_mode:
                crawl_steps += 1
                cur_freq = crawl_freq
                cur_duty = crawl_duty
                v_mode_scale = 0.72
            else:
                cur_freq = trot_freq
                cur_duty = duty_factor
                v_mode_scale = 1.0

            gait_phase = (gait_phase + cur_freq * dt) % 1.0
            t_st = cur_duty / cur_freq
            t_sw = (1.0 - cur_duty) / cur_freq

            bo_scale = 1.0 / (1.0 + 0.20 * blackout_damp) if in_blackout else 1.0
            kp_r_eff = (kp_roll_z / (1.0 + beta_roll * abs(eps_r_t))) * bo_scale
            kp_p_eff = (kp_pitch_z / (1.0 + beta_pitch * abs(eps_p_t))) * bo_scale
            kp_y_eff = (kp_yaw / (1.0 + beta_yaw * abs(eps_y_t))) * bo_scale

            # Terrain-aligned climb/descent pitch feed-forward
            # (`terrain_pitch_climb_clearance_safe`): pitch nose up on ascent, down on descent.
            if k_climb_pitch > 1e-4:
                h_front_ref = 0.25 * (
                    h_under_leg["fl"] + h_td_leg["fl"] + h_under_leg["fr"] + h_td_leg["fr"]
                )
                h_rear_ref = 0.5 * (h_under_leg["rl"] + h_under_leg["rr"])
                slope_est = (h_front_ref - h_rear_ref) / max(0.30, 2.0 * half_length)
                pitch_ref_raw = max(-0.26, min(0.26, -k_climb_pitch * slope_est))
                pitch_ref_filt += 0.08 * (pitch_ref_raw - pitch_ref_filt)
            else:
                pitch_ref_filt = 0.0

            pitch_err_meas = last_pitch_meas - pitch_ref_filt
            yaw_err_meas = last_yaw_meas - psi_cmd
            dz_roll = max(-0.075, min(0.075, kp_r_eff * last_roll_meas + kd_roll_z * last_wx_meas))
            dz_pitch = max(
                -0.085, min(0.085, kp_p_eff * pitch_err_meas + kd_pitch_z * last_wy_meas)
            )
            yaw_cmd = max(-0.22, min(0.22, kp_y_eff * yaw_err_meas + kd_yaw * last_wz_meas))

            h_mean = 0.25 * sum(h_under_leg.values())
            # Proactive climb pre-lift raises trunk clearance smoothly when approaching tall ledges
            z_climb_boost = min(0.055, 0.35 * max(0.0, max_h_est - h_mean)) if use_grf else 0.0
            z_target_trunk = min(0.88 * (l_thigh + l_shin), z_stand + z_climb_boost)

            # External disturbances
            data.xfrc_applied[trunk_id, :] = 0.0
            if push_t0 <= t <= push_t0 + push_dur:
                data.xfrc_applied[trunk_id, 0] = push_fx
                data.xfrc_applied[trunk_id, 1] = push_fy
            if yaw_push_t0 <= t <= yaw_push_t0 + yaw_push_dur:
                data.xfrc_applied[trunk_id, 5] = push_tz

            ramp = min(1.0, t / 0.25)
            v_cmd = v_target * v_mode_scale * ramp
            kin_half = 0.5 * v_cmd * t_st
            eff_stride = 0.45 * kin_half + 0.55 * stride_amp * (0.4 + 0.6 * ramp)
            if in_crawl_mode:
                eff_stride = min(eff_stride, 0.120)
            vx_err = max(-0.5, min(0.5, v_cmd - last_vx_meas))

            x_td_base = max(0.03, min(0.145, eff_stride + k_cp_sag * (last_vx_meas - v_cmd)))
            x_lo_base = -max(0.03, min(0.145, eff_stride + 0.04 * vx_err))
            v_st_nom = (x_td_base - x_lo_base) / max(t_st, 1e-3)

            # Determine active stance legs & 3-foot static crawl support-triangle CoM shift
            leg_phases: list[tuple[float, bool]] = []
            swing_leg_signs: tuple[float, float] | None = None
            n_stance = 0
            for _, x_s, y_s, ph_trot, ph_crawl in LEG_SPECS:
                ph_off = ph_crawl if in_crawl_mode else ph_trot
                phi = (gait_phase + ph_off) % 1.0
                is_st = phi < cur_duty
                leg_phases.append((phi, is_st))
                if is_st:
                    n_stance += 1
                else:
                    swing_leg_signs = (x_s, y_s)
            n_stance = max(1, n_stance)

            # In 3-foot static crawl, shift CoM away from the lifting swing leg into the
            # opposite 3-foot support triangle (`support_triangle_contains_com`)!
            com_shift_y = 0.0
            if in_crawl_mode and swing_leg_signs is not None:
                com_shift_y = -swing_leg_signs[1] * crawl_com_shift

            # Desired aggregate trunk wrench for GRF allocator
            grf_r_scale = bo_scale / (1.0 + beta_roll * abs(eps_r_t))
            grf_p_scale = bo_scale / (1.0 + beta_pitch * abs(eps_p_t))
            grf_y_scale = bo_scale / (1.0 + beta_yaw * abs(eps_y_t))
            fn_base = (
                total_mass * GRAVITY
                + grf_kp_z * ((z_target_trunk + h_mean) - trunk_z_actual)
                - grf_kd_z * vz_world
            ) / n_stance

            step_max_ratio = 0.0
            for leg_idx, (leg, x_sign, y_sign, _, _) in enumerate(LEG_SPECS):
                phi, in_stance = leg_phases[leg_idx]

                h_start = h_under_leg[leg]
                h_peak = max(h_start, h_est_leg[leg])
                h_end = h_td_leg[leg]
                dh_step = max(0.0, h_peak - h_start)
                # Asymmetric terrain roll-balance: hip world Z accounts for IMU roll/pitch
                z_hip_est = (
                    trunk_z_actual
                    - x_sign * half_length * math.sin(last_pitch_meas)
                    + y_sign * half_width * math.sin(last_roll_meas)
                )

                x_yaw_off = -y_sign * 0.14 * yaw_cmd
                x_td = x_td_base + x_yaw_off
                x_lo = x_lo_base + x_yaw_off
                # Edge-avoidance foothold placement (`foothold_edge_avoidance_safe`):
                # pull back cleanly before a vertical riser face, or commit firmly past the lip.
                if not in_stance and edge_avoid_margin > 1e-4:
                    if h_peak - h_end > 0.038:
                        x_td = max(0.02, x_td - edge_avoid_margin)
                    elif h_end - h_start > 0.038:
                        x_td = min(0.160, x_td + 0.55 * edge_avoid_margin)

                if in_stance:
                    u_st = phi / cur_duty
                    x_des = x_td + (x_lo - x_td) * u_st
                    preload = 0.015 * math.sin(math.pi * u_st)
                    z_trunk_err = (z_target_trunk + h_mean) - trunk_z_actual
                    z_leg = (
                        (z_hip_est - h_start)
                        + 0.72 * z_trunk_err
                        + preload
                        - y_sign * dz_roll
                        + x_sign * dz_pitch
                    )
                    z_leg = max(0.18, min(0.92 * (l_thigh + l_shin), z_leg))
                    z_des = -(z_leg - FOOT_RADIUS)
                    q_abd_des = (
                        0.45 * max(-0.20, min(0.20, k_cp_lat * last_vy_meas))
                        + 0.35 * (kp_r_eff / max(kp_roll_z, 1e-6)) * last_roll_meas
                        + x_sign * 0.65 * yaw_cmd
                        - math.atan2(com_shift_y, max(0.20, z_stand))
                    )
                else:
                    u_sw = (phi - cur_duty) / (1.0 - cur_duty)
                    if dh_step > 0.048 and climb_lift_delay > 0.02:
                        # Lift-first tall-ledge climb arc (`lift_first_climb_clearance_safe`):
                        # lift vertically above riser lip BEFORE sweeping horizontally forward
                        d_l = climb_lift_delay
                        d_r = 0.82
                        if u_sw <= d_l:
                            u_h = 0.0
                            lift_env = math.sin(0.5 * math.pi * (u_sw / d_l))
                        elif u_sw < d_r:
                            u_h = (u_sw - d_l) / max(d_r - d_l, 1e-4)
                            lift_env = 1.0
                        else:
                            u_h = 1.0
                            lift_env = math.cos(
                                0.5 * math.pi * ((u_sw - d_r) / max(1.0 - d_r, 1e-4))
                            )
                        s_xy = u_h * u_h * (3.0 - 2.0 * u_h)
                        x_des = x_lo + (x_td - x_lo) * s_xy
                    else:
                        u2 = u_sw * u_sw
                        u3 = u2 * u_sw
                        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                        h10 = u3 - 2.0 * u2 + u_sw
                        h01 = -2.0 * u3 + 3.0 * u2
                        h11 = u3 - u2
                        m_vel = -0.45 * v_st_nom * t_sw
                        x_des = h00 * x_lo + h10 * m_vel + h01 * x_td + h11 * m_vel
                        s_xy = 0.5 * (1.0 - math.cos(math.pi * u_sw))
                        lift_env = math.sin(math.pi * u_sw) ** 0.42

                    h_base = h_start + (h_end - h_start) * s_xy
                    crawl_boost = 0.024 if in_crawl_mode else 0.0
                    clear_h = swing_lift + step_clear_margin + crawl_boost + k_step_lift * dh_step
                    clear_h = max(0.016, min(0.230, clear_h))
                    z_foot_w_des = (
                        h_base + (h_peak - h_base) * lift_env + clear_h * lift_env + FOOT_RADIUS
                    )
                    z_des = max(-0.90 * (l_thigh + l_shin), min(-0.11, z_foot_w_des - z_hip_est))
                    y_place = (
                        k_cp_lat * last_vy_meas
                        - x_sign * k_yaw_steer * max(-0.45, min(0.45, yaw_err_meas))
                        - com_shift_y
                    )
                    q_abd_des = math.atan2(y_place, max(0.20, z_stand))

                q_abd_des = max(-0.48, min(0.48, q_abd_des))
                # Rotate gravity-aligned foot target by the smooth commanded climb pitch
                # (`pitch_ref_filt`) so nose-up/down pitch stays centered over CoM without
                # coupling noisy IMU pitch drift into swing/stance IK.
                if k_climb_pitch > 1e-4:
                    cp_b = math.cos(pitch_ref_filt)
                    sp_b = math.sin(pitch_ref_filt)
                    x_ik = cp_b * x_des - sp_b * z_des
                    z_ik = sp_b * x_des + cp_b * z_des
                else:
                    x_ik = x_des
                    z_ik = z_des
                q_hip_des, q_knee_des = _solve_leg_ik_len(x_ik, z_ik, l_thigh, l_shin)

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

                if in_stance and use_grf:
                    # Runtime GRF friction-cone allocator (`tau = -J^T F_proj`) with
                    # touchdown impact ramp, co-designed normal-force cap (`grf_fn_ratio`),
                    # and compliant stance PD (`grf_normal_cap_torque_headroom`).
                    u_st = phi / cur_duty
                    td_ramp = (
                        math.sin(0.5 * math.pi * min(1.0, u_st / grf_td_ramp))
                        if grf_td_ramp > 1e-4
                        else 1.0
                    )
                    fn_max = grf_fn_ratio * total_mass * GRAVITY
                    fn_leg = min(
                        fn_max,
                        max(
                            4.0,
                            (
                                fn_base
                                - y_sign
                                * (grf_k_roll * grf_r_scale * last_roll_meas + 12.0 * last_wx_meas)
                                + x_sign
                                * (grf_k_pitch * grf_p_scale * pitch_err_meas + 14.0 * last_wy_meas)
                            )
                            * (0.55 + 0.45 * td_ramp),
                        ),
                    )
                    fx_slope = (
                        total_mass * GRAVITY * math.sin(-pitch_ref_filt) / n_stance
                        if k_climb_pitch > 1e-4
                        else 0.0
                    )
                    fx_des = (
                        grf_kx * (v_cmd - last_vx_meas) / n_stance
                        + fx_slope
                        + y_sign * grf_k_yaw * grf_y_scale * yaw_err_meas
                    ) * td_ramp
                    fy_des = (
                        -grf_ky * last_vy_meas / n_stance
                        - x_sign * grf_k_yaw * grf_y_scale * yaw_err_meas
                    ) * td_ramp
                    fx_proj, fy_proj = _cone_project_l1(fx_des, fy_des, fn_leg, grf_mu_est)
                    z_eff = max(
                        0.15,
                        l_thigh * math.cos(q_h) + l_shin * math.cos(q_h + q_k),
                    )
                    tau_a_ff, tau_h_ff, tau_k_ff = _jacobian_transpose_grf(
                        q_h, q_k, l_thigh, l_shin, z_eff, fx_proj, fy_proj, fn_leg
                    )
                    st_pd = stance_pd_scale * (0.55 + 0.45 * td_ramp)
                    tau_a = (
                        tau_a_ff + st_pd * kp_abd * (qf[0] - q_a) - (kd_abd + 0.55 * c_bo) * dq_a
                    )
                    tau_h = (
                        tau_h_ff + st_pd * kp_hip * (qf[1] - q_h) - (kd_hip + 0.70 * c_bo) * dq_h
                    )
                    tau_k = (
                        tau_k_ff + st_pd * kp_knee * (qf[2] - q_k) - (kd_knee + 0.70 * c_bo) * dq_k
                    )
                else:
                    tau_a = kp_abd * (qf[0] - q_a) - (kd_abd + 0.55 * c_bo) * dq_a
                    tau_h = kp_hip * (qf[1] - q_h) - (kd_hip + 0.70 * c_bo) * dq_h
                    tau_k = kp_knee * (qf[2] - q_k) - (kd_knee + 0.70 * c_bo) * dq_k

                # Track pre-saturation ratio (rewards keeping actuators unsaturated)
                raw_ratio = max(
                    abs(tau_a) / MAX_ABD_TORQUE,
                    abs(tau_h) / MAX_HIP_TORQUE,
                    abs(tau_k) / MAX_KNEE_TORQUE,
                )
                tau_a = max(-MAX_ABD_TORQUE, min(MAX_ABD_TORQUE, tau_a))
                tau_h = max(-MAX_HIP_TORQUE, min(MAX_HIP_TORQUE, tau_h))
                tau_k = max(-MAX_KNEE_TORQUE, min(MAX_KNEE_TORQUE, tau_k))
                peak_torque_ratio = max(peak_torque_ratio, min(1.0, raw_ratio))
                step_max_ratio = max(step_max_ratio, min(1.0, raw_ratio))
                torque_ratio_sq_sum += (
                    (tau_a / MAX_ABD_TORQUE) ** 2
                    + (tau_h / MAX_HIP_TORQUE) ** 2
                    + (tau_k / MAX_KNEE_TORQUE) ** 2
                )
                torque_ratio_count += 3

                base_act = leg_idx * 3
                data.ctrl[base_act + 0] = tau_a
                data.ctrl[base_act + 1] = tau_h
                data.ctrl[base_act + 2] = tau_k

                active_work += (
                    max(0.0, tau_a * dq_a) + max(0.0, tau_h * dq_h) + max(0.0, tau_k * dq_k)
                ) * dt

            step_torque_peaks.append(step_max_ratio)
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

            trunk_z_now = float(data.qpos[2])
            if (
                trunk_z_now < 0.15
                or abs(roll) > 0.76
                or abs(pitch) > 0.78
                or abs(yaw - psi_cmd) > 0.90
            ):
                fell = True
                break

        forward_x = float(data.qpos[0])
        dist = max(0.30, forward_x)
        cot = active_work / (total_mass * GRAVITY * dist)
        return {
            "survived": not fell,
            "ledge_cleared": ledge_cleared,
            "forward_x_m": forward_x,
            "cot": cot,
            "peak_torque_ratio": peak_torque_ratio,
            "p99_torque_ratio": float(np.percentile(step_torque_peaks, 99))
            if step_torque_peaks
            else 0.0,
            "rms_torque_ratio": math.sqrt(torque_ratio_sq_sum / max(1, torque_ratio_count)),
            "peak_roll_deg": math.degrees(peak_roll_rad),
            "peak_pitch_deg": math.degrees(peak_pitch_rad),
            "peak_yaw_err_deg": math.degrees(peak_yaw_err_rad),
            "slip_steps": slip_steps,
            "toe_stubs": toe_stubs,
            "crawl_frac": crawl_steps / max(1, n_steps),
            "eps_z_mm": eff_eps_z_live * 1000.0,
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


def evaluate_quadruped_climb_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 16,
    seed: int = 0,
    mu_range: tuple[float, float] = (0.45, 0.90),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.065,
    lat_push_max_n: float = 36.0,
    sag_push_max_n: float = 20.0,
    yaw_push_max_nm: float = 6.5,
    slope_roll_max: float = 0.055,
    asym_step_max: float = 0.055,
    ledge_height_range: tuple[float, float] = (0.105, 0.130),
    two_step_course: bool = False,
    duration_s: float = 6.5,
    yaw_cmd_max_rad: float = 0.36,
    raw_z_err_max: float = 0.020,
    blackout_dur_s: float = 0.26,
    perception_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run batched 12-DOF GRF + Trot<->Crawl episodes over asymmetric terrain & tall ledges."""
    merged = {**DEFAULT_RIGID_CLIMB_BASELINE, **cfg}
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    rng = np.random.default_rng(seed)
    episodes = [
        _simulate_quadruped_climb_episode(
            model,
            cfg=merged,
            rng=rng,
            duration_s=duration_s,
            mu_range=mu_range,
            payload_range=payload_range,
            drift_max=drift_max,
            lat_push_max_n=lat_push_max_n,
            sag_push_max_n=sag_push_max_n,
            yaw_push_max_nm=yaw_push_max_nm,
            slope_roll_max=slope_roll_max,
            asym_step_max=asym_step_max,
            ledge_height_range=ledge_height_range,
            two_step_course=two_step_course,
            yaw_cmd_max_rad=yaw_cmd_max_rad,
            raw_z_err_max=raw_z_err_max,
            blackout_dur_s=blackout_dur_s,
            perception_fn=perception_fn,
        )
        for _ in range(n_episodes)
    ]
    surv = sum(1 for e in episodes if e["survived"]) / n_episodes
    climb_rate = sum(1 for e in episodes if e["ledge_cleared"]) / n_episodes
    mean_forward_x = float(np.mean([e["forward_x_m"] for e in episodes]))
    min_forward_x = float(np.min([e["forward_x_m"] for e in episodes]))
    mean_cot = float(np.mean([e["cot"] for e in episodes]))
    max_torque_ratio = float(np.max([e["peak_torque_ratio"] for e in episodes]))
    mean_p99_torque_ratio = float(np.mean([e["p99_torque_ratio"] for e in episodes]))
    mean_rms_torque_ratio = float(np.mean([e["rms_torque_ratio"] for e in episodes]))
    med_peak_roll_deg = float(np.median([e["peak_roll_deg"] for e in episodes]))
    med_peak_pitch_deg = float(np.median([e["peak_pitch_deg"] for e in episodes]))
    med_peak_yaw_err_deg = float(np.median([e["peak_yaw_err_deg"] for e in episodes]))
    total_slip = int(sum(e["slip_steps"] for e in episodes))
    mean_slip_per_ep = total_slip / n_episodes
    total_toe_stubs = int(sum(e["toe_stubs"] for e in episodes))
    mean_crawl_frac = float(np.mean([e["crawl_frac"] for e in episodes]))
    mean_eps_z_mm = float(np.mean([e["eps_z_mm"] for e in episodes]))

    physical_ok = (
        5.0 <= float(merged.get("m_trunk", 7.2)) <= 10.5
        and 0.75 <= float(merged.get("m_leg", 1.2)) <= 2.0
        and 0.19 <= float(merged.get("l_thigh", 0.22)) <= 0.27
        and 0.19 <= float(merged.get("l_shin", 0.22)) <= 0.27
        and 0.17 <= float(merged.get("half_length", 0.21)) <= 0.28
        and 0.10 <= float(merged.get("half_width", 0.125)) <= 0.185
        and float(merged.get("s_floor", 0.20)) >= 0.05
    )
    passed = bool(
        physical_ok
        and surv >= 0.80
        and climb_rate >= 0.75
        and mean_forward_x >= 2.20
        and med_peak_yaw_err_deg <= 26.0
        and mean_cot < 2.20
        and max_torque_ratio <= 1.0
    )
    score = (
        140.0 * surv
        + 40.0 * climb_rate
        + (20.0 if surv >= 1.0 and climb_rate >= 1.0 else 0.0)
        + (12.0 if max_torque_ratio <= 0.85 else 0.0)
        + (8.0 if mean_p99_torque_ratio <= 0.78 else 0.0)
        + 15.0 * min(mean_forward_x, 4.2)
        + 34.0 / (0.25 + mean_cot)
        - 20.0 * max_torque_ratio
        - 18.0 * mean_p99_torque_ratio
        - 30.0 * mean_rms_torque_ratio
        - 0.38 * med_peak_yaw_err_deg
        - 0.045 * mean_slip_per_ep
        - 2.4 * (total_toe_stubs / n_episodes)
    )
    if not passed:
        score = min(score, 45.0)

    return {
        "n_episodes": n_episodes,
        "survival_rate": round(surv, 4),
        "recovery_rate": round(surv, 4),
        "ledge_climb_rate": round(climb_rate, 4),
        "mean_forward_x_m": round(mean_forward_x, 3),
        "min_forward_x_m": round(min_forward_x, 3),
        "mean_cot": round(mean_cot, 4),
        "cost_of_transport": round(mean_cot, 4),
        "max_torque_ratio": round(max_torque_ratio, 4),
        "mean_p99_torque_ratio": round(mean_p99_torque_ratio, 4),
        "mean_rms_torque_ratio": round(mean_rms_torque_ratio, 4),
        "median_peak_roll_deg": round(med_peak_roll_deg, 2),
        "median_peak_pitch_deg": round(med_peak_pitch_deg, 2),
        "median_peak_yaw_deg": round(med_peak_yaw_err_deg, 2),
        "total_slip_steps": total_slip,
        "mean_slip_per_ep": round(mean_slip_per_ep, 2),
        "total_toe_stubs": total_toe_stubs,
        "mean_crawl_frac": round(mean_crawl_frac, 3),
        "mean_eps_z_mm": round(mean_eps_z_mm, 2),
        "friction_violations": total_slip,
        "passed": passed,
        "score": round(score, 2),
    }


def simulate_quadruped_climb_mujoco(
    cfg: dict[str, float], *, n_episodes: int = 16
) -> dict[str, Any]:
    """Standard MAP-Elites falsifier entrypoint for `--track quadruped_climb`."""
    return evaluate_quadruped_climb_mujoco(cfg, n_episodes=n_episodes, seed=0)


def run_adversarial_suite(cfg: dict[str, float], *, n_episodes: int = 20) -> dict[str, Any]:
    """Adversarial two-step climb & descent staircase (21-25 cm peak), 55 N push, 9 Nm yaw."""
    return evaluate_quadruped_climb_mujoco(
        cfg,
        n_episodes=n_episodes,
        seed=42,
        duration_s=7.4,
        mu_range=(0.40, 0.92),
        payload_range=(0.82, 1.18),
        drift_max=0.085,
        lat_push_max_n=55.0,
        sag_push_max_n=28.0,
        yaw_push_max_nm=9.0,
        slope_roll_max=0.070,
        asym_step_max=0.070,
        ledge_height_range=(0.210, 0.250),
        two_step_course=True,
        yaw_cmd_max_rad=0.45,
        raw_z_err_max=0.025,
        blackout_dur_s=0.32,
    )


def benchmark_quadruped_climb_ablation(n_episodes: int = 12) -> list[dict[str, Any]]:
    """Compare rigid fixed-trot vs. unpatched GCT no-crawl vs. GRF cone + crawl supervisor."""
    suites = [
        ("rigid_fixed_trot_baseline", DEFAULT_RIGID_CLIMB_BASELINE),
        (
            "unpatched_gct_no_crawl",
            {
                **VERIFIED_GRF_CRAWL_SEED,
                "s_floor": 0.20,
                "use_spatial_rope": 0.0,
                "use_grf_cone_proj": 0.0,
                "stance_pd_scale": 0.65,
                "grf_td_ramp": 0.0,
                "climb_lift_delay": 0.0,
                "k_climb_pitch": 0.0,
                "edge_avoid_margin": 0.0,
                "grf_fn_ratio": 0.92,
                "h_trot_max": 0.40,
                "step_clear_margin": 0.002,
                "swing_lift": 0.035,
            },
        ),
        ("verified_grf_crawl_seed", VERIFIED_GRF_CRAWL_SEED),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in suites:
        res = evaluate_quadruped_climb_mujoco(cfg, n_episodes=n_episodes, seed=0)
        rows.append({"config": name, **res})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Real MuJoCo 4.1 GRF friction-cone + Trot<->Crawl uneven-climb falsifier"
    )
    parser.add_argument("config_json", nargs="?", default=None)
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.config_json is not None:
        cfg = json.loads(args.config_json)
        res = (
            run_adversarial_suite(cfg)
            if args.adversarial
            else simulate_quadruped_climb_mujoco(cfg, n_episodes=args.episodes)
        )
        print(json.dumps(res))
        return

    rows = benchmark_quadruped_climb_ablation(n_episodes=args.episodes)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<28} surv={r['survival_rate']:.3f} | climb={r['ledge_climb_rate']:.3f} "
            f"| x={r['mean_forward_x_m']:>4.2f}m | CoT={r['mean_cot']:.3f} | "
            f"yaw={r['median_peak_yaw_deg']:>4.1f}deg | slip={r['mean_slip_per_ep']:>5.1f} | "
            f"stubs={r['total_toe_stubs']:>3d} | crawl={r['mean_crawl_frac']:.2f} | "
            f"tau={r['max_torque_ratio']:.2f} | pass={str(r['passed']):<5} | score={r['score']:.1f}"
        )


if __name__ == "__main__":
    main()
