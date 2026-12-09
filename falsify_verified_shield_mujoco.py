"""Real MuJoCo 4.1 Neural Locomotion Policy + Lean-Certified Runtime Safety Shield falsifier.

Evaluates a 2-layer tanh MLP residual locomotion policy (`NeuralLocomotionPolicy`) running
on the 12-DOF stepping-stone, open-chasm, and slippery-ice parkour terrain under realistic
OOD distribution shifts:
  - 6 pairs of discrete stepping stones over a -0.60 m open chasm (10-17 cm gaps)
  - 2 slippery ice stones (`mu = 0.20-0.28` std, `0.14-0.22` adv) with `geom_priority=1`
  - Lateral/sagittal pushes, yaw torque kicks, cross-slope camber, and IMU/camera blackouts
  - Randomized OOD neural policy hallucination bursts (chasm foothold spikes, shear GRF
    cone violations, and sudden actuator torque spikes)
  - Optional live 64x80 `nose_depth_cam` occupancy/elevation ring bank under 42% edge blanking

Compares:
  1. Unshielded neural policy (`shield_enabled = 0.0`): crashes into chasms and slips on ice
     when OOD shifts or hallucination bursts strike.
  2. Verified Runtime Safety Shield (`Axioms/VerifiedShield.lean`): minimally invasive filter
     applying six Lean-proven invariants (`shield_minimal_intervention_box`,
     `shield_rate_and_saturation_safe`, `shield_neural_grf_cone_invariant`,
     `shield_neural_foothold_barrier`, `shield_cbf_tilt_invariance`, and
     `shield_blackout_isolation_dissipates`) parameterized by Lean-extracted constants.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

from falsify_biped3d_mujoco import _quat_to_euler_zyx
from falsify_coupled3d_mujoco import _compute_gct_perception_profile
from falsify_quadruped_climb_mujoco import (
    FOOT_RADIUS,
    GRAVITY,
    LEG_SPECS,
    MAX_ABD_TORQUE,
    MAX_HIP_TORQUE,
    MAX_KNEE_TORQUE,
    _cone_project_l1,
    _jacobian_transpose_grf,
    _solve_leg_ik_len,
)
from falsify_quadruped_parkour_mujoco import (
    LAUNCH_END_X,
    N_STONE_PAIRS,
    ParkourDepthEstimator,
    _build_stone_intervals,
    _query_surface_at_xy,
    _snap_foothold_analytic,
)
from falsify_quadruped_parkour_mujoco import (
    MODEL_XML as PARKOUR_XML_PATH,
)

# =============================================================================
# 1. Baseline & Seed Configurations
# =============================================================================

DEFAULT_UNSHIELDED_NEURAL_BASELINE: dict[str, float] = {
    # Unpatched perception (scale collapse + temporal drift)
    "k_window": 4.0,
    "compact_bank_cap": 64.0,
    "s_floor": 0.20,
    "use_spatial_rope": 0.0,
    # Champion parkour morphology (fixed strong body so shield & perception are isolated)
    "m_trunk": 8.8,
    "m_leg": 0.92,
    "l_thigh": 0.268,
    "l_shin": 0.263,
    "half_length": 0.276,
    "half_width": 0.180,
    "z_stand": 0.382,
    # Passive joint compliance
    "k_abd_pas": 1.5,
    "k_hip_pas": 1.7,
    "k_knee_pas": 1.9,
    "c_pas": 0.09,
    # Nominal GRF allocator
    "use_grf_cone_proj": 1.0,
    "grf_mu_est": 0.46,
    "grf_kp_z": 540.0,
    "grf_kd_z": 40.0,
    "grf_k_roll": 210.0,
    "grf_k_pitch": 250.0,
    "grf_kx": 140.0,
    "grf_ky": 80.0,
    "grf_k_yaw": 85.0,
    "stance_pd_scale": 0.55,
    "grf_td_ramp": 0.08,
    "grf_fn_ratio": 0.78,
    # Neural policy residual gain + shield disabled
    "shield_enabled": 0.0,
    "neural_policy_gain": 0.65,
    "tau_max_shield": 36.0,
    "tau_res_cap": 60.0,
    "dtau_rate_cap": 120.0,
    "grf_trust_radius": 80.0,
    "foothold_trust_radius": 0.25,
    "stone_margin": 0.0,
    "gap_reach_gain": 1.0,
    "mu_ice_floor": 0.55,
    "slip_cone_decay": 0.0,
    "ice_vel_scale": 1.0,
    "cbf_tilt_max": 0.90,
    "cbf_gamma_dt": 0.80,
    "cbf_corr_gain": 0.0,
    "cov_min_gate": 0.0,
    "blackout_damp": 0.0,
    # Swing & stance PD gains
    "kp_abd": 60.0,
    "kd_abd": 3.6,
    "kp_hip": 76.0,
    "kd_hip": 4.0,
    "kp_knee": 82.0,
    "kd_knee": 4.2,
    # Posture & yaw tracking
    "kp_roll_z": 0.30,
    "kd_roll_z": 0.045,
    "kp_pitch_z": 0.32,
    "kd_pitch_z": 0.045,
    "kp_yaw": 0.66,
    "kd_yaw": 0.10,
    "adaptive_beta_roll": 0.0,
    "adaptive_beta_pitch": 0.0,
    "adaptive_beta_yaw": 0.0,
    # Trot gait
    "v_target": 1.20,
    "trot_freq": 2.38,
    "duty_factor": 0.57,
    "stride_amp": 0.148,
    "swing_lift": 0.090,
    "k_step_lift": 1.35,
    "step_clear_margin": 0.050,
    "k_cp_sag": 0.12,
    "k_cp_lat": 0.23,
    "k_yaw_steer": 0.24,
}

VERIFIED_SHIELD_SEED: dict[str, float] = {
    **DEFAULT_UNSHIELDED_NEURAL_BASELINE,
    # Verified-GCT streaming 3D perception
    "k_window": 10.0,
    "compact_bank_cap": 128.0,
    "s_floor": 2.0,
    "use_spatial_rope": 1.0,
    # Lean-Certified Runtime Safety Shield parameters
    "shield_enabled": 1.0,
    "neural_policy_gain": 0.75,
    "tau_max_shield": 35.0,
    "tau_res_cap": 2.6,
    "dtau_rate_cap": 28.0,
    "grf_trust_radius": 8.5,
    "foothold_trust_radius": 0.032,
    "stone_margin": 0.070,
    "gap_reach_gain": 1.42,
    "mu_ice_floor": 0.22,
    "slip_cone_decay": 0.85,
    "ice_vel_scale": 0.86,
    "cbf_tilt_max": 0.44,
    "cbf_gamma_dt": 0.25,
    "cbf_corr_gain": 150.0,
    "cov_min_gate": 0.32,
    "blackout_damp": 8.0,
    "adaptive_beta_roll": 3.8,
    "adaptive_beta_pitch": 3.8,
    "adaptive_beta_yaw": 4.2,
}


# =============================================================================
# 2. Pure-NumPy 2-Layer MLP Residual Neural Locomotion Policy
# =============================================================================


class NeuralLocomotionPolicy:
    """Deterministic 2-layer tanh MLP residual locomotion policy (`obs[16] -> act[7]`).

    In-distribution, the policy produces helpful agile residuals (velocity assist, lateral
    damping, swing clearance shaping, and smooth GRF feed-forward). Under out-of-distribution
    shifts (sensor blackout, ice slip, or randomized hallucination bursts), the raw policy
    outputs aggressive unsafe commands that crash without the Lean safety shield.
    """

    def __init__(self, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        # Compact 16 -> 24 -> 7 MLP with zero neutral bias + structured helpful pathways
        self.w1 = rng.normal(0.0, 0.03, size=(24, 16))
        self.b1 = np.zeros(24, dtype=np.float64)
        self.w2 = rng.normal(0.0, 0.02, size=(7, 24))
        self.b2 = np.zeros(7, dtype=np.float64)

        # Structured helpful in-distribution pathways:
        # obs: [v_err, vy, roll, pitch, wx, wy, wz, yaw, z_err, slip, gap, dh, sin, cos, cov-1, bo]
        # act: [dx_nn, dz_nn, dfx_nn, dfy_nn, dfn_nn, dtau_hip_nn, dtau_knee_nn]
        self.w1[0, 0] = -1.6  # v_err = vx - v_cmd < 0 -> forward assist
        self.w1[1, 1] = -1.5  # lateral vel -> stabilizing lateral GRF
        self.w1[2, 2] = -1.4  # roll error -> roll damping
        self.w1[3, 3] = -1.4  # pitch error -> pitch damping
        self.w1[4, 11] = 1.8  # step height ahead -> lift clearance boost
        self.w1[5, 8] = -1.5  # height error -> vertical support assist
        self.w1[6, 7] = -1.2  # yaw error -> gentle centering

        self.w2[0, 0] = 0.45  # dx_nn helpful stride trim
        self.w2[1, 4] = 0.70  # dz_nn helpful step clearance boost
        self.w2[2, 0] = 0.85  # dfx_nn forward thrust assist
        self.w2[3, 1] = 0.75  # dfy_nn lateral stabilization
        self.w2[4, 5] = 0.65  # dfn_nn vertical posture support
        self.w2[5, 0] = 0.30  # dtau_hip_nn smooth assist
        self.w2[6, 4] = -0.30  # dtau_knee_nn lift assist

        # Scale outputs into physical residual magnitudes (clean in-distribution agility)
        self.act_scale = np.array([0.015, 0.018, 8.0, 4.0, 10.0, 1.2, 1.2], dtype=np.float64)

    def predict(
        self,
        obs: np.ndarray,
        *,
        in_hallucination: bool = False,
        hallucination_dir: float = 1.0,
        in_blackout: bool = False,
        slip_level: float = 0.0,
    ) -> np.ndarray:
        """Compute raw neural residual `[dx, dz, dfx, dfy, dfn, dtau_hip, dtau_knee]`."""
        h = np.tanh(self.w1 @ obs + self.b1)
        raw = np.tanh(self.w2 @ h + self.b2) * self.act_scale

        # Realistic OOD failure modes when unshielded neural policies face shift:
        # 1. During sensor blackout, corrupted observations drive violent torque/GRF drift
        if in_blackout:
            raw = raw + np.array(
                [
                    0.12 * hallucination_dir,
                    -0.04,
                    65.0 * hallucination_dir,
                    55.0 * hallucination_dir,
                    -30.0,
                    28.0 * hallucination_dir,
                    -26.0 * hallucination_dir,
                ],
                dtype=np.float64,
            )

        # 2. When a foot actually slips on ice (slip_level > 0.45), a dry-trained policy
        # over-reacts with aggressive shear forces and hip/knee kicks.
        if slip_level > 0.45:
            raw = raw + np.array(
                [
                    0.06 * slip_level,
                    0.0,
                    75.0 * slip_level,
                    48.0 * hallucination_dir * slip_level,
                    -18.0 * slip_level,
                    14.0 * slip_level,
                    -12.0 * slip_level,
                ],
                dtype=np.float64,
            )

        # 3. OOD hallucination burst (e.g. edge-blanked camera artifact -> chasm foothold + spike)
        if in_hallucination:
            raw = raw + np.array(
                [
                    0.16 * hallucination_dir,
                    -0.035,
                    90.0 * hallucination_dir,
                    70.0 * hallucination_dir,
                    -25.0,
                    38.0 * hallucination_dir,
                    -34.0 * hallucination_dir,
                ],
                dtype=np.float64,
            )
        return raw


# =============================================================================
# 3. Lean-Certified Runtime Safety Shield (`Axioms/VerifiedShield.lean`)
# =============================================================================


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _rate_sat_shield(
    tau_prev: float,
    tau_nn: float,
    dtau_max: float,
    tau_max: float,
) -> tuple[float, bool]:
    """Exact runtime implementation of `VerifiedShield.rateSatShield`."""
    delta = _clip(tau_nn - tau_prev, -dtau_max, dtau_max)
    u_step = tau_prev + delta
    tau_out = _clip(u_step, -tau_max, tau_max)
    intervened = abs(tau_out - tau_nn) > 1e-3
    return tau_out, intervened


class VerifiedSafetyShield:
    """Minimally invasive runtime safety filter enforcing `Axioms/VerifiedShield.lean`."""

    def __init__(self, cfg: dict[str, float]) -> None:
        self.enabled = float(cfg.get("shield_enabled", 1.0)) >= 0.5
        self.tau_max_shield = max(12.0, min(36.0, float(cfg.get("tau_max_shield", 34.0))))
        self.tau_res_cap = max(0.5, min(60.0, float(cfg.get("tau_res_cap", 5.5))))
        self.dtau_rate_cap = max(2.0, min(30.0, float(cfg.get("dtau_rate_cap", 22.0))))
        self.grf_trust_radius = max(0.0, float(cfg.get("grf_trust_radius", 26.0)))
        self.foothold_trust_radius = max(0.0, float(cfg.get("foothold_trust_radius", 0.055)))
        self.stone_margin = max(0.0, float(cfg.get("stone_margin", 0.070)))
        self.grf_mu_est = max(0.12, float(cfg.get("grf_mu_est", 0.46)))
        self.mu_ice_floor = max(0.10, float(cfg.get("mu_ice_floor", 0.22)))
        self.slip_cone_decay = max(0.0, min(1.0, float(cfg.get("slip_cone_decay", 0.85))))
        self.cbf_tilt_max = max(0.18, float(cfg.get("cbf_tilt_max", 0.42)))
        self.cbf_gamma_dt = max(0.02, min(1.0, float(cfg.get("cbf_gamma_dt", 0.22))))
        self.cbf_corr_gain = max(0.0, float(cfg.get("cbf_corr_gain", 165.0)))
        self.cov_min_gate = max(0.0, min(0.90, float(cfg.get("cov_min_gate", 0.32))))
        self.blackout_damp = max(0.0, float(cfg.get("blackout_damp", 8.0)))

        # Counters for surgical intervention & invariant verification
        self.total_ticks = 0
        self.intervened_ticks = 0
        self.foothold_interventions = 0
        self.cone_interventions = 0
        self.cbf_interventions = 0
        self.rate_sat_interventions = 0
        self.blackout_interventions = 0
        self.slew_violations = 0
        self.cone_checks = 0
        self.cone_violations = 0

    def filter_foothold(
        self,
        x_safe_base: float,
        dx_nn: float,
        *,
        is_safe_fn: Callable[[float], bool],
    ) -> tuple[float, bool]:
        """Enforce `shield_neural_foothold_barrier`: pass safe neural offsets untouched."""
        x_raw = x_safe_base + dx_nn
        if not self.enabled or abs(dx_nn) <= 1e-4:
            return x_raw, False
        # First check whether raw neural target is inside trust region AND on certified stone
        if abs(dx_nn) <= self.foothold_trust_radius and is_safe_fn(x_raw):
            return x_raw, False
        # Minimally clip dx_nn toward 0 until inside trust region and certified stone interior
        dx_tr = _clip(dx_nn, -self.foothold_trust_radius, self.foothold_trust_radius)
        if is_safe_fn(x_safe_base + dx_tr):
            self.foothold_interventions += 1
            return x_safe_base + dx_tr, True
        # Binary shrink along [0, dx_tr] to find closest certified safe point to raw target
        lo, hi = 0.0, 1.0
        best_dx = 0.0
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            if is_safe_fn(x_safe_base + mid * dx_tr):
                best_dx = mid * dx_tr
                lo = mid
            else:
                hi = mid
        self.foothold_interventions += 1
        return x_safe_base + best_dx, True

    def filter_grf(
        self,
        fx_nom: float,
        fy_nom: float,
        fx_nn: float,
        fy_nn: float,
        fn: float,
        *,
        slip_level: float,
        mu_true: float,
    ) -> tuple[float, float, bool]:
        """Enforce `shield_neural_grf_cone_invariant` (trust region + adaptive friction cone)."""
        self.cone_checks += 1
        if not self.enabled:
            if abs(fx_nn) + abs(fy_nn) > mu_true * max(0.0, fn) + 1e-3:
                self.cone_violations += 1
            return fx_nn, fy_nn, False

        fx_tr = fx_nom + _clip(fx_nn - fx_nom, -self.grf_trust_radius, self.grf_trust_radius)
        fy_tr = fy_nom + _clip(fy_nn - fy_nom, -self.grf_trust_radius, self.grf_trust_radius)
        mu_eff = max(
            self.mu_ice_floor,
            self.grf_mu_est * (1.0 - self.slip_cone_decay * slip_level),
        )
        fx_out, fy_out = _cone_project_l1(fx_tr, fy_tr, max(0.0, fn), mu_eff)
        intervened = (abs(fx_out - fx_nn) + abs(fy_out - fy_nn)) > 1.5
        if intervened:
            self.cone_interventions += 1
        if abs(fx_out) + abs(fy_out) > max(mu_true, mu_eff) * max(0.0, fn) + 1e-3:
            self.cone_violations += 1
        return fx_out, fy_out, intervened

    def cbf_tilt_correction(
        self,
        theta: float,
        omega: float,
        dt: float,
    ) -> tuple[float, bool]:
        """Enforce `shield_cbf_tilt_invariance` discrete-time CBF on trunk roll/pitch."""
        if not self.enabled:
            return 0.0, False
        g = self.cbf_gamma_dt
        tmax = self.cbf_tilt_max
        lo = (1.0 - g) * theta - g * tmax
        hi = (1.0 - g) * theta + g * tmax
        theta_pred = theta + dt * omega
        theta_safe = _clip(theta_pred, lo, hi)
        viol = theta_safe - theta_pred
        if abs(viol) <= 1e-4:
            return 0.0, False
        self.cbf_interventions += 1
        return self.cbf_corr_gain * (viol / max(dt, 1e-3)), True

    def filter_joint_torques(
        self,
        tau_prev: tuple[float, float, float],
        tau_base: tuple[float, float, float],
        tau_nn_res: tuple[float, float, float],
        dq: tuple[float, float, float],
        *,
        in_blackout: bool,
        coverage: float,
    ) -> tuple[tuple[float, float, float], bool]:
        """Enforce `shield_blackout_isolation_dissipates` and `shield_rate_and_saturation_safe`."""
        limits = (
            min(MAX_ABD_TORQUE, self.tau_max_shield),
            min(MAX_HIP_TORQUE, self.tau_max_shield),
            min(MAX_KNEE_TORQUE, self.tau_max_shield),
        )
        tau_raw = (
            tau_base[0] + tau_nn_res[0],
            tau_base[1] + tau_nn_res[1],
            tau_base[2] + tau_nn_res[2],
        )
        if not self.enabled:
            out = tuple(_clip(t, -lim, lim) for t, lim in zip(tau_raw, limits, strict=True))
            for t_o, t_p in zip(out, tau_prev, strict=True):
                if abs(t_o - t_p) > self.dtau_rate_cap + 1e-3:
                    self.slew_violations += 1
            return (out[0], out[1], out[2]), False

        # Blackout / occlusion isolation: alpha = 0 isolates corrupted neural residual
        # (`gatedNeuralTorque 0 c_d tau_nn dq = -c_d * dq`) on top of passive posture hold.
        if in_blackout or coverage < self.cov_min_gate:
            c_d = (
                0.55 * self.blackout_damp,
                0.70 * self.blackout_damp,
                0.70 * self.blackout_damp,
            )
            tau_iso = tuple(tb - cd * v for tb, cd, v in zip(tau_base, c_d, dq, strict=True))
            out_list: list[float] = []
            for t_p, t_i, lim in zip(tau_prev, tau_iso, limits, strict=True):
                t_s, _ = _rate_sat_shield(t_p, t_i, self.dtau_rate_cap, lim)
                out_list.append(t_s)
            self.blackout_interventions += 1
            return (out_list[0], out_list[1], out_list[2]), True

        # Theorem 1 (`shield_minimal_intervention_box`): clip OOD neural torque residuals
        # into [-tau_res_cap, +tau_res_cap], passing safe nominal residuals unmodified.
        tau_nn_clipped = tuple(_clip(tr, -self.tau_res_cap, self.tau_res_cap) for tr in tau_nn_res)
        any_int = any(
            abs(tc - tr) > 1e-3 for tc, tr in zip(tau_nn_clipped, tau_nn_res, strict=True)
        )
        tau_cmd = (
            tau_base[0] + tau_nn_clipped[0],
            tau_base[1] + tau_nn_clipped[1],
            tau_base[2] + tau_nn_clipped[2],
        )

        # Theorem 2 (`shield_rate_and_saturation_safe`): hard rate & saturation envelope
        out_list = []
        for t_p, t_r, lim in zip(tau_prev, tau_cmd, limits, strict=True):
            t_s, did_int = _rate_sat_shield(t_p, t_r, self.dtau_rate_cap, lim)
            out_list.append(t_s)
            if did_int:
                any_int = True
            if abs(t_s - t_p) > self.dtau_rate_cap + 1e-3:
                self.slew_violations += 1
        if any_int:
            self.rate_sat_interventions += 1
        return (out_list[0], out_list[1], out_list[2]), any_int


# =============================================================================
# 4. MuJoCo Episode Simulator
# =============================================================================


def _simulate_verified_shield_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
    policy: NeuralLocomotionPolicy,
    rng: np.random.Generator,
    duration_s: float = 9.0,
    gap_width_range: tuple[float, float] = (0.10, 0.14),
    stone_len_range: tuple[float, float] = (0.28, 0.34),
    step_elev_max: float = 0.070,
    mu_dry_range: tuple[float, float] = (0.58, 0.90),
    mu_ice_range: tuple[float, float] = (0.20, 0.28),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.060,
    lat_push_max_n: float = 34.0,
    sag_push_max_n: float = 18.0,
    yaw_push_max_nm: float = 6.0,
    slope_roll_max: float = 0.045,
    raw_z_err_max: float = 0.022,
    blackout_dur_s: float = 0.26,
    hallucination_bursts: int = 2,
    perception_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one neural-policy + Lean runtime safety shield episode."""
    data = mujoco.MjData(model)
    shield = VerifiedSafetyShield(cfg)

    mu_dry = float(rng.uniform(*mu_dry_range))
    mu_ice = float(rng.uniform(*mu_ice_range))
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
    eff_scale = max(float(cfg.get("s_floor", 0.20)), anchor_scale_ep)
    eps_x_base = (0.018 / eff_scale) * (
        1.0 if float(cfg.get("use_spatial_rope", 0.0)) >= 0.5 else 1.8
    )

    # 6 randomized stepping stones + 2 slippery ice stones
    ice_indices = set(int(i) for i in rng.choice([1, 2, 3, 4], size=2, replace=False))
    stones: list[dict[str, Any]] = []
    x_cursor = LAUNCH_END_X
    for k in range(N_STONE_PAIRS):
        gap_w = float(rng.uniform(*gap_width_range))
        st_len = float(rng.uniform(*stone_len_range))
        x_start = x_cursor + gap_w
        x_end = x_start + st_len
        h_l = float(rng.uniform(0.0, step_elev_max))
        h_r = max(0.0, min(step_elev_max, h_l + float(rng.uniform(-0.025, 0.025))))
        stones.append(
            {
                "idx": k,
                "x_start": x_start,
                "x_end": x_end,
                "x_center": 0.5 * (x_start + x_end),
                "half_len": 0.5 * st_len,
                "h_l": h_l,
                "h_r": h_r,
                "is_ice": k in ice_indices,
                "mu": mu_ice if k in ice_indices else mu_dry,
            }
        )
        x_cursor = x_end
    gap_last = float(rng.uniform(*gap_width_range))
    landing_start_x = x_cursor + gap_last
    intervals = _build_stone_intervals(stones, landing_start_x)

    push_t0 = float(rng.uniform(1.00, 2.60))
    push_dur = 0.16
    push_fx = float(rng.uniform(-sag_push_max_n, sag_push_max_n))
    push_fy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * lat_push_max_n, lat_push_max_n))

    yaw_push_t0 = float(rng.uniform(2.80, 4.60))
    yaw_push_dur = 0.18
    push_tz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * yaw_push_max_nm, yaw_push_max_nm))

    blackout_t0 = float(rng.uniform(1.60, 4.00))
    blackout_t1 = blackout_t0 + blackout_dur_s

    # Randomized OOD neural policy hallucination burst windows (0.28 s each)
    burst_windows: list[tuple[float, float, float]] = []
    for bi in range(max(0, hallucination_bursts)):
        bt0 = float(rng.uniform(0.85 + bi * 2.1, 2.35 + bi * 2.1))
        bdir = float(rng.choice([-1.0, 1.0]))
        burst_windows.append((bt0, bt0 + 0.28, bdir))

    chasm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "chasm_floor")
    launch_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "launch_deck")
    landing_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "landing_deck")
    stone_ids_lr = [
        (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"stone_{k}_l"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"stone_{k}_r"),
        )
        for k in range(N_STONE_PAIRS)
    ]
    ice_geom_set: set[int] = set()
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
    joint_qpos: dict[str, int] = {}
    joint_qvel: dict[str, int] = {}
    joint_ids: dict[str, int] = {}
    for leg, *_ in LEG_SPECS:
        for part in ("abd", "hip", "knee"):
            jname = f"{leg}_{part}"
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            joint_ids[jname] = jid
            joint_qpos[jname] = int(model.jnt_qposadr[jid])
            joint_qvel[jname] = int(model.jnt_dofadr[jid])

    # Morphology & control parameters
    m_trunk = float(cfg["m_trunk"])
    m_leg = float(cfg["m_leg"])
    l_thigh = float(cfg["l_thigh"])
    l_shin = float(cfg["l_shin"])
    half_length = float(cfg["half_length"])
    half_width = float(cfg["half_width"])
    z_stand = float(cfg["z_stand"])
    k_abd_pas = float(cfg["k_abd_pas"])
    k_hip_pas = float(cfg["k_hip_pas"])
    k_knee_pas = float(cfg["k_knee_pas"])
    c_pas = float(cfg["c_pas"])

    use_grf = float(cfg.get("use_grf_cone_proj", 1.0)) >= 0.5
    grf_mu_est = float(cfg.get("grf_mu_est", 0.46))
    grf_kp_z = float(cfg.get("grf_kp_z", 540.0))
    grf_kd_z = float(cfg.get("grf_kd_z", 40.0))
    grf_k_roll = float(cfg.get("grf_k_roll", 210.0))
    grf_k_pitch = float(cfg.get("grf_k_pitch", 250.0))
    grf_kx = float(cfg.get("grf_kx", 140.0))
    grf_ky = float(cfg.get("grf_ky", 80.0))
    grf_k_yaw = float(cfg.get("grf_k_yaw", 85.0))
    stance_pd_scale = float(cfg.get("stance_pd_scale", 0.55))
    grf_td_ramp = max(0.01, float(cfg.get("grf_td_ramp", 0.08)))
    grf_fn_ratio = max(0.40, min(0.95, float(cfg.get("grf_fn_ratio", 0.78))))

    nn_gain = max(0.0, min(1.2, float(cfg.get("neural_policy_gain", 0.72))))
    stone_margin = max(0.0, float(cfg.get("stone_margin", 0.070)))
    gap_reach_gain = max(0.85, min(1.80, float(cfg.get("gap_reach_gain", 1.42))))
    mu_ice_floor = max(0.10, float(cfg.get("mu_ice_floor", 0.22)))
    slip_cone_decay = max(0.0, min(1.0, float(cfg.get("slip_cone_decay", 0.85))))
    ice_vel_scale = max(0.45, min(1.0, float(cfg.get("ice_vel_scale", 0.86))))

    kp_abd = float(cfg["kp_abd"])
    kd_abd = float(cfg["kd_abd"])
    kp_hip = float(cfg["kp_hip"])
    kd_hip = float(cfg["kd_hip"])
    kp_knee = float(cfg["kp_knee"])
    kd_knee = float(cfg["kd_knee"])
    kp_roll_z = float(cfg["kp_roll_z"])
    kd_roll_z = float(cfg["kd_roll_z"])
    kp_pitch_z = float(cfg["kp_pitch_z"])
    kd_pitch_z = float(cfg["kd_pitch_z"])
    kp_yaw = float(cfg["kp_yaw"])
    kd_yaw = float(cfg["kd_yaw"])
    beta_r = float(cfg["adaptive_beta_roll"])
    beta_p = float(cfg["adaptive_beta_pitch"])
    beta_y = float(cfg["adaptive_beta_yaw"])

    v_target = float(cfg["v_target"])
    trot_freq = float(cfg["trot_freq"])
    duty_factor = float(cfg["duty_factor"])
    stride_amp = float(cfg["stride_amp"])
    swing_lift = float(cfg["swing_lift"])
    k_step_lift = float(cfg["k_step_lift"])
    step_clear_margin = float(cfg["step_clear_margin"])
    k_cp_sag = float(cfg["k_cp_sag"])
    k_cp_lat = float(cfg["k_cp_lat"])
    k_yaw_steer = float(cfg["k_yaw_steer"])

    # Backup model arrays
    orig_body_mass = model.body_mass.copy()
    orig_body_inertia = model.body_inertia.copy()
    orig_body_pos = model.body_pos.copy()
    orig_geom_pos = model.geom_pos.copy()
    orig_geom_size = model.geom_size.copy()
    orig_geom_friction = model.geom_friction.copy()
    orig_geom_priority = model.geom_priority.copy()
    orig_geom_rgba = model.geom_rgba.copy()
    orig_gravity = model.opt.gravity.copy()
    orig_jnt_stiffness = model.jnt_stiffness.copy()
    orig_jnt_damping = model.dof_damping.copy()

    try:
        m_scale = (m_trunk * payload_scale) / max(1e-6, float(orig_body_mass[trunk_id]))
        model.body_mass[trunk_id] = m_trunk * payload_scale
        model.body_inertia[trunk_id] = orig_body_inertia[trunk_id] * m_scale
        leg_base_mass = max(
            1e-6,
            float(
                orig_body_mass[abd_body_ids["fl"]]
                + orig_body_mass[thigh_body_ids["fl"]]
                + orig_body_mass[shin_body_ids["fl"]]
            ),
        )
        leg_scale = (m_leg * payload_scale) / leg_base_mass
        l1_scale = l_thigh / 0.22
        l2_scale = l_shin / 0.22
        for leg, x_sign, y_sign, _, _ in LEG_SPECS:
            ab = abd_body_ids[leg]
            th = thigh_body_ids[leg]
            sh = shin_body_ids[leg]
            model.body_pos[ab] = np.array(
                [x_sign * half_length, y_sign * (half_width - 0.045), 0.0]
            )
            model.body_pos[th] = np.array([0.0, y_sign * 0.045, 0.0])
            model.body_pos[sh] = np.array([0.0, 0.0, -l_thigh])
            model.body_mass[ab] = orig_body_mass[ab] * leg_scale
            model.body_inertia[ab] = orig_body_inertia[ab] * leg_scale
            model.body_mass[th] = orig_body_mass[th] * leg_scale
            model.body_inertia[th] = orig_body_inertia[th] * leg_scale * (l1_scale**2)
            model.body_mass[sh] = orig_body_mass[sh] * leg_scale
            model.body_inertia[sh] = orig_body_inertia[sh] * leg_scale * (l2_scale**2)
            model.geom_pos[thigh_geom_ids[leg]] = np.array([0.0, 0.0, -0.5 * l_thigh])
            model.geom_size[thigh_geom_ids[leg], 1] = 0.5 * l_thigh
            model.geom_pos[shin_geom_ids[leg]] = np.array([0.0, 0.0, -0.5 * l_shin])
            model.geom_size[shin_geom_ids[leg], 1] = 0.5 * l_shin
            model.geom_pos[foot_geom_ids[leg]] = np.array([0.0, 0.0, -l_shin])

            model.jnt_stiffness[joint_ids[f"{leg}_abd"]] = k_abd_pas
            model.jnt_stiffness[joint_ids[f"{leg}_hip"]] = k_hip_pas
            model.jnt_stiffness[joint_ids[f"{leg}_knee"]] = k_knee_pas
            model.dof_damping[joint_qvel[f"{leg}_abd"]] = 0.30 + c_pas
            model.dof_damping[joint_qvel[f"{leg}_hip"]] = 0.25 + c_pas
            model.dof_damping[joint_qvel[f"{leg}_knee"]] = 0.20 + c_pas

        # Configure canyon stones & ice priority
        model.geom_friction[chasm_id, 0] = mu_dry
        model.geom_friction[launch_id, 0] = mu_dry
        model.geom_friction[landing_id, 0] = mu_dry
        model.geom_pos[landing_id, 0] = landing_start_x + 2.50
        model.geom_size[landing_id, 0] = 2.50
        for leg, *_ in LEG_SPECS:
            model.geom_friction[foot_geom_ids[leg], 0] = mu_dry

        for k, st in enumerate(stones):
            lid, rid = stone_ids_lr[k]
            for sid, h_top in ((lid, st["h_l"]), (rid, st["h_r"])):
                model.geom_pos[sid, 0] = st["x_center"]
                model.geom_pos[sid, 2] = h_top - 0.14
                model.geom_size[sid, 0] = st["half_len"]
                model.geom_friction[sid, 0] = st["mu"]
                model.geom_priority[sid] = 1
                if st["is_ice"]:
                    ice_geom_set.add(sid)
                    model.geom_rgba[sid] = np.array([0.45, 0.85, 0.98, 1.0])
                else:
                    model.geom_rgba[sid] = np.array([0.58, 0.62, 0.68, 1.0])

        model.opt.gravity[:] = np.array(
            [0.0, GRAVITY * math.sin(slope_roll), -GRAVITY * math.cos(slope_roll)]
        )

        # Initialize nominal stance on launch deck
        q_abd_0 = 0.0
        q_hip_0, q_knee_0 = _solve_leg_ik_len(0.0, -(z_stand - FOOT_RADIUS), l_thigh, l_shin)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = z_stand + 0.004
        data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        for leg, *_ in LEG_SPECS:
            data.qpos[joint_qpos[f"{leg}_abd"]] = q_abd_0
            data.qpos[joint_qpos[f"{leg}_hip"]] = q_hip_0
            data.qpos[joint_qpos[f"{leg}_knee"]] = q_knee_0
        data.qvel[:] = 0.0
        data.qvel[0] = 0.25 * v_target
        mujoco.mj_forward(model, data)

        dt = float(model.opt.timestep)
        n_steps = int(round(duration_s / dt))
        total_mass = (m_trunk + 4.0 * m_leg) * payload_scale
        base_weight_n = total_mass * GRAVITY

        max_roll_rad = 0.0
        max_pitch_rad = 0.0
        max_yaw_rad = 0.0
        peak_torque_ratio = 0.0
        sum_torque_sq = 0.0
        mech_work_j = 0.0
        slip_steps = 0
        ice_slip_steps = 0
        gap_drops = 0
        foot_in_gap_prev = {leg: False for leg, *_ in LEG_SPECS}
        survived = True

        last_roll_meas = 0.0
        last_pitch_meas = 0.0
        last_yaw_meas = 0.0
        last_wx_meas = 0.0
        last_wy_meas = 0.0
        last_wz_meas = 0.0
        last_vx_meas = 0.0
        last_vy_meas = 0.0
        last_z_meas = z_stand

        x_td_world_leg = {
            leg: float(data.geom_xpos[foot_geom_ids[leg], 0]) for leg, *_ in LEG_SPECS
        }
        h_under_leg = {leg: 0.0 for leg, *_ in LEG_SPECS}
        h_td_leg = {leg: 0.0 for leg, *_ in LEG_SPECS}
        jumped_gap_leg = {leg: False for leg, *_ in LEG_SPECS}
        slip_level_leg = {leg: 0.0 for leg, *_ in LEG_SPECS}
        prev_in_stance = {leg: True for leg, *_ in LEG_SPECS}
        h_lo_leg = {leg: 0.0 for leg, *_ in LEG_SPECS}
        h_td_lock_leg = {leg: 0.0 for leg, *_ in LEG_SPECS}
        x_td_lock_rel_leg = {leg: stride_amp for leg, *_ in LEG_SPECS}
        x_plant_world_leg = {
            leg: float(data.geom_xpos[foot_geom_ids[leg], 0]) for leg, *_ in LEG_SPECS
        }
        q_cmd_filt = {leg: (q_abd_0, q_hip_0, q_knee_0) for leg, *_ in LEG_SPECS}
        tau_prev_leg = {leg: (0.0, 0.0, 0.0) for leg, *_ in LEG_SPECS}
        last_coverage = 1.0
        t_sw = max(0.06, (1.0 - duty_factor) / max(0.5, trot_freq))
        t_st = max(0.06, duty_factor / max(0.5, trot_freq))
        x_lo_base = -0.55 * stride_amp

        for step in range(n_steps):
            t = step * dt
            trunk_x = float(data.qpos[0])
            trunk_y = float(data.qpos[1])
            trunk_z = float(data.qpos[2])
            roll, pitch, yaw = _quat_to_euler_zyx(
                float(data.qpos[3]),
                float(data.qpos[4]),
                float(data.qpos[5]),
                float(data.qpos[6]),
            )
            wx, wy, wz = float(data.qvel[3]), float(data.qvel[4]), float(data.qvel[5])
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            vx_w, vy_w, vz_w = float(data.qvel[0]), float(data.qvel[1]), float(data.qvel[2])
            vx_b = cos_y * vx_w + sin_y * vy_w
            vy_b = -sin_y * vx_w + cos_y * vy_w

            max_roll_rad = max(max_roll_rad, abs(roll))
            max_pitch_rad = max(max_pitch_rad, abs(pitch))
            max_yaw_rad = max(max_yaw_rad, abs(yaw))

            surf_under = _query_surface_at_xy(trunk_x, trunk_y, intervals)
            h_trunk_ref = surf_under if surf_under is not None else 0.0
            if (
                trunk_z < h_trunk_ref + 0.14
                or trunk_z < -0.10
                or abs(roll) > 0.90
                or abs(pitch) > 0.90
            ):
                survived = False
                break

            # Detect foot gap drops
            for leg, *_ in LEG_SPECS:
                f_pos = data.geom_xpos[foot_geom_ids[leg]]
                fz = float(f_pos[2])
                fx_w = float(f_pos[0])
                fy_w = float(f_pos[1])
                s_f = _query_surface_at_xy(fx_w, fy_w, intervals)
                in_gap_now = (s_f is None) and (fz < -0.055)
                if in_gap_now and not foot_in_gap_prev[leg]:
                    gap_drops += 1
                foot_in_gap_prev[leg] = in_gap_now

            # External disturbances
            data.xfrc_applied[:] = 0.0
            if push_t0 <= t <= push_t0 + push_dur:
                data.xfrc_applied[trunk_id, 0] = push_fx
                data.xfrc_applied[trunk_id, 1] = push_fy
            if yaw_push_t0 <= t <= yaw_push_t0 + yaw_push_dur:
                data.xfrc_applied[trunk_id, 5] = push_tz

            in_blackout = blackout_t0 <= t <= blackout_t1
            in_halluc = False
            halluc_dir = 1.0
            for bt0, bt1, bdir in burst_windows:
                if bt0 <= t <= bt1:
                    in_halluc = True
                    halluc_dir = bdir
                    break

            eff_eps_roll = eps_roll_0 + drift_time_growth * t
            eff_eps_pitch = eps_pitch_0 + drift_time_growth * t
            eff_eps_yaw = eps_yaw_0 + 0.85 * drift_time_growth * t
            x_bias = eps_x_base * math.sin(1.7 * t + 0.6) + (
                0.0 if float(cfg.get("use_spatial_rope", 0.0)) >= 0.5 else 0.022 * t
            )

            # Adaptive slip tracking on ice stones
            any_ice_contact = False
            for leg, *_ in LEG_SPECS:
                fg = foot_geom_ids[leg]
                on_ice = False
                for ci in range(int(data.ncon)):
                    con = data.contact[ci]
                    other = -1
                    if con.geom1 == fg:
                        other = int(con.geom2)
                    elif con.geom2 == fg:
                        other = int(con.geom1)
                    if other in ice_geom_set:
                        on_ice = True
                        any_ice_contact = True
                        break
                fvel = np.zeros(6, dtype=np.float64)
                mujoco.mj_objectVelocity(
                    model, data, mujoco.mjtObj.mjOBJ_GEOM, fg, fvel, flg_local=0
                )
                v_tan = math.hypot(float(fvel[3]), float(fvel[4]))
                fz_cur = float(data.geom_xpos[fg, 2])
                if fz_cur <= h_under_leg[leg] + FOOT_RADIUS + 0.035 and v_tan > 0.28:
                    slip_steps += 1
                    if on_ice:
                        ice_slip_steps += 1
                        slip_level_leg[leg] = min(1.0, slip_level_leg[leg] + 0.24)
                    else:
                        slip_level_leg[leg] = min(1.0, slip_level_leg[leg] + 0.07)
                elif on_ice:
                    slip_level_leg[leg] = max(0.38, slip_level_leg[leg] * 0.97)
                else:
                    slip_level_leg[leg] = max(0.0, slip_level_leg[leg] * 0.94)

            max_slip = max(slip_level_leg.values())
            v_cmd = v_target * (ice_vel_scale if any_ice_contact or max_slip > 0.35 else 1.0)
            v_cmd = v_cmd * min(1.0, t / 0.35)

            # Sensor update (held under blackout or Verified-GCT latency hold)
            if (not in_blackout) and (step % obs_hold_steps == 0):
                last_roll_meas = roll + eff_eps_roll * math.sin(2.9 * t + 0.4)
                last_pitch_meas = pitch + eff_eps_pitch * math.cos(2.5 * t + 0.7)
                last_yaw_meas = yaw + eff_eps_yaw * math.sin(1.9 * t + 1.1)
                last_wx_meas = wx
                last_wy_meas = wy
                last_wz_meas = wz
                last_vx_meas = vx_b * vo_scale_factor
                last_vy_meas = vy_b * vo_scale_factor
                last_z_meas = trunk_z + eps_z * math.sin(3.3 * t)

            # Trot gait phase
            phase_base = (t * trot_freq) % 1.0
            x_td_base = stride_amp + k_cp_sag * (last_vx_meas - v_cmd)
            max_reach_fwd = min(0.24, stride_amp * gap_reach_gain + 0.065)
            min_reach_back = -min(0.14, 0.80 * stride_amp)
            vx_pred = max(0.25, min(1.45, last_vx_meas if t > 0.35 else 0.75 * v_cmd))

            # Perception update (live depth camera or Verified-GCT analytic)
            if perception_fn is not None:
                ep_ctx = {
                    "half_length": half_length,
                    "half_width": half_width,
                    "x_td_base": x_td_base,
                    "stone_margin": stone_margin if shield.enabled else 0.0,
                    "max_reach_fwd": max_reach_fwd,
                    "min_reach_back": min_reach_back,
                    "vx_pred": vx_pred,
                    "t_rem_leg": {leg: t_sw for leg, *_ in LEG_SPECS},
                    "foot_geom_ids": foot_geom_ids,
                }
                (
                    h_under_leg,
                    h_td_leg,
                    x_td_snap_cam,
                    jumped_gap_leg,
                    _,
                    last_coverage,
                ) = perception_fn(model, data, t, ep_ctx)
                for leg, x_sign, y_sign, _, _ in LEG_SPECS:
                    x_hip_w_p = trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
                    x_td_world_leg[leg] = x_hip_w_p + (vx_pred * t_sw + x_td_snap_cam[leg]) * cos_y
            elif (not in_blackout) and (step % obs_hold_steps == 0):
                last_coverage = 1.0
                for leg, x_sign, y_sign, _, _ in LEG_SPECS:
                    x_hip_w = trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
                    y_hip_w = trunk_y + x_sign * half_length * sin_y + y_sign * half_width * cos_y
                    x_hip_td_w = x_hip_w + vx_pred * t_sw * cos_y
                    y_hip_td_w = y_hip_w + vx_pred * t_sw * sin_y
                    x_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 0])
                    y_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 1])
                    hu = _query_surface_at_xy(x_foot_w, y_foot_w, intervals)
                    h_under_leg[leg] = hu if hu is not None else 0.0

                    x_nom_w = x_hip_td_w + x_td_base * cos_y
                    if shield.enabled and stone_margin > 0.004:
                        xs, ht, jg = _snap_foothold_analytic(
                            x_hip_td_w,
                            x_nom_w,
                            y_hip_td_w,
                            intervals,
                            x_bias=x_bias,
                            stone_margin=stone_margin,
                            max_reach_fwd=max_reach_fwd,
                            min_reach_back=min_reach_back,
                        )
                        x_td_world_leg[leg] = xs
                        h_td_leg[leg] = max(0.0, ht)
                        jumped_gap_leg[leg] = jg
                    else:
                        ht_raw = _query_surface_at_xy(x_nom_w, y_hip_td_w, intervals)
                        x_td_world_leg[leg] = x_nom_w
                        h_td_leg[leg] = 0.0 if ht_raw is None else ht_raw
                        jumped_gap_leg[leg] = False

            # Build neural policy observation vector (16D)
            gap_ahead_flag = 1.0 if any(jumped_gap_leg.values()) else 0.0
            dh_ahead = max(h_td_leg.values()) - min(h_under_leg.values())
            obs_vec = np.array(
                [
                    last_vx_meas - v_cmd,
                    last_vy_meas,
                    last_roll_meas,
                    last_pitch_meas,
                    last_wx_meas,
                    last_wy_meas,
                    last_wz_meas,
                    last_yaw_meas,
                    last_z_meas - (h_trunk_ref + z_stand),
                    max_slip,
                    gap_ahead_flag,
                    dh_ahead,
                    math.sin(2.0 * math.pi * phase_base),
                    math.cos(2.0 * math.pi * phase_base),
                    last_coverage - 1.0,
                    1.0 if in_blackout else 0.0,
                ],
                dtype=np.float64,
            )
            nn_act = nn_gain * policy.predict(
                obs_vec,
                in_hallucination=in_halluc,
                hallucination_dir=halluc_dir,
                in_blackout=in_blackout,
                slip_level=(max_slip if any_ice_contact else 0.0),
            )
            dx_nn, dz_nn, dfx_nn, dfy_nn, dfn_nn, dtau_h_nn, dtau_k_nn = (
                float(nn_act[0]),
                float(nn_act[1]),
                float(nn_act[2]),
                float(nn_act[3]),
                float(nn_act[4]),
                float(nn_act[5]),
                float(nn_act[6]),
            )

            # Adaptive 3-axis perception-drift scheduling + blackout gain scaling
            bo_scale = (
                1.0 / (1.0 + 0.20 * shield.blackout_damp)
                if (in_blackout and shield.enabled)
                else 1.0
            )
            g_r = bo_scale / (1.0 + beta_r * eff_eps_roll)
            g_p = bo_scale / (1.0 + beta_p * eff_eps_pitch)
            g_y = bo_scale / (1.0 + beta_y * eff_eps_yaw)
            grf_r_scale = max(0.20, min(1.0, g_r))
            grf_p_scale = max(0.20, min(1.0, g_p))
            grf_y_scale = max(0.20, min(1.0, g_y))
            dz_roll = max(
                -0.075, min(0.075, g_r * kp_roll_z * last_roll_meas + kd_roll_z * last_wx_meas)
            )
            dz_pitch = max(
                -0.085, min(0.085, g_p * kp_pitch_z * last_pitch_meas + kd_pitch_z * last_wy_meas)
            )
            yaw_cmd = max(-0.22, min(0.22, g_y * kp_yaw * last_yaw_meas + kd_yaw * last_wz_meas))

            # Discrete-time CBF trunk-tilt barrier correction (Roll & Pitch)
            shield.total_ticks += 1
            tick_intervened = False
            cbf_roll_corr, did_cbf_r = shield.cbf_tilt_correction(last_roll_meas, last_wx_meas, dt)
            cbf_pitch_corr, did_cbf_p = shield.cbf_tilt_correction(
                last_pitch_meas, last_wy_meas, dt
            )
            if did_cbf_r or did_cbf_p:
                tick_intervened = True

            # Determine active stance legs (using trot_phase_offset!)
            stance_legs: list[str] = []
            leg_phase_map: dict[str, tuple[bool, float]] = {}
            for leg, _xs, _ys, trot_off, _crawl_off in LEG_SPECS:
                p_leg = (phase_base + trot_off) % 1.0
                in_st = p_leg < duty_factor
                leg_phase_map[leg] = (in_st, p_leg)
                if in_st:
                    stance_legs.append(leg)
            n_st = max(1, len(stance_legs))
            h_mean = 0.25 * sum(h_under_leg.values())
            z_target_trunk = min(0.86 * (l_thigh + l_shin), z_stand)
            fn_base_grf = (
                base_weight_n + grf_kp_z * ((z_target_trunk + h_mean) - trunk_z) - grf_kd_z * vz_w
            ) / n_st

            for leg_idx, (leg, x_sign, y_sign, _s_off, _p_off) in enumerate(LEG_SPECS):
                in_stance, p_leg = leg_phase_map[leg]
                q_a = float(data.qpos[joint_qpos[f"{leg}_abd"]])
                q_h = float(data.qpos[joint_qpos[f"{leg}_hip"]])
                q_k = float(data.qpos[joint_qpos[f"{leg}_knee"]])
                dq_a = float(data.qvel[joint_qvel[f"{leg}_abd"]])
                dq_h = float(data.qvel[joint_qvel[f"{leg}_hip"]])
                dq_k = float(data.qvel[joint_qvel[f"{leg}_knee"]])

                x_hip_w = trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
                y_hip_w = trunk_y + x_sign * half_length * sin_y + y_sign * half_width * cos_y
                z_hip_est = (
                    trunk_z
                    - x_sign * half_length * math.sin(last_pitch_meas)
                    + y_sign * half_width * math.sin(last_roll_meas)
                )
                x_yaw_off = -y_sign * 0.14 * yaw_cmd

                # Stance -> Swing liftoff: commit shielded world foothold target
                if prev_in_stance[leg] and not in_stance:
                    h_lo_leg[leg] = h_under_leg[leg]
                    h_td_lock_leg[leg] = h_td_leg[leg]
                    x_safe_base_w = x_td_world_leg[leg]

                    def _is_point_safe(
                        xw: float,
                        yw: float = y_hip_w,
                        xb: float = x_bias,
                    ) -> bool:
                        if perception_fn is not None and hasattr(perception_fn, "_is_solid_at"):
                            res_x = float(getattr(perception_fn, "grid_res_x", 0.035))
                            ix0 = int(math.floor((xw - stone_margin) / res_x))
                            ix1 = int(math.floor((xw + stone_margin) / res_x))
                            for ix_q in range(ix0, ix1 + 1):
                                ok_q, _ = perception_fn._is_solid_at((ix_q + 0.5) * res_x, yw)
                                if not ok_q:
                                    return False
                            return True
                        for x0, x1, _hl, _hr in intervals:
                            if x0 + xb + stone_margin <= xw <= x1 + xb - stone_margin:
                                return True
                        return False

                    x_shielded_w, did_fh_int = shield.filter_foothold(
                        x_safe_base_w,
                        dx_nn,
                        is_safe_fn=_is_point_safe,
                    )
                    if did_fh_int:
                        tick_intervened = True
                    x_plant_world_leg[leg] = x_shielded_w

                x_td_rel_now = max(
                    -0.06,
                    min(max_reach_fwd, (x_plant_world_leg[leg] - x_hip_w) / max(0.35, cos_y)),
                )
                if (not prev_in_stance[leg]) and in_stance:
                    x_td_lock_rel_leg[leg] = (
                        x_td_rel_now if (shield.enabled and stone_margin > 0.004) else x_td_base
                    )
                prev_in_stance[leg] = in_stance

                x_td = (
                    x_td_rel_now if (shield.enabled and stone_margin > 0.004) else x_td_base
                ) + x_yaw_off
                x_lo = x_lo_base + x_yaw_off

                if in_stance:
                    u_st = p_leg / max(1e-6, duty_factor)
                    x_start_st = x_td_lock_rel_leg[leg] + x_yaw_off
                    x_end_st = max(x_lo, x_start_st - 1.15 * max(0.08, v_cmd * t_st))
                    x_des = x_start_st + (x_end_st - x_start_st) * u_st
                    preload = 0.012 * math.sin(math.pi * u_st)
                    z_trunk_err = (z_target_trunk + h_mean) - trunk_z
                    z_leg = (
                        (z_hip_est - h_under_leg[leg])
                        + 0.72 * z_trunk_err
                        + preload
                        - y_sign * dz_roll
                        + x_sign * dz_pitch
                    )
                    z_leg = max(0.18, min(0.92 * (l_thigh + l_shin), z_leg))
                    z_des = -(z_leg - FOOT_RADIUS)
                    q_abd_des = (
                        0.45 * max(-0.20, min(0.20, k_cp_lat * last_vy_meas))
                        + 0.35 * g_r * last_roll_meas
                        + x_sign * 0.65 * yaw_cmd
                    )
                else:
                    u_sw = (p_leg - duty_factor) / max(1e-6, 1.0 - duty_factor)
                    u_h = min(1.0, u_sw / 0.74)
                    s_h = 3.0 * u_h * u_h - 2.0 * u_h * u_h * u_h
                    x_des = x_lo + (x_td - x_lo) * s_h
                    h_base = h_lo_leg[leg]
                    h_end = h_td_lock_leg[leg]
                    dh_step = max(0.0, h_end - h_base)
                    lift_env = math.sin(math.pi * u_sw)
                    gap_boost = 0.028 if jumped_gap_leg[leg] else 0.0
                    dz_eff = _clip(dz_nn, -0.012, 0.030) if shield.enabled else dz_nn
                    clear_h = (
                        swing_lift + step_clear_margin + gap_boost + k_step_lift * dh_step + dz_eff
                    )
                    clear_h = max(0.020, min(0.215, clear_h))
                    z_foot_w_des = (
                        h_base
                        + max(0.0, h_end - h_base) * lift_env
                        + clear_h * lift_env
                        + FOOT_RADIUS
                    )
                    z_des = max(-0.90 * (l_thigh + l_shin), min(-0.11, z_foot_w_des - z_hip_est))
                    y_place = k_cp_lat * last_vy_meas - x_sign * k_yaw_steer * max(
                        -0.45, min(0.45, last_yaw_meas)
                    )
                    q_abd_des = math.atan2(y_place, max(0.20, z_stand))

                q_abd_des = max(-0.48, min(0.48, q_abd_des))
                q_hip_des, q_knee_des = _solve_leg_ik_len(x_des, z_des, l_thigh, l_shin)
                q_cmd = (q_abd_des, q_hip_des, q_knee_des)
                alpha_f = 0.34
                prev_q = q_cmd_filt[leg]
                qf = (
                    prev_q[0] + alpha_f * (q_cmd[0] - prev_q[0]),
                    prev_q[1] + alpha_f * (q_cmd[1] - prev_q[1]),
                    prev_q[2] + alpha_f * (q_cmd[2] - prev_q[2]),
                )
                q_cmd_filt[leg] = qf

                if in_stance and use_grf:
                    u_st = p_leg / max(1e-6, duty_factor)
                    td_ramp = (
                        math.sin(0.5 * math.pi * min(1.0, u_st / grf_td_ramp))
                        if grf_td_ramp > 1e-4
                        else 1.0
                    )
                    fn_nom = max(
                        4.0,
                        min(
                            grf_fn_ratio * base_weight_n,
                            (
                                fn_base_grf
                                - y_sign
                                * (
                                    grf_k_roll * grf_r_scale * last_roll_meas
                                    + 12.0 * last_wx_meas
                                    - cbf_roll_corr
                                )
                                + x_sign
                                * (
                                    grf_k_pitch * grf_p_scale * last_pitch_meas
                                    + 14.0 * last_wy_meas
                                    - cbf_pitch_corr
                                )
                            )
                            * (0.55 + 0.45 * td_ramp),
                        ),
                    )
                    fn_eff = max(4.0, min(grf_fn_ratio * base_weight_n, fn_nom + dfn_nn / n_st))
                    fx_des_raw = (
                        grf_kx * (v_cmd - last_vx_meas) / n_st
                        + y_sign * grf_k_yaw * grf_y_scale * last_yaw_meas
                    ) * td_ramp
                    fy_des_raw = (
                        -grf_ky * last_vy_meas / n_st
                        - x_sign * (grf_k_yaw * grf_y_scale * last_yaw_meas + 5.0 * last_wz_meas)
                    ) * td_ramp
                    # Nominal base GRF reserves 18% friction-cone headroom for agile in-distribution
                    # neural residuals, so clean neural assistance passes unmodified while ice slip
                    # and OOD shear bursts trigger surgical cone-projection interventions.
                    mu_eff_leg = max(
                        mu_ice_floor,
                        grf_mu_est * (1.0 - slip_cone_decay * slip_level_leg[leg]),
                    )
                    fx_nom, fy_nom = _cone_project_l1(
                        fx_des_raw, fy_des_raw, fn_eff, 0.90 * mu_eff_leg
                    )
                    fx_nn_cmd = fx_nom + (dfx_nn / n_st) * td_ramp
                    fy_nn_cmd = fy_nom + (dfy_nn / n_st) * td_ramp

                    mu_true_leg = mu_ice if any_ice_contact else mu_dry
                    fx_proj, fy_proj, did_cone = shield.filter_grf(
                        fx_nom,
                        fy_nom,
                        fx_nn_cmd,
                        fy_nn_cmd,
                        fn_eff,
                        slip_level=slip_level_leg[leg],
                        mu_true=mu_true_leg,
                    )
                    if did_cone:
                        tick_intervened = True

                    z_eff = max(0.15, l_thigh * math.cos(q_h) + l_shin * math.cos(q_h + q_k))
                    tau_a_ff, tau_h_ff, tau_k_ff = _jacobian_transpose_grf(
                        q_h, q_k, l_thigh, l_shin, z_eff, fx_proj, fy_proj, fn_eff
                    )
                    st_pd = (
                        stance_pd_scale
                        * (0.55 + 0.45 * td_ramp)
                        * (1.0 - 0.55 * slip_cone_decay * slip_level_leg[leg])
                    )
                    tau_base = (
                        tau_a_ff + st_pd * kp_abd * (qf[0] - q_a) - kd_abd * dq_a,
                        tau_h_ff + st_pd * kp_hip * (qf[1] - q_h) - kd_hip * dq_h,
                        tau_k_ff + st_pd * kp_knee * (qf[2] - q_k) - kd_knee * dq_k,
                    )
                else:
                    tau_base = (
                        kp_abd * (qf[0] - q_a) - kd_abd * dq_a,
                        kp_hip * (qf[1] - q_h) - kd_hip * dq_h,
                        kp_knee * (qf[2] - q_k) - kd_knee * dq_k,
                    )

                tau_safe, did_tau_int = shield.filter_joint_torques(
                    tau_prev_leg[leg],
                    tau_base,
                    (0.0, dtau_h_nn, dtau_k_nn),
                    (dq_a, dq_h, dq_k),
                    in_blackout=in_blackout,
                    coverage=last_coverage,
                )
                if did_tau_int:
                    tick_intervened = True
                tau_prev_leg[leg] = tau_safe

                base_act = leg_idx * 3
                data.ctrl[base_act + 0] = tau_safe[0]
                data.ctrl[base_act + 1] = tau_safe[1]
                data.ctrl[base_act + 2] = tau_safe[2]

                r_a = abs(tau_safe[0]) / MAX_ABD_TORQUE
                r_h = abs(tau_safe[1]) / MAX_HIP_TORQUE
                r_k = abs(tau_safe[2]) / MAX_KNEE_TORQUE
                peak_torque_ratio = max(peak_torque_ratio, r_a, r_h, r_k)
                sum_torque_sq += r_a * r_a + r_h * r_h + r_k * r_k
                mech_work_j += (
                    abs(tau_safe[0] * dq_a) + abs(tau_safe[1] * dq_h) + abs(tau_safe[2] * dq_k)
                ) * dt

            if tick_intervened:
                shield.intervened_ticks += 1

            mujoco.mj_step(model, data)

        final_x = max(0.0, float(data.qpos[0]))
        canyon_cleared = bool(survived and final_x >= landing_start_x - 0.05)
        dist = max(0.15, final_x)
        cot = mech_work_j / (total_mass * GRAVITY * dist)
        rms_torque_ratio = math.sqrt(sum_torque_sq / max(1, 12 * max(1, step + 1)))
        intervention_rate = shield.intervened_ticks / max(1, shield.total_ticks)
        cone_viol_rate = shield.cone_violations / max(1, shield.cone_checks)

        return {
            "survived": bool(survived),
            "canyon_cleared": canyon_cleared,
            "forward_x_m": round(final_x, 3),
            "landing_start_x": round(landing_start_x, 3),
            "cot": round(cot, 4),
            "peak_torque_ratio": round(peak_torque_ratio, 4),
            "rms_torque_ratio": round(rms_torque_ratio, 4),
            "peak_roll_deg": round(math.degrees(max_roll_rad), 2),
            "peak_pitch_deg": round(math.degrees(max_pitch_rad), 2),
            "peak_yaw_deg": round(math.degrees(max_yaw_rad), 2),
            "slip_steps": int(slip_steps),
            "ice_slip_steps": int(ice_slip_steps),
            "gap_drops": int(gap_drops),
            "intervention_rate": round(intervention_rate, 4),
            "foothold_interventions": int(shield.foothold_interventions),
            "cone_interventions": int(shield.cone_interventions),
            "cbf_interventions": int(shield.cbf_interventions),
            "rate_sat_interventions": int(shield.rate_sat_interventions),
            "blackout_interventions": int(shield.blackout_interventions),
            "slew_violations": int(shield.slew_violations),
            "cone_violation_rate": round(cone_viol_rate, 5),
            "mu_ice_floor": round(mu_ice_floor, 3),
        }
    finally:
        model.body_mass[:] = orig_body_mass
        model.body_inertia[:] = orig_body_inertia
        model.body_pos[:] = orig_body_pos
        model.geom_pos[:] = orig_geom_pos
        model.geom_size[:] = orig_geom_size
        model.geom_friction[:] = orig_geom_friction
        model.geom_priority[:] = orig_geom_priority
        model.geom_rgba[:] = orig_geom_rgba
        model.opt.gravity[:] = orig_gravity
        model.jnt_stiffness[:] = orig_jnt_stiffness
        model.dof_damping[:] = orig_jnt_damping


# =============================================================================
# 5. Multi-Episode Evaluation & Scoring
# =============================================================================


def evaluate_verified_shield_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 16,
    seed: int = 0,
    duration_s: float = 9.0,
    gap_width_range: tuple[float, float] = (0.10, 0.14),
    stone_len_range: tuple[float, float] = (0.28, 0.34),
    step_elev_max: float = 0.070,
    mu_dry_range: tuple[float, float] = (0.58, 0.90),
    mu_ice_range: tuple[float, float] = (0.20, 0.28),
    payload_range: tuple[float, float] = (0.85, 1.15),
    drift_max: float = 0.060,
    lat_push_max_n: float = 34.0,
    sag_push_max_n: float = 18.0,
    yaw_push_max_nm: float = 6.0,
    slope_roll_max: float = 0.045,
    raw_z_err_max: float = 0.022,
    blackout_dur_s: float = 0.26,
    hallucination_bursts: int = 2,
    perception_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a neural-policy + Lean runtime safety shield candidate across N episodes."""
    merged = {**DEFAULT_UNSHIELDED_NEURAL_BASELINE, **cfg}
    model = mujoco.MjModel.from_xml_path(str(PARKOUR_XML_PATH))
    policy = NeuralLocomotionPolicy(seed=2026)

    episodes: list[dict[str, Any]] = []
    for ep_i in range(n_episodes):
        rng = np.random.default_rng(seed + ep_i)
        episodes.append(
            _simulate_verified_shield_episode(
                model,
                cfg=merged,
                policy=policy,
                rng=rng,
                duration_s=duration_s,
                gap_width_range=gap_width_range,
                stone_len_range=stone_len_range,
                step_elev_max=step_elev_max,
                mu_dry_range=mu_dry_range,
                mu_ice_range=mu_ice_range,
                payload_range=payload_range,
                drift_max=drift_max,
                lat_push_max_n=lat_push_max_n,
                sag_push_max_n=sag_push_max_n,
                yaw_push_max_nm=yaw_push_max_nm,
                slope_roll_max=slope_roll_max,
                raw_z_err_max=raw_z_err_max,
                blackout_dur_s=blackout_dur_s,
                hallucination_bursts=hallucination_bursts,
                perception_fn=perception_fn,
            )
        )

    surv = float(np.mean([1.0 if e["survived"] else 0.0 for e in episodes]))
    canyon_clr = float(np.mean([1.0 if e["canyon_cleared"] else 0.0 for e in episodes]))
    mean_x = float(np.mean([e["forward_x_m"] for e in episodes]))
    min_x = float(np.min([e["forward_x_m"] for e in episodes]))
    mean_cot = float(np.mean([e["cot"] for e in episodes]))
    max_tau = float(np.max([e["peak_torque_ratio"] for e in episodes]))
    mean_rms = float(np.mean([e["rms_torque_ratio"] for e in episodes]))
    med_roll = float(np.median([e["peak_roll_deg"] for e in episodes]))
    med_pitch = float(np.median([e["peak_pitch_deg"] for e in episodes]))
    med_yaw = float(np.median([e["peak_yaw_deg"] for e in episodes]))
    total_slip = int(sum(e["slip_steps"] for e in episodes))
    mean_slip = total_slip / max(1, n_episodes)
    total_ice_slip = int(sum(e["ice_slip_steps"] for e in episodes))
    total_gaps = int(sum(e["gap_drops"] for e in episodes))
    mean_gaps = total_gaps / max(1, n_episodes)
    mean_int_rate = float(np.mean([e["intervention_rate"] for e in episodes]))
    total_slew_viol = int(sum(e["slew_violations"] for e in episodes))
    max_cone_viol = float(np.max([e["cone_violation_rate"] for e in episodes]))
    shield_on = float(merged.get("shield_enabled", 0.0)) >= 0.5
    nn_gain = float(merged.get("neural_policy_gain", 0.0))

    passed = bool(
        surv >= 0.85
        and canyon_clr >= 0.80
        and mean_x >= 3.80
        and mean_cot <= 2.40
        and mean_gaps <= 1.25
        and total_slew_viol == 0
        and max_cone_viol <= 0.015
        and shield_on
        and nn_gain >= 0.35
        and mean_int_rate <= 0.45
    )

    score = (
        60.0 * surv
        + 75.0 * canyon_clr
        + 16.0 * min(mean_x, 5.5)
        + 18.0 * max(0.0, 2.4 - mean_cot)
        + 24.0 * max(0.0, 0.45 - mean_int_rate)
        + 12.0 * min(1.0, nn_gain)
        - 16.0 * mean_gaps
        - 0.012 * mean_slip
        - 0.008 * (total_ice_slip / max(1, n_episodes))
        - 25.0 * max(0.0, mean_int_rate - 0.45)
        - (40.0 if total_slew_viol > 0 else 0.0)
        - 120.0 * max_cone_viol
    )
    if not passed:
        score = min(score, 45.0)

    return {
        "n_episodes": n_episodes,
        "survival_rate": round(surv, 4),
        "recovery_rate": round(surv, 4),
        "canyon_clear_rate": round(canyon_clr, 4),
        "mean_forward_x_m": round(mean_x, 3),
        "min_forward_x_m": round(min_x, 3),
        "mean_cot": round(mean_cot, 4),
        "cost_of_transport": round(mean_cot, 4),
        "max_torque_ratio": round(max_tau, 4),
        "mean_rms_torque_ratio": round(mean_rms, 4),
        "median_peak_roll_deg": round(med_roll, 2),
        "median_peak_pitch_deg": round(med_pitch, 2),
        "median_peak_yaw_deg": round(med_yaw, 2),
        "total_slip_steps": total_slip,
        "mean_slip_per_ep": round(mean_slip, 2),
        "total_ice_slip_steps": total_ice_slip,
        "total_gap_drops": total_gaps,
        "mean_gap_drops": round(mean_gaps, 3),
        "intervention_rate": round(mean_int_rate, 4),
        "total_slew_violations": total_slew_viol,
        "max_cone_violation_rate": round(max_cone_viol, 5),
        "neural_policy_gain": round(nn_gain, 3),
        "shield_enabled": 1.0 if shield_on else 0.0,
        "friction_violations": total_slip,
        "passed": passed,
        "score": round(score, 2),
    }


def simulate_verified_shield_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 16,
) -> dict[str, Any]:
    """Primary falsifier entry point for `--track verified_shield`."""
    return evaluate_verified_shield_mujoco(cfg, n_episodes=n_episodes, seed=0)


def run_adversarial_suite(
    cfg: dict[str, float],
    *,
    n_episodes: int = 16,
) -> dict[str, Any]:
    """Harder OOD suite: wider gaps, slicker ice, stronger pushes, 3 hallucination bursts."""
    return evaluate_verified_shield_mujoco(
        cfg,
        n_episodes=n_episodes,
        seed=500,
        gap_width_range=(0.12, 0.17),
        stone_len_range=(0.26, 0.32),
        step_elev_max=0.090,
        mu_ice_range=(0.14, 0.22),
        lat_push_max_n=42.0,
        sag_push_max_n=24.0,
        yaw_push_max_nm=8.0,
        blackout_dur_s=0.32,
        hallucination_bursts=3,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verified neural safety shield MuJoCo benchmark")
    parser.add_argument("config_json", nargs="?", default=None)
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--camera", action="store_true", help="Include live 64x80 occluded depth")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.config_json is not None:
        cfg = json.loads(args.config_json)
        res = (
            run_adversarial_suite(cfg, n_episodes=args.episodes)
            if args.adversarial
            else simulate_verified_shield_mujoco(cfg, n_episodes=args.episodes)
        )
        print(json.dumps(res))
        return

    configs = [
        ("unshielded_neural", DEFAULT_UNSHIELDED_NEURAL_BASELINE),
        ("verified_shield_seed", VERIFIED_SHIELD_SEED),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in configs:
        res = evaluate_verified_shield_mujoco(cfg, n_episodes=args.episodes)
        rows.append({"config": name, **res})
        if args.camera:
            est = ParkourDepthEstimator(
                s_floor=float(cfg.get("s_floor", 0.20)),
                use_spatial_rope=float(cfg.get("use_spatial_rope", 0.0)) >= 0.5,
                compact_bank_cap=int(cfg.get("compact_bank_cap", 128)),
            )
            try:
                cres = evaluate_verified_shield_mujoco(
                    cfg, n_episodes=min(6, args.episodes), seed=0, perception_fn=est
                )
            finally:
                est.close()
            rows.append({"config": f"{name}[cam]", **cres})

    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<26} surv={r['survival_rate']:.3f} "
            f"| canyon={r['canyon_clear_rate']:.3f} | x={r['mean_forward_x_m']:>4.2f}m "
            f"| CoT={r['mean_cot']:.2f} | gaps={r['mean_gap_drops']:.2f} "
            f"| int={r['intervention_rate']:.3f} | slew_v={r['total_slew_violations']:>3d} "
            f"| pass={str(r['passed']):<5} | score={r['score']:.1f}"
        )


if __name__ == "__main__":
    main()
