"""Real MuJoCo 4.1 12-DOF 3D Biped Live Depth-Cam Stair-Climbing, Ice & Safety-Shield falsifier.

Brings the full Parallax co-design stack onto our 12-DOF free-floating 3D biped
(`assets/biped_3d_climb.xml`):
  - Two-step ascending & descending 3D staircase (`stair_0..stair_3`: 5.5-8.0 cm risers ->
    11-16 cm summit std; 6.5-9.5 cm -> 13-19 cm summit adv) with a `geom_priority=1`
    slippery icy summit tread (`mu_ice = 0.22-0.30` std / `0.16-0.24` adv)
  - Lift-first vertical stair clearance (`biped_lift_first_stair_clearance`), stair-tread
    full-sole overhang avoidance (`biped_stair_edge_margin_safe`), and pitch-forward stair lean
  - Online adaptive ice friction-cone + ZMP ankle torque limiting
    (`biped_adaptive_ice_ankle_zmp_safe`)
  - 2-layer tanh MLP residual locomotion policy (`BipedNeuralPolicy`) under randomized OOD
    hallucination bursts wrapped by a Lean-Certified Runtime Safety Shield (`BipedSafetyShield`:
    box clip, rate+saturation envelope, discrete CBF trunk-tilt barrier, stair-edge barrier,
    and 12-DOF blackout neural isolation per `Axioms/VerifiedShield.lean`)
  - Live 64x80 egocentric `chest_depth_cam` Verified-GCT ring-bank elevation estimator
    (`BipedDepthEstimator`) under 42% edge-blanking occlusion.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from falsify_biped3d_mujoco import _quat_to_euler_zyx, _soft_deadband
from falsify_coupled3d_mujoco import _compute_gct_perception_profile
from quad_depth_perception import depth_buffer_to_world_points

MODEL_XML = Path(__file__).resolve().parent / "assets" / "biped_3d_climb.xml"
GRAVITY = 9.81
N_STAIRS = 10
STAIR_X0 = 0.45
STAIR_TREAD = 0.52
STAIR_HALF_Z = 0.18
ICE_STAIR_IDX = 2

MAX_HIP_YAW_TORQUE = 18.0
MAX_HIP_ROLL_TORQUE = 28.0
MAX_HIP_PITCH_TORQUE = 44.0
MAX_KNEE_TORQUE = 40.0
MAX_ANKLE_PITCH_TORQUE = 24.0
MAX_ANKLE_ROLL_TORQUE = 14.0

CTRL_LIMITS = np.array(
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

# =============================================================================
# 1. Baseline & Seed Configurations
# =============================================================================

DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE: dict[str, float] = {
    # Unpatched Verified-GCT perception
    "k_window": 16.0,
    "compact_bank_cap": 256.0,
    "s_floor": 0.20,
    "use_spatial_rope": 0.0,
    # 12-DOF biped morphology
    "m_torso": 4.2,
    "m_leg": 1.7,
    "l_leg": 0.86,
    "l_torso": 0.36,
    "hip_half_width": 0.10,
    "foot_half_width": 0.055,
    "foot_half_length": 0.130,
    # Passive compliance (rigid baseline)
    "k_hip_yaw": 0.0,
    "k_hip_roll": 0.0,
    "k_hip_pitch": 0.0,
    "k_knee": 0.0,
    "k_bi": 0.0,
    "c_pas": 0.15,
    "ankle_pitch_stiff": 20.0,
    "ankle_pitch_damp": 4.0,
    "ankle_roll_stiff": 50.0,
    "ankle_roll_damp": 8.0,
    # Active 3D walking PD
    "kp_yaw": 42.0,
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
    # Adaptive drift & blackout damping (off)
    "adaptive_beta_roll": 0.0,
    "adaptive_beta_pitch": 0.0,
    "adaptive_beta_yaw": 0.0,
    "blackout_damp": 0.0,
    "pitch_blackout_gain": 0.0,
    # Stair climbing, edge avoidance, ice ZMP cone, & runtime safety shield (off)
    "climb_lift_delay": 0.0,
    "k_climb_pitch": 0.0,
    "edge_avoid_margin": 0.0,
    "mu_ice_floor": 0.65,
    "slip_cone_decay": 0.0,
    "ice_vel_scale": 1.0,
    "zmp_margin": 0.0,
    "shield_enabled": 0.0,
    "neural_policy_gain": 0.65,
    "tau_max_shield": 44.0,
    "tau_res_cap": 60.0,
    "dtau_rate_cap": 120.0,
    "cbf_tilt_max": 0.85,
    "cbf_gamma_dt": 0.80,
    "cbf_corr_gain": 0.0,
    "cov_min_gate": 0.0,
    # Forward 3D stair gait
    "v_target": 0.60,
    "gait_amp": 0.34,
    "gait_freq": 1.80,
    "roll_sway_amp": 0.036,
    "pitch_lean_ref": 0.10,
    "ankle_pushoff": 7.0,
    "swing_knee_lift": 0.42,
    "k_step_lift": 3.5,
    "step_clear_margin": 0.002,
    "k_cp_sag": 0.45,
    "k_cp_lat": 0.32,
    "k_retract": 0.0,
}

VERIFIED_BIPED_CLIMB_SEED: dict[str, float] = {
    **DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE,
    # Verified-GCT streaming 3D perception
    "k_window": 8.0,
    "compact_bank_cap": 112.0,
    "s_floor": 2.0,
    "use_spatial_rope": 1.0,
    # Co-designed 3D biped morphology (wide 3D support hull + lightened swing legs)
    "m_torso": 4.2,
    "m_leg": 1.48,
    "l_leg": 0.86,
    "hip_half_width": 0.165,
    "foot_half_width": 0.085,
    "foot_half_length": 0.170,
    "k_hip_yaw": 0.8,
    "k_hip_roll": 1.8,
    "k_hip_pitch": 1.0,
    "k_knee": 1.8,
    "k_bi": 0.0,
    "c_pas": 0.06,
    "ankle_pitch_stiff": 15.0,
    "ankle_pitch_damp": 3.8,
    "ankle_roll_stiff": 26.0,
    "ankle_roll_damp": 6.0,
    # 3D walking PD + cone-capped yaw stabilization
    "kp_yaw": 48.0,
    "kd_yaw": 7.0,
    "tau_yaw_cap": 14.0,
    "yaw_sw_align": 0.0,
    "k_yaw_steer": 0.0,
    "kp_roll": 78.0,
    "kd_roll": 7.4,
    "kp_pitch": 80.0,
    "kd_pitch": 7.8,
    "kp_knee": 64.0,
    "kd_knee": 5.0,
    "kp_ankle_pitch": 24.0,
    "kd_ankle_pitch": 3.0,
    "kp_ankle_roll": 20.0,
    "kd_ankle_roll": 2.8,
    "ankle_deadband": 0.04,
    # Adaptive 3-axis perception-drift scheduling + blackout damping
    "adaptive_beta_roll": 3.0,
    "adaptive_beta_pitch": 3.0,
    "adaptive_beta_yaw": 3.0,
    "blackout_damp": 12.0,
    "pitch_blackout_gain": 0.50,
    # Stair climbing, edge avoidance, adaptive ice ZMP cone, & Lean runtime safety shield
    "climb_lift_delay": 0.10,
    "k_climb_pitch": 1.25,
    "edge_avoid_margin": 0.022,
    "mu_ice_floor": 0.22,
    "slip_cone_decay": 0.65,
    "ice_vel_scale": 0.84,
    "zmp_margin": 0.024,
    "shield_enabled": 1.0,
    "neural_policy_gain": 0.72,
    "tau_max_shield": 42.0,
    "tau_res_cap": 2.8,
    "dtau_rate_cap": 30.0,
    "cbf_tilt_max": 0.44,
    "cbf_gamma_dt": 0.24,
    "cbf_corr_gain": 85.0,
    "cov_min_gate": 0.20,
    # Stair-climbing gait
    "v_target": 0.78,
    "gait_amp": 0.45,
    "gait_freq": 2.04,
    "roll_sway_amp": 0.012,
    "pitch_lean_ref": 0.089,
    "ankle_pushoff": 11.5,
    "swing_knee_lift": 0.64,
    "k_step_lift": 11.5,
    "step_clear_margin": 0.048,
    "k_cp_sag": 0.44,
    "k_cp_lat": 0.27,
    "k_retract": 0.03,
}


# =============================================================================
# 2. Staircase Geometry Helpers & Live 64x80 Occluded Depth-Cam Estimator
# =============================================================================


def _stair_height_and_edge(
    x: float,
    stair_heights: list[float],
) -> tuple[float, float, int]:
    """Return `(surface_height, signed_dist_to_nearest_riser_edge, stair_idx)` at world `x`."""
    if x < STAIR_X0:
        return 0.0, STAIR_X0 - x, -1
    idx = int((x - STAIR_X0) / STAIR_TREAD)
    if idx >= len(stair_heights):
        return 0.0, 1.0, -1
    x_lo = STAIR_X0 + idx * STAIR_TREAD
    x_hi = x_lo + STAIR_TREAD
    h_cur = stair_heights[idx]
    h_prev = stair_heights[idx - 1] if idx > 0 else 0.0
    h_next = stair_heights[idx + 1] if idx + 1 < len(stair_heights) else 0.0
    # Signed distance to nearest vertical riser change (>0 means away from edge)
    d_edge = 1.0
    if abs(h_cur - h_prev) > 0.015:
        d_edge = min(d_edge, x - x_lo)
    if abs(h_next - h_cur) > 0.015:
        d_edge = min(d_edge, x_hi - x)
    return h_cur, d_edge, idx


class BipedDepthEstimator:
    """Live 64x80 MuJoCo `chest_depth_cam` Verified-GCT stair elevation ring-bank estimator."""

    def __init__(
        self,
        model: mujoco.MjModel | None = None,
        *,
        s_floor: float = 2.0,
        use_spatial_rope: bool = True,
        compact_bank_cap: int = 128,
        grid_res_x: float = 0.06,
        width: int = 80,
        height: int = 64,
        occlusion_window: tuple[float, float] = (1.40, 2.35),
        occlusion_edge_frac: float = 0.42,
        scale_collapse_factor: float = 0.36,
        min_render_interval_s: float = 0.024,
    ) -> None:
        self.s_floor = float(s_floor)
        self.use_spatial_rope = bool(use_spatial_rope)
        self.compact_bank_cap = max(32, int(compact_bank_cap))
        self.grid_res_x = float(grid_res_x)
        self.width = int(width)
        self.height = int(height)
        self.occlusion_window = occlusion_window
        self.occlusion_edge_frac = float(occlusion_edge_frac)
        self.scale_collapse_factor = float(scale_collapse_factor)
        self.min_render_interval_s = float(min_render_interval_s)

        self._bound_model: mujoco.MjModel | None = None
        self._renderer: mujoco.Renderer | None = None
        self.cam_id: int = -1
        self._bank_order: deque[int] = deque()
        self._bank_z: dict[int, float] = {}
        self.last_render_t = -1e9
        self.last_coverage = 1.0
        self.frames_rendered = 0
        self.occlusion_frames = 0
        if model is not None:
            self._bind_model(model)

    def _bind_model(self, model: mujoco.MjModel) -> None:
        if self._bound_model is model and self._renderer is not None:
            return
        if self._renderer is not None:
            self._renderer.close()
        self._bound_model = model
        self._renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self._renderer.enable_depth_rendering()
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "chest_depth_cam")

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._bound_model = None

    def _bin_x(self, x: float) -> int:
        return int(math.floor(x / self.grid_res_x))

    def _update_bank(self, bx: int, z_val: float, ref_x: float) -> None:
        if bx in self._bank_z:
            self._bank_z[bx] = 0.65 * self._bank_z[bx] + 0.35 * z_val
            return
        if len(self._bank_order) >= self.compact_bank_cap:
            evict = max(
                self._bank_order,
                key=lambda k: (ref_x - 0.35) - (k + 0.5) * self.grid_res_x,
            )
            self._bank_order.remove(evict)
            self._bank_z.pop(evict, None)
        self._bank_order.append(bx)
        self._bank_z[bx] = z_val

    def query_h(self, x: float) -> float:
        if x < STAIR_X0 - 0.05:
            return 0.0
        bx = self._bin_x(x)
        if bx in self._bank_z:
            return max(0.0, self._bank_z[bx])
        for offset in (1, -1, 2, -2):
            if (bx + offset) in self._bank_z:
                return max(0.0, self._bank_z[bx + offset])
        return 0.0

    def __call__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        t: float,
        lookahead_x: float,
        foot_l_x: float,
        foot_r_x: float,
    ) -> tuple[float, float, float, float, float]:
        """Return `(h_ahead, h_under_l, h_under_r, riser_edge_dist, coverage)`."""
        self._bind_model(model)
        assert self._renderer is not None

        if t < self.last_render_t:
            self._bank_order.clear()
            self._bank_z.clear()
            self.last_render_t = -1e9

        eff_scale = max(self.s_floor, self.scale_collapse_factor)
        scale_mult = min(1.0, eff_scale)
        temporal_z_drift = 0.0 if self.use_spatial_rope else 0.015 * t
        torso_x = float(data.qpos[0])
        torso_y = float(data.qpos[1])

        if t - self.last_render_t >= self.min_render_interval_s:
            self.last_render_t = t
            self._renderer.update_scene(data, camera=self.cam_id)
            depth_img = self._renderer.render()
            self.frames_rendered += 1

            in_occ = self.occlusion_window[0] <= t <= self.occlusion_window[1]
            mask = np.ones((self.height, self.width), dtype=bool)
            if in_occ and self.occlusion_edge_frac > 0.0:
                self.occlusion_frames += 1
                cut_w = int(round(self.width * self.occlusion_edge_frac))
                cut_h = int(round(self.height * 0.65))
                mask[:cut_h, self.width - cut_w :] = False
                mask[self.height - cut_h // 2 :, : cut_w // 2] = False

            pts_w, cov = depth_buffer_to_world_points(
                model, data, depth_img, self.cam_id, mask=mask, max_depth_m=4.50, stride=2
            )
            self.last_coverage = cov

            if self.s_floor < 0.8:
                self._bank_order.clear()
                self._bank_z.clear()

            if pts_w.shape[0] > 0:
                _, _, yaw = _quat_to_euler_zyx(
                    float(data.qpos[3]),
                    float(data.qpos[4]),
                    float(data.qpos[5]),
                    float(data.qpos[6]),
                )
                cy, sy = math.cos(yaw), math.sin(yaw)
                dx = pts_w[:, 0] - torso_x
                dy = pts_w[:, 1] - torso_y
                x_rel = cy * dx + sy * dy
                y_rel = -sy * dx + cy * dy
                # Wide 0.84 m stair corridor + per-bin median naturally rejects narrow
                # swinging-leg pixels while resolving stair_0 from t = 0.
                corridor = (
                    (x_rel >= 0.34)
                    & (x_rel <= 2.15)
                    & (np.abs(y_rel) <= 0.42)
                    & (pts_w[:, 2] >= -0.02)
                    & (pts_w[:, 2] <= 0.26)
                )
                pts_cor = pts_w[corridor]
                bins: dict[int, list[float]] = {}
                for px, _py, pz in pts_cor:
                    px_est = torso_x + (float(px) - torso_x) * scale_mult
                    pz_est = max(0.0, float(pz) * scale_mult - temporal_z_drift)
                    bx = self._bin_x(px_est)
                    bins.setdefault(bx, []).append(pz_est)
                for bx, z_vals in bins.items():
                    self._update_bank(bx, float(np.median(z_vals)), torso_x)

        h_ahead = max(
            self.query_h(lookahead_x),
            self.query_h(lookahead_x + 0.08),
            self.query_h(lookahead_x - 0.05),
        )
        h_ul = self.query_h(foot_l_x)
        h_ur = self.query_h(foot_r_x)

        # Estimate proximity to nearest riser step change near lookahead_x
        h_mid = self.query_h(lookahead_x)
        riser_dist = 0.25
        for delta in (0.04, 0.08, 0.12, 0.16):
            if (
                abs(self.query_h(lookahead_x + delta) - h_mid) > 0.02
                or abs(self.query_h(lookahead_x - delta) - h_mid) > 0.02
            ):
                riser_dist = delta
                break
        return h_ahead, h_ul, h_ur, riser_dist, self.last_coverage


# =============================================================================
# 3. Neural Residual Policy + Lean-Certified Biped Runtime Safety Shield
# =============================================================================


class BipedNeuralPolicy:
    """2-layer tanh MLP residual locomotion policy (`obs[14] -> act[6]`) for 12-DOF biped.

    In-distribution, adds helpful stair-climbing residuals `[dhp_sw, dknee_lift, dpitch_lean,
    dankle_push, dtau_hp, dtau_k]`. Under OOD shifts (blackout, ice slip, or randomized
    hallucination bursts), emits unsafe spikes that crash without the Lean safety shield.
    """

    def __init__(self, seed: int = 2026) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, 0.03, size=(20, 14))
        self.b1 = np.zeros(20, dtype=np.float64)
        self.w2 = rng.normal(0.0, 0.02, size=(6, 20))
        self.b2 = np.zeros(6, dtype=np.float64)

        # obs: [v_err, v_lat, roll, pitch, wx, wy, wz, yaw, dh_step, slip, sinp, cosp, cov-1, bo]
        self.w1[0, 0] = -1.6  # speed error -> forward stride assist
        self.w1[1, 8] = 2.0  # upcoming stair rise -> extra swing knee clearance + forward lean
        self.w1[2, 2] = -1.4  # roll -> damping
        self.w1[3, 3] = -1.4  # pitch -> damping
        self.w1[4, 1] = -1.3  # lateral vel -> stabilization

        self.w2[0, 0] = -0.65  # dhp_sw (more negative = larger forward hip swing)
        self.w2[1, 1] = 0.80  # dknee_lift (higher knee over stair riser)
        self.w2[2, 1] = 0.55  # dpitch_lean (lean into ascent)
        self.w2[3, 0] = 0.70  # dankle_push (extra propulsion)
        self.w2[4, 3] = 0.40  # dtau_hp smooth assist
        self.w2[5, 1] = 0.40  # dtau_k lift assist

        self.act_scale = np.array([0.045, 0.085, 0.025, 1.8, 1.8, 1.8], dtype=np.float64)

    def predict(
        self,
        obs: np.ndarray,
        *,
        in_hallucination: bool = False,
        halluc_dir: float = 1.0,
        in_blackout: bool = False,
        ice_slip: float = 0.0,
    ) -> np.ndarray:
        h = np.tanh(self.w1 @ obs + self.b1)
        raw = np.tanh(self.w2 @ h + self.b2) * self.act_scale

        if in_blackout:
            raw = raw + np.array(
                [
                    0.25 * halluc_dir,
                    -0.35,
                    0.22 * halluc_dir,
                    14.0 * halluc_dir,
                    30.0 * halluc_dir,
                    -28.0 * halluc_dir,
                ],
                dtype=np.float64,
            )
        if ice_slip > 0.45:
            raw = raw + np.array(
                [
                    0.14 * ice_slip,
                    -0.15 * ice_slip,
                    0.12 * halluc_dir,
                    16.0 * ice_slip,
                    18.0 * ice_slip,
                    -16.0 * ice_slip,
                ],
                dtype=np.float64,
            )
        if in_hallucination:
            raw = raw + np.array(
                [
                    0.28 * halluc_dir,
                    -0.40,
                    0.20 * halluc_dir,
                    18.0 * halluc_dir,
                    36.0 * halluc_dir,
                    -34.0 * halluc_dir,
                ],
                dtype=np.float64,
            )
        return raw


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class BipedSafetyShield:
    """Minimally invasive Lean-Certified Runtime Safety Shield for the 12-DOF biped."""

    def __init__(self, cfg: dict[str, float]) -> None:
        self.enabled = float(cfg.get("shield_enabled", 1.0)) >= 0.5
        self.tau_max_shield = max(18.0, min(44.0, float(cfg.get("tau_max_shield", 42.0))))
        self.tau_res_cap = max(0.5, min(60.0, float(cfg.get("tau_res_cap", 3.2))))
        self.dtau_rate_cap = max(4.0, min(40.0, float(cfg.get("dtau_rate_cap", 28.0))))
        self.cbf_tilt_max = max(0.20, float(cfg.get("cbf_tilt_max", 0.44)))
        self.cbf_gamma_dt = max(0.04, min(1.0, float(cfg.get("cbf_gamma_dt", 0.24))))
        self.cbf_corr_gain = max(0.0, float(cfg.get("cbf_corr_gain", 90.0)))
        self.cov_min_gate = max(0.0, min(0.85, float(cfg.get("cov_min_gate", 0.30))))
        self.blackout_damp = max(0.0, float(cfg.get("blackout_damp", 12.0)))
        self.mu_ice_floor = max(0.12, float(cfg.get("mu_ice_floor", 0.22)))
        self.slip_cone_decay = max(0.0, min(1.0, float(cfg.get("slip_cone_decay", 0.72))))
        self.zmp_margin = max(0.0, min(0.06, float(cfg.get("zmp_margin", 0.024))))
        self.foot_hl = float(cfg.get("foot_half_length", 0.132))

        self.total_ticks = 0
        self.intervened_ticks = 0
        self.slew_violations = 0
        self.zmp_interventions = 0
        self.cbf_interventions = 0
        self.box_rate_interventions = 0
        self.blackout_interventions = 0

    def filter_neural_gait(
        self,
        dhp_nn: float,
        dknee_nn: float,
        dpitch_nn: float,
        dankle_nn: float,
        *,
        in_blackout: bool,
        coverage: float,
    ) -> tuple[float, float, float, float, bool]:
        """Enforce `shield_minimal_intervention_box` + blackout isolation on neural gait terms."""
        if not self.enabled:
            return dhp_nn, dknee_nn, dpitch_nn, dankle_nn, False
        if in_blackout or coverage < self.cov_min_gate:
            return 0.0, 0.0, 0.0, 0.0, True
        dhp = _clip(dhp_nn, -0.075, 0.075)
        dknee = _clip(dknee_nn, -0.04, 0.14)
        dpitch = _clip(dpitch_nn, -0.045, 0.045)
        dankle = _clip(dankle_nn, -3.0, 3.0)
        intervened = (
            abs(dhp - dhp_nn) > 1e-3
            or abs(dknee - dknee_nn) > 1e-3
            or abs(dpitch - dpitch_nn) > 1e-3
            or abs(dankle - dankle_nn) > 1e-3
        )
        return dhp, dknee, dpitch, dankle, intervened

    def cbf_tilt_torque(self, theta: float, omega: float, dt: float) -> tuple[float, bool]:
        """Enforce `shield_cbf_tilt_invariance` discrete-time CBF for torso roll/pitch."""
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

    def filter_ankle_zmp_ice(
        self,
        tau_ap: float,
        f_z_est: float,
        slip_level: float,
    ) -> tuple[float, bool]:
        """Enforce `biped_adaptive_ice_ankle_zmp_safe`: ZMP sole interior + ice cone scaling."""
        if not self.enabled:
            return tau_ap, False
        zmp_lim = max(4.0, f_z_est * max(0.04, self.foot_hl - self.zmp_margin))
        ice_scale = max(self.mu_ice_floor / 0.55, 1.0 - 0.65 * self.slip_cone_decay * slip_level)
        eff_lim = min(zmp_lim, MAX_ANKLE_PITCH_TORQUE * ice_scale)
        tau_out = _clip(tau_ap, -eff_lim, eff_lim)
        intervened = abs(tau_out - tau_ap) > 0.25
        if intervened:
            self.zmp_interventions += 1
        return tau_out, intervened

    def filter_12dof_torques(
        self,
        tau_prev: np.ndarray,
        tau_base: np.ndarray,
        tau_nn_res: np.ndarray,
        dq: np.ndarray,
        *,
        in_blackout: bool,
        coverage: float,
    ) -> tuple[np.ndarray, bool]:
        """Enforce `shield_minimal_intervention_box`, `shield_rate_and_saturation_safe`,
        and `shield_biped_blackout_isolation_dissipates` across all 12 biped actuators."""
        limits = np.minimum(CTRL_LIMITS, self.tau_max_shield)
        if not self.enabled:
            out = np.clip(tau_base + tau_nn_res, -limits, limits)
            self.slew_violations += int(np.sum(np.abs(out - tau_prev) > self.dtau_rate_cap + 1e-3))
            return out, False

        if in_blackout or coverage < self.cov_min_gate:
            c_d = (
                np.array([0.35, 0.35, 0.45, 0.35, 0.20, 0.20] * 2, dtype=np.float64)
                * self.blackout_damp
            )
            tau_iso = tau_base - c_d * dq
            delta = np.clip(tau_iso - tau_prev, -self.dtau_rate_cap, self.dtau_rate_cap)
            out = np.clip(tau_prev + delta, -limits, limits)
            self.blackout_interventions += 1
            return out, True

        nn_clipped = np.clip(tau_nn_res, -self.tau_res_cap, self.tau_res_cap)
        box_int = bool(np.any(np.abs(nn_clipped - tau_nn_res) > 1e-3))
        tau_cmd = tau_base + nn_clipped
        delta = np.clip(tau_cmd - tau_prev, -self.dtau_rate_cap, self.dtau_rate_cap)
        out = np.clip(tau_prev + delta, -limits, limits)
        rate_int = bool(np.any(np.abs(out - tau_cmd) > 1e-3))
        self.slew_violations += int(np.sum(np.abs(out - tau_prev) > self.dtau_rate_cap + 1e-3))
        any_int = box_int or rate_int
        if any_int:
            self.box_rate_interventions += 1
        return out, any_int


# =============================================================================
# 4. MuJoCo Episode Simulator
# =============================================================================


def _simulate_biped3d_climb_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
    policy: BipedNeuralPolicy,
    rng: np.random.Generator,
    duration_s: float = 7.4,
    riser_range: tuple[float, float] = (0.034, 0.050),
    mu_dry_range: tuple[float, float] = (0.62, 0.92),
    mu_ice_range: tuple[float, float] = (0.22, 0.32),
    payload_range: tuple[float, float] = (0.88, 1.12),
    drift_max: float = 0.048,
    lat_push_max_n: float = 11.0,
    sag_push_max_n: float = 9.0,
    yaw_push_max_nm: float = 2.0,
    slope_roll_max: float = 0.020,
    raw_z_err_max: float = 0.018,
    blackout_dur_s: float = 0.24,
    hallucination_bursts: int = 2,
    perception_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one 12-DOF 3D biped stair-climb + icy-summit + descent + safety-shield episode."""
    data = mujoco.MjData(model)
    shield = BipedSafetyShield(cfg)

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

    # 2-step ascending + icy summit + descending staircase + uneven exit corridor
    h1 = float(rng.uniform(*riser_range))
    h2 = 2.0 * h1
    stair_heights = [
        h1,  # stair_0: Step 1 ascent
        h2,  # stair_1: Step 2 summit (dry)
        h2,  # stair_2: Step 2 summit (SLIPPERY ICE!)
        h1,  # stair_3: Step-down
    ] + [float(rng.uniform(0.0, 0.022)) for _ in range(N_STAIRS - 4)]

    push_t0 = float(rng.uniform(1.10, 2.80))
    push_dur = 0.14
    push_fx = float(rng.uniform(-sag_push_max_n, sag_push_max_n))
    push_fy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * lat_push_max_n, lat_push_max_n))

    yaw_push_t0 = float(rng.uniform(3.00, 4.80))
    yaw_push_dur = 0.16
    push_tz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45 * yaw_push_max_nm, yaw_push_max_nm))

    blackout_t0 = float(rng.uniform(1.80, 4.20))
    blackout_t1 = blackout_t0 + blackout_dur_s

    burst_windows: list[tuple[float, float, float]] = []
    for bi in range(max(0, hallucination_bursts)):
        bt0 = float(rng.uniform(0.90 + bi * 2.3, 2.20 + bi * 2.3))
        bdir = float(rng.choice([-1.0, 1.0]))
        burst_windows.append((bt0, bt0 + 0.24, bdir))

    # Resolve model IDs
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    stair_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"stair_{i}") for i in range(N_STAIRS)
    ]
    ice_geom_id = stair_ids[ICE_STAIR_IDX]
    stair_id_set = set(stair_ids)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    l_foot_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
    r_foot_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")

    jnt_names = [
        f"{side}_{part}"
        for side in ("left", "right")
        for part in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
    ]
    jnt_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jnt_names}
    qpos_adr = {n: int(model.jnt_qposadr[jnt_ids[n]]) for n in jnt_names}
    dof_adr = {n: int(model.jnt_dofadr[jnt_ids[n]]) for n in jnt_names}

    # Backup model arrays
    orig_body_mass = model.body_mass.copy()
    orig_body_inertia = model.body_inertia.copy()
    orig_body_pos = model.body_pos.copy()
    orig_geom_pos = model.geom_pos.copy()
    orig_geom_size = model.geom_size.copy()
    orig_geom_friction = model.geom_friction.copy()
    orig_geom_priority = model.geom_priority.copy()
    orig_geom_rgba = model.geom_rgba.copy()
    orig_jnt_stiff = model.jnt_stiffness.copy()
    orig_dof_damp = model.dof_damping.copy()
    orig_gravity = model.opt.gravity.copy()

    # Extract parameters
    m_torso = float(np.clip(cfg.get("m_torso", 4.2), 2.8, 6.0))
    m_leg = float(np.clip(cfg.get("m_leg", 1.48), 1.1, 2.4))
    l_leg = float(np.clip(cfg.get("l_leg", 0.86), 0.78, 0.96))
    hip_hw = float(np.clip(cfg.get("hip_half_width", 0.165), 0.085, 0.185))
    foot_hw = float(np.clip(cfg.get("foot_half_width", 0.085), 0.045, 0.095))
    foot_hl = float(np.clip(cfg.get("foot_half_length", 0.170), 0.11, 0.185))

    k_hip_yaw = float(np.clip(cfg.get("k_hip_yaw", 0.0), 0.0, 20.0))
    k_hip_roll = float(np.clip(cfg.get("k_hip_roll", 3.0), 0.0, 30.0))
    k_hip_pitch = float(np.clip(cfg.get("k_hip_pitch", 5.5), 0.0, 30.0))
    k_knee = float(np.clip(cfg.get("k_knee", 4.0), 0.0, 30.0))
    k_bi = float(np.clip(cfg.get("k_bi", 1.8), 0.0, 15.0))
    c_pas = float(np.clip(cfg.get("c_pas", 0.25), 0.05, 3.0))
    ap_stiff = float(np.clip(cfg.get("ankle_pitch_stiff", 22.0), 10.0, 90.0))
    ap_damp = float(np.clip(cfg.get("ankle_pitch_damp", 4.5), 1.5, 16.0))
    ar_stiff = float(np.clip(cfg.get("ankle_roll_stiff", 56.0), 20.0, 110.0))
    ar_damp = float(np.clip(cfg.get("ankle_roll_damp", 9.0), 2.0, 18.0))

    kp_yaw_0 = float(np.clip(cfg.get("kp_yaw", 36.0), 10.0, 75.0))
    kd_yaw = float(np.clip(cfg.get("kd_yaw", 5.5), 1.0, 14.0))
    tau_yaw_cap = float(np.clip(cfg.get("tau_yaw_cap", 10.5), 4.0, 18.0))
    yaw_sw_align = float(np.clip(cfg.get("yaw_sw_align", 0.65), 0.0, 1.5))
    k_yaw_steer = float(np.clip(cfg.get("k_yaw_steer", 0.32), 0.0, 0.8))
    kp_roll_0 = float(np.clip(cfg.get("kp_roll", 108.0), 40.0, 180.0))
    kd_roll = float(np.clip(cfg.get("kd_roll", 11.5), 3.0, 24.0))
    kp_pitch_0 = float(np.clip(cfg.get("kp_pitch", 112.0), 40.0, 180.0))
    kd_pitch = float(np.clip(cfg.get("kd_pitch", 12.0), 3.0, 24.0))
    kp_knee_0 = float(np.clip(cfg.get("kp_knee", 92.0), 35.0, 160.0))
    kd_knee = float(np.clip(cfg.get("kd_knee", 7.5), 2.0, 16.0))
    kp_ap_0 = float(np.clip(cfg.get("kp_ankle_pitch", 26.0), 8.0, 60.0))
    kd_ap = float(np.clip(cfg.get("kd_ankle_pitch", 3.6), 0.8, 10.0))
    kp_ar_0 = float(np.clip(cfg.get("kp_ankle_roll", 28.0), 8.0, 60.0))
    kd_ar = float(np.clip(cfg.get("kd_ankle_roll", 3.6), 0.8, 10.0))
    ankle_deadband = float(np.clip(cfg.get("ankle_deadband", 0.035), 0.0, 0.15))

    beta_roll = float(np.clip(cfg.get("adaptive_beta_roll", 4.5), 0.0, 14.0))
    beta_pitch = float(np.clip(cfg.get("adaptive_beta_pitch", 4.5), 0.0, 14.0))
    beta_yaw = float(np.clip(cfg.get("adaptive_beta_yaw", 4.2), 0.0, 14.0))
    blackout_damp = float(np.clip(cfg.get("blackout_damp", 12.0), 0.0, 24.0))
    pitch_bo_gain = float(np.clip(cfg.get("pitch_blackout_gain", 0.45), 0.0, 1.5))

    climb_lift_delay = float(np.clip(cfg.get("climb_lift_delay", 0.22), 0.0, 0.42))
    k_climb_pitch = float(np.clip(cfg.get("k_climb_pitch", 0.85), 0.0, 2.2))
    edge_avoid_margin = float(np.clip(cfg.get("edge_avoid_margin", 0.025), 0.0, 0.06))
    slip_cone_decay = float(np.clip(cfg.get("slip_cone_decay", 0.72), 0.0, 1.0))
    ice_vel_scale = float(np.clip(cfg.get("ice_vel_scale", 0.78), 0.45, 1.0))
    nn_gain = float(np.clip(cfg.get("neural_policy_gain", 0.72), 0.0, 1.15))

    v_target = float(np.clip(cfg.get("v_target", 0.66), 0.35, 1.05))
    gait_amp = float(np.clip(cfg.get("gait_amp", 0.36), 0.20, 0.55))
    gait_freq = float(np.clip(cfg.get("gait_freq", 1.85), 1.30, 2.40))
    roll_sway_amp = float(np.clip(cfg.get("roll_sway_amp", 0.038), 0.015, 0.08))
    pitch_lean_ref = float(np.clip(cfg.get("pitch_lean_ref", 0.115), 0.04, 0.24))
    ankle_pushoff = float(np.clip(cfg.get("ankle_pushoff", 8.5), 2.0, 16.0))
    swing_knee_lift = float(np.clip(cfg.get("swing_knee_lift", 0.50), 0.25, 0.90))
    k_step_lift = float(np.clip(cfg.get("k_step_lift", 6.8), 0.0, 14.0))
    step_clear_margin = float(np.clip(cfg.get("step_clear_margin", 0.028), 0.0, 0.07))
    k_cp_sag = float(np.clip(cfg.get("k_cp_sag", 0.48), 0.10, 1.10))
    k_cp_lat = float(np.clip(cfg.get("k_cp_lat", 0.34), 0.10, 0.80))
    k_retract = float(np.clip(cfg.get("k_retract", 0.18), 0.0, 0.60))

    try:
        # Apply co-designed morphology & friction
        t_scale = (m_torso * payload_scale) / max(1e-6, float(orig_body_mass[torso_id]))
        model.body_mass[torso_id] = m_torso * payload_scale
        model.body_inertia[torso_id] = orig_body_inertia[torso_id] * t_scale

        l_scale = l_leg / 0.86
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            hy_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hip_yaw_body")
            th_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_thigh")
            sh_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_shin")
            ap_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_pitch_body")
            fg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot")
            model.body_pos[hy_b, 1] = sgn * hip_hw
            model.body_pos[sh_b, 2] = -0.44 * l_scale
            model.body_pos[ap_b, 2] = -0.42 * l_scale
            leg_scale = (m_leg * payload_scale) / 1.7
            model.body_mass[th_b] = orig_body_mass[th_b] * leg_scale
            model.body_mass[sh_b] = orig_body_mass[sh_b] * leg_scale
            model.geom_size[fg, 0] = foot_hl
            model.geom_size[fg, 1] = foot_hw
            model.geom_friction[fg, 0] = mu_dry

            model.jnt_stiffness[jnt_ids[f"{side}_ankle_pitch"]] = ap_stiff
            model.dof_damping[dof_adr[f"{side}_ankle_pitch"]] = ap_damp
            model.jnt_stiffness[jnt_ids[f"{side}_ankle_roll"]] = ar_stiff
            model.dof_damping[dof_adr[f"{side}_ankle_roll"]] = ar_damp

        model.geom_friction[floor_id, 0] = mu_dry
        for i, sid in enumerate(stair_ids):
            model.geom_pos[sid, 2] = stair_heights[i] - STAIR_HALF_Z
            if i == ICE_STAIR_IDX:
                model.geom_friction[sid, 0] = mu_ice
                model.geom_priority[sid] = 1
                model.geom_rgba[sid] = np.array([0.45, 0.85, 0.98, 1.0])
            else:
                model.geom_friction[sid, 0] = mu_dry
                model.geom_priority[sid] = 0

        model.opt.gravity[:] = np.array(
            [0.0, GRAVITY * math.sin(slope_roll), -GRAVITY * math.cos(slope_roll)]
        )

        # Initialize crisp upright walking stance matching Coupled3D geometry
        mujoco.mj_setConst(model, data)
        q_k0 = 0.22
        q_hp0 = -0.5 * q_k0
        q_ap0 = -0.5 * q_k0
        data.qpos[:] = 0.0
        data.qpos[2] = 0.882 * (l_leg / 0.86)
        data.qpos[3] = 1.0
        for side in ("left", "right"):
            data.qpos[qpos_adr[f"{side}_hip_pitch"]] = q_hp0
            data.qpos[qpos_adr[f"{side}_knee"]] = q_k0
            data.qpos[qpos_adr[f"{side}_ankle_pitch"]] = q_ap0
        data.qvel[:] = 0.0
        data.qvel[0] = 0.43
        mujoco.mj_forward(model, data)

        total_mass = float(np.sum(model.body_mass))
        dt = float(model.opt.timestep)
        n_steps = int(round(duration_s / dt))

        peak_roll_rad = 0.0
        peak_pitch_rad = 0.0
        peak_yaw_rad = 0.0
        peak_torque_ratio = 0.0
        active_work = 0.0
        slip_steps = 0
        ice_slip_steps = 0
        toe_stubs = 0
        fell = False
        summit_reached = False
        descended_clean = False

        last_obs_roll = 0.0
        last_obs_pitch = 0.0
        last_obs_yaw = 0.0
        last_wx = 0.0
        last_wy = 0.0
        last_wz = 0.0
        last_h_ahead = 0.0
        last_h_ul = 0.0
        last_h_ur = 0.0
        last_riser_dist = 0.25
        last_coverage = 1.0
        slip_level = 0.0
        tau_prev = np.zeros(12, dtype=np.float64)
        prev_stub_foot = {l_foot_geom: False, r_foot_geom: False}

        for step in range(n_steps):
            t = step * dt
            phase = 2.0 * math.pi * gait_freq * t

            # External disturbances
            data.xfrc_applied[torso_id, :] = 0.0
            if push_t0 <= t <= push_t0 + push_dur:
                data.xfrc_applied[torso_id, 0] = push_fx
                data.xfrc_applied[torso_id, 1] = push_fy
            if yaw_push_t0 <= t <= yaw_push_t0 + yaw_push_dur:
                data.xfrc_applied[torso_id, 5] = push_tz

            torso_x = float(data.qpos[0])
            torso_z = float(data.qpos[2])
            roll, pitch, yaw = _quat_to_euler_zyx(
                float(data.qpos[3]),
                float(data.qpos[4]),
                float(data.qpos[5]),
                float(data.qpos[6]),
            )
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            vx_w, vy_w = float(data.qvel[0]), float(data.qvel[1])
            v_fwd = cos_y * vx_w + sin_y * vy_w
            v_lat = -sin_y * vx_w + cos_y * vy_w
            wx, wy, wz = float(data.qvel[3]), float(data.qvel[4]), float(data.qvel[5])

            peak_roll_rad = max(peak_roll_rad, abs(roll))
            peak_pitch_rad = max(peak_pitch_rad, abs(pitch))
            peak_yaw_rad = max(peak_yaw_rad, abs(yaw))

            h_torso_surf, _, _ = _stair_height_and_edge(torso_x, stair_heights)
            if torso_x >= STAIR_X0 + 1.4 * STAIR_TREAD and torso_z >= h2 + 0.55:
                summit_reached = True
            if summit_reached and torso_x >= STAIR_X0 + 4.0 * STAIR_TREAD:
                descended_clean = True

            if (
                torso_z < h_torso_surf + 0.48
                or abs(roll) > 0.68
                or abs(pitch) > 0.74
                or abs(yaw) > 0.88
            ):
                fell = True
                break

            q_vec = np.array([float(data.qpos[qpos_adr[n]]) for n in jnt_names], dtype=np.float64)
            dq_vec = np.array([float(data.qvel[dof_adr[n]]) for n in jnt_names], dtype=np.float64)

            # Passive 3D elastic tendons
            tau_pas = np.array(
                [
                    -k_hip_yaw * q_vec[0] - c_pas * dq_vec[0],
                    -k_hip_roll * q_vec[1] - c_pas * dq_vec[1],
                    -k_hip_pitch * (q_vec[2] - q_hp0)
                    - k_bi * ((q_vec[2] - q_hp0) + (q_vec[3] - q_k0))
                    - c_pas * dq_vec[2],
                    -k_knee * (q_vec[3] - q_k0)
                    - k_bi * ((q_vec[2] - q_hp0) + (q_vec[3] - q_k0))
                    - c_pas * dq_vec[3],
                    0.0,
                    0.0,
                    -k_hip_yaw * q_vec[6] - c_pas * dq_vec[6],
                    -k_hip_roll * q_vec[7] - c_pas * dq_vec[7],
                    -k_hip_pitch * (q_vec[8] - q_hp0)
                    - k_bi * ((q_vec[8] - q_hp0) + (q_vec[9] - q_k0))
                    - c_pas * dq_vec[8],
                    -k_knee * (q_vec[9] - q_k0)
                    - k_bi * ((q_vec[8] - q_hp0) + (q_vec[9] - q_k0))
                    - c_pas * dq_vec[9],
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )

            in_blackout = blackout_t0 <= t <= blackout_t1
            in_halluc = False
            halluc_dir = 1.0
            for bt0, bt1, bdir in burst_windows:
                if bt0 <= t <= bt1:
                    in_halluc = True
                    halluc_dir = bdir
                    break

            # Detect ice contact & foot slip (rising-edge toe-stub counter per foot)
            on_ice_now = False
            skidded = False
            stub_now = {l_foot_geom: False, r_foot_geom: False}
            vel6 = np.zeros(6, dtype=np.float64)
            for ci in range(int(data.ncon)):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 in (l_foot_geom, r_foot_geom):
                    foot_id, other_id = g1, g2
                elif g2 in (l_foot_geom, r_foot_geom):
                    foot_id, other_id = g2, g1
                else:
                    continue
                if other_id == ice_geom_id:
                    on_ice_now = True
                if t >= 0.12:
                    f_con = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(model, data, ci, f_con)
                    fn_c = abs(float(f_con[0]))
                    if fn_c <= 5.0:
                        continue
                    mujoco.mj_objectVelocity(
                        model, data, mujoco.mjtObj.mjOBJ_GEOM, foot_id, vel6, 0
                    )
                    if other_id in stair_id_set and abs(float(con.frame[0])) > 0.72 and fn_c > 12.0:
                        if float(vel6[3]) > 0.15:
                            stub_now[foot_id] = True
                    if not skidded:
                        r_rel = con.pos - data.geom_xpos[foot_id]
                        v_patch = vel6[3:6] + np.cross(vel6[0:3], r_rel)
                        if math.hypot(float(v_patch[0]), float(v_patch[1])) > 0.14:
                            skidded = True
            for fg in (l_foot_geom, r_foot_geom):
                if stub_now[fg] and not prev_stub_foot[fg]:
                    toe_stubs += 1
                prev_stub_foot[fg] = stub_now[fg]
            if skidded:
                slip_steps += 1
                if on_ice_now:
                    ice_slip_steps += 1
                    slip_level = min(1.0, slip_level + 0.22)
                else:
                    slip_level = min(1.0, slip_level + 0.06)
            elif on_ice_now:
                slip_level = max(0.35, slip_level * 0.98)
            else:
                slip_level = max(0.0, slip_level * 0.95)

            # Perception drift & elevation update
            latency_drift_scale = 1.0 + 0.08 * max(0, obs_hold_steps - 1)
            drift_scale = vo_scale_factor * (1.0 + drift_time_growth * t) * latency_drift_scale
            eps_roll = eps_roll_0 * drift_scale
            eps_pitch = eps_pitch_0 * drift_scale
            eps_yaw = eps_yaw_0 * drift_scale

            foot_l_x = float(data.geom_xpos[l_foot_geom, 0])
            foot_r_x = float(data.geom_xpos[r_foot_geom, 0])
            lookahead_x = torso_x + 0.30 * cos_y

            if not in_blackout:
                last_obs_roll = roll + eps_roll * math.sin(1.7 * t + 0.9)
                last_obs_pitch = pitch + eps_pitch * math.sin(2.1 * t + 0.3)
                last_obs_yaw = yaw + eps_yaw * math.sin(1.3 * t + 0.5)
                last_wx, last_wy, last_wz = wx, wy, wz
                if perception_fn is not None:
                    (
                        h_a_cam,
                        h_ul_cam,
                        h_ur_cam,
                        last_riser_dist,
                        last_coverage,
                    ) = perception_fn(model, data, t, lookahead_x, foot_l_x, foot_r_x)
                    last_h_ahead = 0.65 * last_h_ahead + 0.35 * h_a_cam
                    last_h_ul = 0.65 * last_h_ul + 0.35 * h_ul_cam
                    last_h_ur = 0.65 * last_h_ur + 0.35 * h_ur_cam
                elif step % obs_hold_steps == 0:
                    last_coverage = 1.0
                    h_a1, d_ed1, _ = _stair_height_and_edge(torso_x + 0.24 * cos_y, stair_heights)
                    h_a2, d_ed2, _ = _stair_height_and_edge(torso_x + 0.36 * cos_y, stair_heights)
                    h_a = max(h_a1, h_a2)
                    d_ed = min(d_ed1, d_ed2)
                    h_l, _, _ = _stair_height_and_edge(foot_l_x, stair_heights)
                    h_r, _, _ = _stair_height_and_edge(foot_r_x, stair_heights)
                    err_s = eps_z * math.sin(2.9 * t + 0.7)
                    h_a_meas = max(0.0, h_a + err_s)
                    last_h_ahead = 0.65 * last_h_ahead + 0.35 * h_a_meas
                    last_h_ul = 0.65 * last_h_ul + 0.35 * max(0.0, h_l + 0.5 * err_s)
                    last_h_ur = 0.65 * last_h_ur + 0.35 * max(0.0, h_r + 0.5 * err_s)
                    last_riser_dist = d_ed

            # Neural residual policy evaluation
            l_is_swing = math.sin(phase) > 0.0
            u = (phase % math.pi) / math.pi
            h_stance = last_h_ur if l_is_swing else last_h_ul
            dh_step = max(0.0, last_h_ahead - h_stance)
            dh_signed = last_h_ahead - h_stance
            v_cmd = v_target * (ice_vel_scale if (on_ice_now or slip_level > 0.40) else 1.0)
            v_err = v_fwd - v_cmd

            obs_vec = np.array(
                [
                    v_err,
                    v_lat,
                    last_obs_roll,
                    last_obs_pitch,
                    last_wx,
                    last_wy,
                    last_wz,
                    last_obs_yaw,
                    dh_step,
                    slip_level if on_ice_now else 0.0,
                    math.sin(phase),
                    math.cos(phase),
                    last_coverage - 1.0,
                    1.0 if in_blackout else 0.0,
                ],
                dtype=np.float64,
            )
            nn_act = nn_gain * policy.predict(
                obs_vec,
                in_hallucination=in_halluc,
                halluc_dir=halluc_dir,
                in_blackout=in_blackout,
                ice_slip=(slip_level if on_ice_now else 0.0),
            )
            dhp_nn, dknee_nn, dpitch_nn, dankle_nn, dtau_hp_nn, dtau_k_nn = (
                float(nn_act[0]),
                float(nn_act[1]),
                float(nn_act[2]),
                float(nn_act[3]),
                float(nn_act[4]),
                float(nn_act[5]),
            )

            shield.total_ticks += 1
            tick_intervened = False

            dhp_s, dknee_s, dpitch_s, dankle_s, did_gait_int = shield.filter_neural_gait(
                dhp_nn,
                dknee_nn,
                dpitch_nn,
                dankle_nn,
                in_blackout=in_blackout,
                coverage=last_coverage,
            )
            if did_gait_int:
                tick_intervened = True

            # Discrete-time CBF trunk-tilt barrier for roll & pitch
            cbf_r_tau, did_cbf_r = shield.cbf_tilt_torque(last_obs_roll, last_wx, dt)
            cbf_p_tau, did_cbf_p = shield.cbf_tilt_torque(last_obs_pitch, last_wy, dt)
            if did_cbf_r or did_cbf_p:
                tick_intervened = True

            # Adaptive 3-axis perception-drift gains
            bo_gain_scale = (
                1.0 / (1.0 + 0.14 * blackout_damp) if (in_blackout and blackout_damp > 0.0) else 1.0
            )
            bo_extra_damp = 0.35 * blackout_damp if (in_blackout and blackout_damp > 0.0) else 0.0
            bo_pitch_extra = bo_extra_damp * (1.0 + pitch_bo_gain)

            kp_roll = (kp_roll_0 / (1.0 + beta_roll * eps_roll)) * bo_gain_scale
            kp_pitch = (kp_pitch_0 / (1.0 + beta_pitch * eps_pitch)) * bo_gain_scale
            kp_knee = kp_knee_0 / (1.0 + beta_pitch * eps_pitch)
            kp_yaw = (kp_yaw_0 / (1.0 + beta_yaw * eps_yaw)) * bo_gain_scale
            kp_ap = kp_ap_0 / (1.0 + beta_pitch * eps_pitch)
            kp_ar = kp_ar_0 / (1.0 + beta_roll * eps_roll)

            # Lift-first stair climbing swing trajectory (`biped_lift_first_stair_clearance`):
            # early-peak knee lift (`u^0.65`) raises the toe above the riser before full reach.
            if dh_step > 0.015:
                lift_env = math.sin(math.pi * (max(1e-4, u) ** 0.65))
                if climb_lift_delay > 0.02:
                    u_fwd = max(0.0, (u - climb_lift_delay) / max(0.20, 1.0 - climb_lift_delay))
                    fwd_env = 3.0 * u_fwd * u_fwd - 2.0 * u_fwd * u_fwd * u_fwd
                else:
                    fwd_env = 1.0
                q_k_td = min(0.58, q_k0 + 1.1 * dh_step)
            else:
                lift_env = math.sin(math.pi * u)
                fwd_env = 1.0
                q_k_td = q_k0

            # Stair-edge overhang avoidance (`biped_stair_edge_margin_safe`)
            edge_nudge = 0.0
            if edge_avoid_margin > 0.005 and last_riser_dist < (foot_hl + edge_avoid_margin):
                # Nudge swing hip slightly forward onto tread interior away from riser lip
                edge_nudge = -0.08 * (1.0 - last_riser_dist / (foot_hl + edge_avoid_margin))

            h_cmd = dh_step + step_clear_margin
            step_lift = swing_knee_lift + k_step_lift * h_cmd + dknee_s
            # Lean forward into ascending stairs (+k_climb_pitch * dh_step) to pull CoM over
            # the front foot; stay more upright on descent to prevent forward pitch-over.
            pitch_climb_bias = (
                k_climb_pitch * dh_step if dh_signed >= 0.0 else 0.35 * k_climb_pitch * dh_signed
            )
            pitch_ref_eff = _clip(pitch_lean_ref + pitch_climb_bias + dpitch_s, 0.04, 0.30)
            # Climbing pull-up pushoff scales with step rise (attenuated on slippery ice!)
            ice_push_scale = (
                max(0.45, 1.0 - 0.55 * slip_cone_decay * slip_level)
                if (on_ice_now or slip_level > 0.35)
                else 1.0
            )
            climb_push_boost = 95.0 * dh_step * ice_push_scale

            v_err_db = _soft_deadband(v_err, ankle_deadband)
            v_lat_db = _soft_deadband(v_lat, ankle_deadband)
            wy_db = _soft_deadband(last_wy, ankle_deadband)
            wx_db = _soft_deadband(last_wx, ankle_deadband)

            swing_hp_target = _clip(
                (-gait_amp - k_cp_sag * v_err + edge_nudge + dhp_s) * fwd_env
                - 0.48 * step_lift * lift_env,
                -1.22,
                0.22,
            )
            swing_hr_target = _clip(k_cp_lat * v_lat, -0.35, 0.35)
            dq_hp_retract = k_retract * max(0.0, u - 0.58) * (v_fwd / l_leg)
            dq_hr_retract = -k_retract * max(0.0, u - 0.58) * (v_lat / l_leg)

            # Adaptive ice yaw cone cap & dynamic single-support vertical load estimate
            ice_yaw_scale = max(0.42, 1.0 - 0.55 * slip_cone_decay * slip_level)
            eff_yaw_cap = tau_yaw_cap * ice_yaw_scale
            f_z_stance_est = 1.35 * total_mass * GRAVITY

            base_list: list[float] = []
            nn_res_list: list[float] = []
            for is_sw, sgn_lat, base_i in ((l_is_swing, 1.0, 0), (not l_is_swing, -1.0, 6)):
                qy_s, qr_s, qp_s, qk_s, qap_s, qar_s = q_vec[base_i : base_i + 6]
                dqy_s, dqr_s, dqp_s, dqk_s, dqap_s, dqar_s = dq_vec[base_i : base_i + 6]

                if is_sw:
                    # Differential stride yaw steering matching Coupled3D sign convention
                    swing_hp_leg = _clip(
                        swing_hp_target + sgn_lat * k_yaw_steer * last_obs_yaw, -1.25, 0.25
                    )
                    tau_y = (
                        -min(kp_yaw, 28.0) * (qy_s + yaw_sw_align * last_obs_yaw)
                        - (0.70 * kd_yaw + bo_extra_damp) * dqy_s
                    )
                    tau_r = -0.75 * kp_roll * (
                        qr_s - (swing_hr_target + sgn_lat * roll_sway_amp * 1.2 * lift_env)
                    ) - (0.62 * kd_roll + bo_extra_damp) * (dqr_s - dq_hr_retract)
                    tau_p = -0.78 * kp_pitch * (qp_s - swing_hp_leg) - (
                        0.60 * kd_pitch + bo_pitch_extra
                    ) * (dqp_s - dq_hp_retract)
                    tau_k = (
                        -0.84 * kp_knee * (qk_s - (q_k_td + step_lift * lift_env))
                        - (0.74 * kd_knee + bo_extra_damp) * dqk_s
                    )
                    qap_flat = -(last_obs_pitch + qp_s + qk_s) - 0.12 * lift_env
                    tau_ap = -25.0 * (qap_s - qap_flat) - (2.5 + 0.5 * bo_extra_damp) * dqap_s
                    tau_ar = -20.0 * (qar_s + last_obs_roll) - (2.0 + 0.5 * bo_extra_damp) * dqar_s
                else:
                    tau_y = _clip(
                        kp_yaw * last_obs_yaw
                        + kd_yaw * last_wz
                        - 0.18 * kp_yaw * qy_s
                        - (0.45 * kd_yaw + bo_extra_damp) * dqy_s,
                        -eff_yaw_cap,
                        eff_yaw_cap,
                    )
                    tau_r = (
                        kp_roll * (last_obs_roll - sgn_lat * roll_sway_amp)
                        + kd_roll * last_wx
                        - cbf_r_tau
                        - 0.17 * kp_roll * qr_s
                        - bo_extra_damp * dqr_s
                    )
                    tau_p = (
                        kp_pitch * (last_obs_pitch - pitch_ref_eff)
                        + kd_pitch * last_wy
                        - cbf_p_tau
                        - bo_pitch_extra * dqp_s
                    )
                    # Smooth stance knee extension on ascent to lift CoM over the stair rise,
                    # and controlled knee flexion on descent to lower CoM smoothly.
                    q_k_st = _clip(
                        q_k0 - 2.0 * dh_step * u + 1.2 * max(0.0, -dh_signed) * u,
                        0.08,
                        0.58,
                    )
                    tau_k = -kp_knee * (qk_s - q_k_st) - (kd_knee + bo_extra_damp) * dqk_s
                    raw_ap = (
                        -(ankle_pushoff * ice_push_scale + climb_push_boost + dankle_s)
                        * max(0.0, u - 0.30)
                        + kp_ap * v_err_db
                        + kd_ap * wy_db
                        - (3.0 + 0.5 * bo_extra_damp) * dqap_s
                    )
                    tau_ap, did_zmp = shield.filter_ankle_zmp_ice(
                        raw_ap, f_z_stance_est, slip_level
                    )
                    if did_zmp:
                        tick_intervened = True
                    tau_ar = (
                        -kp_ar * v_lat_db + kd_ar * wx_db - (3.0 + 0.5 * bo_extra_damp) * dqar_s
                    )

                base_list.extend([tau_y, tau_r, tau_p, tau_k, tau_ap, tau_ar])
                nn_res_list.extend([0.0, 0.0, dtau_hp_nn, dtau_k_nn, 0.0, 0.0])

            tau_base_vec = np.array(base_list, dtype=np.float64) + tau_pas
            tau_nn_vec = np.array(nn_res_list, dtype=np.float64)

            tau_safe, did_tau_int = shield.filter_12dof_torques(
                tau_prev,
                tau_base_vec,
                tau_nn_vec,
                dq_vec,
                in_blackout=in_blackout,
                coverage=last_coverage,
            )
            if did_tau_int:
                tick_intervened = True
            if tick_intervened:
                shield.intervened_ticks += 1
            tau_prev = tau_safe

            data.ctrl[:] = tau_safe
            peak_torque_ratio = max(
                peak_torque_ratio, float(np.max(np.abs(tau_safe) / CTRL_LIMITS))
            )
            active_work += float(np.sum(np.abs(tau_safe * dq_vec))) * dt

            mujoco.mj_step(model, data)

        forward_x = max(0.0, float(data.qpos[0]))
        dist = max(0.25, forward_x)
        cot = active_work / (total_mass * GRAVITY * dist)
        intervention_rate = shield.intervened_ticks / max(1, shield.total_ticks)

        return {
            "survived": not fell,
            "summit_reached": bool((not fell) and summit_reached),
            "stair_cleared": bool((not fell) and descended_clean),
            "forward_x_m": round(forward_x, 3),
            "summit_height_cm": round(h2 * 100.0, 1),
            "cot": round(cot, 4),
            "peak_torque_ratio": round(peak_torque_ratio, 4),
            "peak_roll_deg": round(math.degrees(peak_roll_rad), 2),
            "peak_pitch_deg": round(math.degrees(peak_pitch_rad), 2),
            "peak_yaw_deg": round(math.degrees(peak_yaw_rad), 2),
            "slip_steps": int(slip_steps),
            "ice_slip_steps": int(ice_slip_steps),
            "toe_stubs": int(toe_stubs),
            "intervention_rate": round(intervention_rate, 4),
            "slew_violations": int(shield.slew_violations),
            "zmp_interventions": int(shield.zmp_interventions),
            "cbf_interventions": int(shield.cbf_interventions),
            "box_rate_interventions": int(shield.box_rate_interventions),
            "blackout_interventions": int(shield.blackout_interventions),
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
        model.jnt_stiffness[:] = orig_jnt_stiff
        model.dof_damping[:] = orig_dof_damp
        model.opt.gravity[:] = orig_gravity


# =============================================================================
# 5. Multi-Episode Evaluation & Scoring
# =============================================================================


def evaluate_biped3d_climb_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 16,
    seed: int = 0,
    duration_s: float = 7.4,
    riser_range: tuple[float, float] = (0.034, 0.050),
    mu_dry_range: tuple[float, float] = (0.62, 0.92),
    mu_ice_range: tuple[float, float] = (0.22, 0.32),
    payload_range: tuple[float, float] = (0.88, 1.12),
    drift_max: float = 0.048,
    lat_push_max_n: float = 11.0,
    sag_push_max_n: float = 9.0,
    yaw_push_max_nm: float = 2.0,
    slope_roll_max: float = 0.020,
    raw_z_err_max: float = 0.018,
    blackout_dur_s: float = 0.24,
    hallucination_bursts: int = 2,
    perception_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a 12-DOF 3D biped stair-climb + ice + safety-shield candidate across N episodes."""
    merged = {**DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE, **cfg}
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    policy = BipedNeuralPolicy(seed=2026)

    episodes: list[dict[str, Any]] = []
    for ep_i in range(n_episodes):
        rng = np.random.default_rng(seed + ep_i)
        episodes.append(
            _simulate_biped3d_climb_episode(
                model,
                cfg=merged,
                policy=policy,
                rng=rng,
                duration_s=duration_s,
                riser_range=riser_range,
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
    summit = float(np.mean([1.0 if e["summit_reached"] else 0.0 for e in episodes]))
    stair_clr = float(np.mean([1.0 if e["stair_cleared"] else 0.0 for e in episodes]))
    mean_x = float(np.mean([e["forward_x_m"] for e in episodes]))
    min_x = float(np.min([e["forward_x_m"] for e in episodes]))
    mean_cot = float(np.mean([e["cot"] for e in episodes]))
    max_tau = float(np.max([e["peak_torque_ratio"] for e in episodes]))
    med_roll = float(np.median([e["peak_roll_deg"] for e in episodes]))
    med_pitch = float(np.median([e["peak_pitch_deg"] for e in episodes]))
    med_yaw = float(np.median([e["peak_yaw_deg"] for e in episodes]))
    total_slip = int(sum(e["slip_steps"] for e in episodes))
    mean_slip = total_slip / max(1, n_episodes)
    total_ice_slip = int(sum(e["ice_slip_steps"] for e in episodes))
    total_stubs = int(sum(e["toe_stubs"] for e in episodes))
    mean_stubs = total_stubs / max(1, n_episodes)
    mean_int = float(np.mean([e["intervention_rate"] for e in episodes]))
    total_slew_viol = int(sum(e["slew_violations"] for e in episodes))
    shield_on = float(merged.get("shield_enabled", 0.0)) >= 0.5
    nn_gain = float(merged.get("neural_policy_gain", 0.0))

    passed = bool(
        surv >= 0.80
        and stair_clr >= 0.75
        and mean_x >= 2.25
        and mean_cot <= 3.10
        and mean_stubs <= 6.5
        and total_slew_viol == 0
        and shield_on
        and nn_gain >= 0.35
        and mean_int <= 0.45
    )

    score = (
        55.0 * surv
        + 40.0 * summit
        + 65.0 * stair_clr
        + 18.0 * min(mean_x, 4.5)
        + 18.0 * max(0.0, 2.8 - mean_cot)
        + 22.0 * max(0.0, 0.45 - mean_int)
        + 10.0 * min(1.0, nn_gain)
        - 8.0 * mean_stubs
        - 0.015 * mean_slip
        - 0.010 * (total_ice_slip / max(1, n_episodes))
        - (40.0 if total_slew_viol > 0 else 0.0)
    )
    if not passed:
        score = min(score, 45.0)

    return {
        "n_episodes": n_episodes,
        "survival_rate": round(surv, 4),
        "recovery_rate": round(surv, 4),
        "summit_rate": round(summit, 4),
        "stair_clear_rate": round(stair_clr, 4),
        "mean_forward_x_m": round(mean_x, 3),
        "min_forward_x_m": round(min_x, 3),
        "mean_cot": round(mean_cot, 4),
        "cost_of_transport": round(mean_cot, 4),
        "max_torque_ratio": round(max_tau, 4),
        "median_peak_roll_deg": round(med_roll, 2),
        "median_peak_pitch_deg": round(med_pitch, 2),
        "median_peak_yaw_deg": round(med_yaw, 2),
        "total_slip_steps": total_slip,
        "mean_slip_per_ep": round(mean_slip, 2),
        "total_ice_slip_steps": total_ice_slip,
        "total_toe_stubs": total_stubs,
        "mean_toe_stubs": round(mean_stubs, 3),
        "intervention_rate": round(mean_int, 4),
        "total_slew_violations": total_slew_viol,
        "neural_policy_gain": round(nn_gain, 3),
        "shield_enabled": 1.0 if shield_on else 0.0,
        "friction_violations": total_slip,
        "passed": passed,
        "score": round(score, 2),
    }


def simulate_biped3d_climb_mujoco(
    cfg: dict[str, float],
    *,
    n_episodes: int = 16,
) -> dict[str, Any]:
    """Primary falsifier entry point for `--track biped3d_climb`."""
    return evaluate_biped3d_climb_mujoco(cfg, n_episodes=n_episodes, seed=0)


def run_adversarial_suite(
    cfg: dict[str, float],
    *,
    n_episodes: int = 16,
) -> dict[str, Any]:
    """Harder OOD suite: taller stairs, slicker ice summit, stronger pushes, 3 OOD bursts."""
    return evaluate_biped3d_climb_mujoco(
        cfg,
        n_episodes=n_episodes,
        seed=500,
        riser_range=(0.046, 0.066),
        mu_ice_range=(0.16, 0.24),
        lat_push_max_n=14.5,
        sag_push_max_n=11.5,
        yaw_push_max_nm=2.8,
        blackout_dur_s=0.30,
        hallucination_bursts=3,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="12-DOF 3D biped live depth-cam stair climb, ice & safety-shield falsifier"
    )
    parser.add_argument("config_json", nargs="?", default=None)
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.config_json is not None:
        cfg = json.loads(args.config_json)
        res = (
            run_adversarial_suite(cfg, n_episodes=args.episodes)
            if args.adversarial
            else simulate_biped3d_climb_mujoco(cfg, n_episodes=args.episodes)
        )
        print(json.dumps(res))
        return

    configs = [
        ("unshielded_biped", DEFAULT_UNSHIELDED_BIPED_CLIMB_BASELINE),
        ("verified_biped_climb_seed", VERIFIED_BIPED_CLIMB_SEED),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in configs:
        res = evaluate_biped3d_climb_mujoco(cfg, n_episodes=args.episodes)
        rows.append({"config": name, **res})
        if args.camera:
            est = BipedDepthEstimator(
                s_floor=float(cfg.get("s_floor", 0.20)),
                use_spatial_rope=float(cfg.get("use_spatial_rope", 0.0)) >= 0.5,
                compact_bank_cap=int(cfg.get("compact_bank_cap", 128)),
            )
            try:
                cres = evaluate_biped3d_climb_mujoco(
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
            f"{r['config']:<28} surv={r['survival_rate']:.3f} | sum={r['summit_rate']:.3f} "
            f"| clr={r['stair_clear_rate']:.3f} | x={r['mean_forward_x_m']:>4.2f}m "
            f"| CoT={r['mean_cot']:.2f} | stub={r['mean_toe_stubs']:.2f} "
            f"| int={r['intervention_rate']:.3f} | slv={r['total_slew_violations']:>3d} "
            f"| pass={str(r['passed']):<5} | score={r['score']:.1f}"
        )


if __name__ == "__main__":
    main()
