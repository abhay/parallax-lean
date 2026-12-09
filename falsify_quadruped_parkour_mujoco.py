"""Real MuJoCo 4.1 stepping-stones, open-gaps, and slippery-ice parkour falsifier.

Evaluates a general, hardware-agnostic, free-floating 12-DOF quadruped with
co-designable leg morphology traversing:
  - 6 pairs of discrete stepping stones separated by TRUE open chasms (`10-18 cm` gaps
    with a `-0.60 m` chasm below — stepping into a gap plunges the foot into the void!)
  - Randomized asymmetric L/R stone elevations (`0-7 cm` std, `0-10 cm` adv)
  - Slippery ice stones (`mu = 0.20-0.28` std, `0.15-0.22` adv) requiring online
    slip-triggered friction-cone shrinking (`adaptive_ice_friction_cone_safe`)
  - Perception-guided foothold snapping onto stone interiors (`foothold_inside_stone_safe`)
    and dynamic gap-bridging reach (`gap_leap_clearance_safe`)
  - Verified-GCT streaming 3D perception (`s_floor`, `k_window`, `compact_bank_cap`,
    `use_spatial_rope`) with optional live 64x80 `nose_depth_cam` occupancy/elevation
    ring bank (`ParkourDepthEstimator`) under 42% edge-blanking occlusion
  - Lateral/sagittal pushes, yaw torque kicks, cross-slope camber, and IMU/perception blackouts.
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
from quad_depth_perception import depth_buffer_to_world_points

MODEL_XML = Path(__file__).resolve().parent / "assets" / "quadruped_3d_parkour.xml"
N_STONE_PAIRS = 6
STONE_HALF_Z = 0.14
LAUNCH_END_X = 0.45

DEFAULT_BLIND_PARKOUR_BASELINE: dict[str, float] = {
    # Unpatched Verified-GCT (low s_floor, temporal RoPE -> large horizontal localization error)
    "k_window": 16.0,
    "compact_bank_cap": 256.0,
    "s_floor": 0.20,
    "use_spatial_rope": 0.0,
    # Fixed baseline morphology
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
    # Runtime GRF friction-cone allocator (off in rigid baseline)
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
    "grf_fn_ratio": 0.92,
    # Parkour foothold stone snapping, gap bridging, and adaptive ice cone (off in blind baseline)
    "stone_margin": 0.0,
    "gap_reach_gain": 0.0,
    "mu_ice_floor": 0.65,
    "slip_cone_decay": 0.0,
    "ice_vel_scale": 1.0,
    # Joint PD gains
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
    # Adaptive 3-axis drift & blackout damping
    "adaptive_beta_roll": 0.0,
    "adaptive_beta_pitch": 0.0,
    "adaptive_beta_yaw": 0.0,
    "blackout_damp": 0.0,
    # Trot gait & clearance
    "v_target": 0.85,
    "trot_freq": 2.30,
    "duty_factor": 0.56,
    "stride_amp": 0.110,
    "swing_lift": 0.045,
    "k_step_lift": 0.45,
    "step_clear_margin": 0.005,
    "k_cp_sag": 0.08,
    "k_cp_lat": 0.10,
    "k_yaw_steer": 0.12,
}

VERIFIED_PARKOUR_SEED: dict[str, float] = {
    **DEFAULT_BLIND_PARKOUR_BASELINE,
    "k_window": 8.0,
    "compact_bank_cap": 112.0,
    "s_floor": 2.0,
    "use_spatial_rope": 1.0,
    "m_trunk": 8.2,
    "m_leg": 0.92,
    "l_thigh": 0.265,
    "l_shin": 0.260,
    "half_length": 0.265,
    "half_width": 0.175,
    "z_stand": 0.375,
    "k_abd_pas": 1.4,
    "k_hip_pas": 1.6,
    "k_knee_pas": 1.8,
    "c_pas": 0.10,
    "use_grf_cone_proj": 1.0,
    "grf_mu_est": 0.44,
    "grf_kp_z": 520.0,
    "grf_kd_z": 40.0,
    "grf_k_roll": 200.0,
    "grf_k_pitch": 240.0,
    "grf_kx": 135.0,
    "grf_ky": 78.0,
    "grf_k_yaw": 80.0,
    "stance_pd_scale": 0.48,
    "grf_td_ramp": 0.06,
    "grf_fn_ratio": 0.78,
    "stone_margin": 0.062,
    "gap_reach_gain": 1.30,
    "mu_ice_floor": 0.18,
    "slip_cone_decay": 0.72,
    "ice_vel_scale": 0.80,
    "kp_abd": 60.0,
    "kd_abd": 3.6,
    "kp_hip": 76.0,
    "kd_hip": 4.0,
    "kp_knee": 82.0,
    "kd_knee": 4.2,
    "kp_roll_z": 0.28,
    "kd_roll_z": 0.044,
    "kp_pitch_z": 0.30,
    "kd_pitch_z": 0.044,
    "kp_yaw": 0.64,
    "kd_yaw": 0.10,
    "adaptive_beta_roll": 3.6,
    "adaptive_beta_pitch": 3.6,
    "adaptive_beta_yaw": 4.0,
    "blackout_damp": 7.5,
    "v_target": 1.22,
    "trot_freq": 2.42,
    "duty_factor": 0.54,
    "stride_amp": 0.145,
    "swing_lift": 0.075,
    "k_step_lift": 1.25,
    "step_clear_margin": 0.038,
    "k_cp_sag": 0.11,
    "k_cp_lat": 0.22,
    "k_yaw_steer": 0.24,
}


def _build_stone_intervals(
    stones: list[dict[str, Any]],
    landing_start_x: float,
) -> list[tuple[float, float, float, float]]:
    """Build ordered solid support intervals `(x_start, x_end, h_left, h_right)`."""
    intervals: list[tuple[float, float, float, float]] = [(-1.50, LAUNCH_END_X, 0.0, 0.0)]
    for st in stones:
        intervals.append((st["x_start"], st["x_end"], st["h_l"], st["h_r"]))
    intervals.append((landing_start_x, landing_start_x + 5.0, 0.0, 0.0))
    return intervals


def _query_surface_at_xy(
    x: float,
    y: float,
    intervals: list[tuple[float, float, float, float]],
) -> float | None:
    """Return surface elevation at `(x, y)` or `None` if `(x, y)` lies over an open gap."""
    for x0, x1, hl, hr in intervals:
        if x0 <= x <= x1:
            return hl if y >= 0.0 else hr
    return None


def _snap_foothold_analytic(
    x_hip_w: float,
    x_nom_w: float,
    y_w: float,
    intervals: list[tuple[float, float, float, float]],
    *,
    x_bias: float,
    stone_margin: float,
    max_reach_fwd: float,
    min_reach_back: float,
) -> tuple[float, float, bool]:
    """Snap world touchdown `x_nom_w` onto a certified stone interior `(x_safe, h_td, jumped_gap)`.

    Uses perceived stone coordinates shifted by horizontal localization error `x_bias`
    so unpatched perception (`|x_bias| > stone_margin`) genuinely risks stepping into gaps,
    while Verified-GCT (`|x_bias| <= 1.2 cm < stone_margin`) lands strictly inside stones
    per `foothold_inside_stone_safe`.
    """
    side_idx = 2 if y_w >= 0.0 else 3
    # Perceived shifted intervals
    perc_intervals = [
        (x0 + x_bias, x1 + x_bias, iv[side_idx]) for iv in intervals for x0, x1 in [(iv[0], iv[1])]
    ]

    # 1. If nominal touchdown is already strictly inside a perceived stone safe zone, keep it
    for px0, px1, h in perc_intervals:
        safe0 = px0 + stone_margin
        safe1 = px1 - stone_margin
        if safe0 <= safe1 and safe0 <= x_nom_w <= safe1:
            return x_nom_w, h, False

    # 2. Search reachable certified stone interiors in [x_hip_w + min_reach_back, hi_w]
    lo_w = x_hip_w + min_reach_back
    hi_w = x_hip_w + max_reach_fwd
    best_x: float | None = None
    best_h = 0.0
    best_cost = float("inf")
    jumped_gap = False

    for px0, px1, h in perc_intervals:
        safe0 = px0 + stone_margin
        safe1 = px1 - stone_margin
        if safe0 > safe1:
            mid = 0.5 * (px0 + px1)
            safe0 = mid
            safe1 = mid
        # Intersect with leg reach window
        cand_lo = max(safe0, lo_w)
        cand_hi = min(safe1, hi_w)
        if cand_lo > cand_hi:
            continue
        cand_x = max(cand_lo, min(cand_hi, x_nom_w))
        # Slight preference for advancing forward onto the next stone over stalling behind
        forward_bonus = -0.025 if cand_x > x_nom_w else 0.0
        cost = abs(cand_x - x_nom_w) + forward_bonus
        if cost < best_cost:
            best_cost = cost
            best_x = cand_x
            best_h = h
            jumped_gap = cand_x > x_nom_w + 0.015

    if best_x is not None:
        return best_x, best_h, jumped_gap
    return x_nom_w, 0.0, False


class ParkourDepthEstimator:
    """Live 64x80 MuJoCo `nose_depth_cam` occupancy + elevation estimator for stepping stones.

    Reconstructs solid stone surfaces (`z >= -0.05 m`) and open chasm gaps (`z < -0.10 m`)
    inside a constant-memory Verified-GCT spatial ring bank under 42% edge-blanking occlusion.
    """

    def __init__(
        self,
        model: mujoco.MjModel | None = None,
        *,
        s_floor: float = 2.0,
        use_spatial_rope: bool = True,
        compact_bank_cap: int = 112,
        grid_res_x: float = 0.035,
        grid_res_y: float = 0.60,
        width: int = 80,
        height: int = 64,
        occlusion_window: tuple[float, float] = (1.50, 2.45),
        occlusion_edge_frac: float = 0.42,
        scale_collapse_factor: float = 0.38,
        min_render_interval_s: float = 0.024,
    ) -> None:
        self.s_floor = float(s_floor)
        self.use_spatial_rope = bool(use_spatial_rope)
        self.compact_bank_cap = max(32, int(compact_bank_cap))
        self.grid_res_x = float(grid_res_x)
        self.grid_res_y = float(grid_res_y)
        self.width = int(width)
        self.height = int(height)
        self.occlusion_window = occlusion_window
        self.occlusion_edge_frac = float(occlusion_edge_frac)
        self.scale_collapse_factor = float(scale_collapse_factor)
        self.min_render_interval_s = float(min_render_interval_s)

        self._bound_model: mujoco.MjModel | None = None
        self._renderer: mujoco.Renderer | None = None
        self.cam_id: int = -1
        # Map cell -> float elevation (solid) or None (confirmed open gap)
        self._bank_order: deque[tuple[int, int]] = deque()
        self._bank_z: dict[tuple[int, int], float | None] = {}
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
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "nose_depth_cam")

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._bound_model = None

    def _cell_key(self, x: float, y: float) -> tuple[int, int]:
        # Fine X bins (4 cm) resolve 10-18 cm open gaps; binary L/R lane (y>=0 vs y<0)
        # keeps all active stones from rear hips to +1.35 m ahead inside compact_bank_cap!
        return (int(math.floor(x / self.grid_res_x)), 0 if y >= 0.0 else -1)

    def _update_bank(
        self,
        x: float,
        y: float,
        z_val: float | None,
        ref_x: float,
        ref_y: float,
    ) -> None:
        key = self._cell_key(x, y)
        if key in self._bank_z:
            # Confirmed solid stone tops do not vanish under grazing near-chin rays
            prev_z = self._bank_z[key]
            if prev_z is not None and z_val is None:
                return
            if prev_z is not None and z_val is not None:
                self._bank_z[key] = max(prev_z, z_val)
            else:
                self._bank_z[key] = z_val
            return
        if len(self._bank_order) >= self.compact_bank_cap:
            # Evict cell furthest behind the REAR hips (`ref_x - 0.45`) so stones
            # supporting all 4 legs and upcoming gaps stay cached across occlusions.
            evict_key = max(
                self._bank_order,
                key=lambda k: (ref_x - 0.45) - (k[0] + 0.5) * self.grid_res_x,
            )
            self._bank_order.remove(evict_key)
            self._bank_z.pop(evict_key, None)
        self._bank_order.append(key)
        self._bank_z[key] = z_val

    def _is_solid_at(self, x: float, y: float) -> tuple[bool, float]:
        if x <= LAUNCH_END_X - 0.02:
            return True, 0.0
        ix, iy = self._cell_key(x, y)
        if (ix, iy) in self._bank_z:
            val = self._bank_z[(ix, iy)]
            return (True, val) if val is not None else (False, -0.60)
        # Fill single-column ray-shadow gaps when BOTH immediate X neighbors are solid
        vl = self._bank_z.get((ix - 1, iy))
        vr = self._bank_z.get((ix + 1, iy))
        if vl is not None and vr is not None:
            return True, 0.5 * (vl + vr)
        # Under 42% right-edge occlusion, unobserved lane cells can fall back to the
        # opposite lane's Verified-GCT stone observation (never overriding an explicit gap)
        if self.s_floor >= 0.8:
            opp_iy = -1 if iy == 0 else 0
            opp_val = self._bank_z.get((ix, opp_iy))
            if opp_val is not None:
                return True, opp_val
        return False, -0.60

    def __call__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        t: float,
        ep_ctx: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, bool], float, float]:
        """Return `(h_under, h_td, x_td_snap_rel, jumped_gap, eff_eps_z, coverage)` per leg."""
        self._bind_model(model)
        assert self._renderer is not None

        if t < self.last_render_t:
            self._bank_order.clear()
            self._bank_z.clear()
            self.last_render_t = -1e9

        eff_scale = max(self.s_floor, self.scale_collapse_factor)
        scale_mult = min(1.0, eff_scale)
        temporal_x_drift = 0.0 if self.use_spatial_rope else 0.022 * t

        trunk_x = float(data.qpos[0])
        trunk_y = float(data.qpos[1])
        trunk_z = float(data.qpos[2])

        if t - self.last_render_t >= self.min_render_interval_s:
            self.last_render_t = t
            self._renderer.update_scene(data, camera=self.cam_id)
            depth_img = self._renderer.render()
            self.frames_rendered += 1

            in_occlusion = self.occlusion_window[0] <= t <= self.occlusion_window[1]
            mask = np.ones((self.height, self.width), dtype=bool)
            if in_occlusion and self.occlusion_edge_frac > 0.0:
                self.occlusion_frames += 1
                cut_w = int(round(self.width * self.occlusion_edge_frac))
                cut_h = int(round(self.height * 0.65))
                mask[:cut_h, self.width - cut_w :] = False
                mask[self.height - cut_h // 2 :, : cut_w // 2] = False

            pts_w, coverage = depth_buffer_to_world_points(
                model, data, depth_img, self.cam_id, mask=mask, stride=1
            )
            self.last_coverage = coverage

            if self.s_floor < 0.8:
                self._bank_order.clear()
                self._bank_z.clear()

            if pts_w.shape[0] > 0:
                _, _, yaw_cur = _quat_to_euler_zyx(
                    float(data.qpos[3]),
                    float(data.qpos[4]),
                    float(data.qpos[5]),
                    float(data.qpos[6]),
                )
                cy_c, sy_c = math.cos(yaw_cur), math.sin(yaw_cur)
                dx_w = pts_w[:, 0] - trunk_x
                dy_w = pts_w[:, 1] - trunk_y
                x_rel = cy_c * dx_w + sy_c * dy_w
                y_rel = -sy_c * dx_w + cy_c * dy_w
                corridor = (
                    (x_rel >= 0.50)
                    & (x_rel <= 1.45)
                    & (np.abs(y_rel) <= 0.44)
                    & (pts_w[:, 2] <= min(0.14, trunk_z - 0.18))
                )
                pts_cor = pts_w[corridor]

                # Aggregate per-cell maximum elevation (2.5D top surface: rays hitting the
                # chasm floor underneath an elevated stone must never cancel the stone top).
                cell_max: dict[tuple[int, int], float] = {}
                for px, py, pz in pts_cor:
                    # Unpatched scale collapse compresses forward depth -> horizontal x error!
                    px_est = trunk_x + (float(px) - trunk_x) * scale_mult - temporal_x_drift
                    pz_est = float(pz) * scale_mult
                    k = self._cell_key(px_est, float(py))
                    prev = cell_max.get(k)
                    if prev is None or pz_est > prev:
                        cell_max[k] = pz_est

                for (ix, iy), z_max in cell_max.items():
                    cx = (ix + 0.5) * self.grid_res_x
                    cy = 0.25 if iy >= 0 else -0.25
                    val: float | None = max(0.0, z_max) if z_max >= -0.006 else None
                    self._update_bank(cx, cy, val, trunk_x, trunk_y)

        coverage = self.last_coverage
        _, _, yaw = _quat_to_euler_zyx(
            float(data.qpos[3]),
            float(data.qpos[4]),
            float(data.qpos[5]),
            float(data.qpos[6]),
        )
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        half_length = float(ep_ctx["half_length"])
        half_width = float(ep_ctx["half_width"])
        x_td_base = float(ep_ctx["x_td_base"])
        stone_margin = float(ep_ctx["stone_margin"])
        max_reach_fwd = float(ep_ctx["max_reach_fwd"])
        min_reach_back = float(ep_ctx["min_reach_back"])
        vx_pred = max(0.0, float(ep_ctx.get("vx_pred", 0.0)))
        t_rem_leg = ep_ctx.get("t_rem_leg", {})
        foot_geom_ids = ep_ctx["foot_geom_ids"]

        h_under_leg: dict[str, float] = {}
        h_td_leg: dict[str, float] = {}
        x_td_snap_leg: dict[str, float] = {}
        jumped_gap_leg: dict[str, bool] = {}

        for leg, x_sign, y_sign, _, _ in LEG_SPECS:
            x_hip_w = trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
            y_hip_w = trunk_y + x_sign * half_length * sin_y + y_sign * half_width * cos_y
            x_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 0])
            y_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 1])
            solid_u, h_u = self._is_solid_at(x_foot_w, y_foot_w)
            h_under_leg[leg] = h_u if solid_u else 0.0

            t_rem = float(t_rem_leg.get(leg, 0.0))
            x_hip_td_w = x_hip_w + vx_pred * t_rem * cos_y
            y_hip_td_w = y_hip_w + vx_pred * t_rem * sin_y
            x_nom_w = x_hip_td_w + x_td_base * cos_y
            if stone_margin <= 0.004:
                solid_td, h_td = self._is_solid_at(x_nom_w, y_hip_td_w)
                h_td_leg[leg] = h_td if solid_td else 0.0
                x_td_snap_leg[leg] = x_td_base
                jumped_gap_leg[leg] = False
                continue

            # Require continuous solid support across [xw - stone_margin, xw + stone_margin]
            # (every X-bin in the interval, so narrow open gaps cannot be straddled).
            def _is_safe_stone(xw: float, yw: float) -> tuple[bool, float]:
                ok_c, hc = self._is_solid_at(xw, yw)
                if not ok_c:
                    return False, 0.0
                ix_lo = int(math.floor((xw - stone_margin) / self.grid_res_x))
                ix_hi = int(math.floor((xw + stone_margin) / self.grid_res_x))
                for ix_q in range(ix_lo, ix_hi + 1):
                    ok_q, _ = self._is_solid_at((ix_q + 0.5) * self.grid_res_x, yw)
                    if not ok_q:
                        return False, 0.0
                return True, hc

            safe_nom, h_nom = _is_safe_stone(x_nom_w, y_hip_td_w)
            if safe_nom:
                h_td_leg[leg] = h_nom
                x_td_snap_leg[leg] = x_td_base
                jumped_gap_leg[leg] = False
            else:
                best_rel: float | None = None
                best_h = 0.0
                best_cost = float("inf")
                n_grid = 17
                for gi in range(n_grid):
                    rel_x = min_reach_back + (max_reach_fwd - min_reach_back) * (
                        gi / max(1, n_grid - 1)
                    )
                    xw = x_hip_td_w + rel_x * cos_y
                    yw = y_hip_td_w + rel_x * sin_y
                    ok_s, hs = _is_safe_stone(xw, yw)
                    if not ok_s:
                        continue
                    fwd_bonus = -0.030 if rel_x > x_td_base else 0.0
                    cost = abs(rel_x - x_td_base) + fwd_bonus
                    if cost < best_cost:
                        best_cost = cost
                        best_rel = rel_x
                        best_h = hs
                if best_rel is not None:
                    h_td_leg[leg] = best_h
                    x_td_snap_leg[leg] = best_rel
                    jumped_gap_leg[leg] = best_rel > x_td_base + 0.015
                else:
                    h_td_leg[leg] = h_under_leg[leg]
                    x_td_snap_leg[leg] = x_td_base
                    jumped_gap_leg[leg] = False

        raw_err = 0.012 / eff_scale + temporal_x_drift
        eff_err = raw_err if coverage >= 0.55 else max(raw_err, 0.024)
        return h_under_leg, h_td_leg, x_td_snap_leg, jumped_gap_leg, eff_err, coverage


def _simulate_quadruped_parkour_episode(
    model: mujoco.MjModel,
    *,
    cfg: dict[str, float],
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
    blackout_dur_s: float = 0.25,
    perception_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one stepping-stone, open-gap, and slippery-ice parkour episode."""
    data = mujoco.MjData(model)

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
    # Horizontal stone-localization error scales with scale-floor collapse (`1 / eff_scale`)
    eff_scale = max(float(cfg.get("s_floor", 0.20)), anchor_scale_ep)
    eps_x_base = (0.018 / eff_scale) * (
        1.0 if float(cfg.get("use_spatial_rope", 0.0)) >= 0.5 else 1.8
    )

    # Build 6 stepping stones separated by open gaps; 2 stones are slippery ice patches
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

    blackout_t0 = float(rng.uniform(1.60, 4.20))
    blackout_t1 = blackout_t0 + blackout_dur_s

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
    foot_id_to_leg = {gid: leg for leg, gid in foot_geom_ids.items()}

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
    orig_geom_rgba = model.geom_rgba.copy()
    orig_jnt_stiff = model.jnt_stiffness.copy()
    orig_dof_damp = model.dof_damping.copy()
    orig_gravity = model.opt.gravity.copy()

    # Co-designed morphology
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
    grf_fn_ratio = float(np.clip(cfg.get("grf_fn_ratio", 0.92), 0.45, 0.95))

    # Parkour foothold stone snapping, gap bridging, and adaptive ice cone controls
    stone_margin = float(np.clip(cfg.get("stone_margin", 0.0), 0.0, 0.09))
    gap_reach_gain = float(np.clip(cfg.get("gap_reach_gain", 0.0), 0.0, 1.50))
    mu_ice_floor = float(np.clip(cfg.get("mu_ice_floor", 0.65), 0.12, 0.80))
    slip_cone_decay = float(np.clip(cfg.get("slip_cone_decay", 0.0), 0.0, 1.0))
    ice_vel_scale = float(np.clip(cfg.get("ice_vel_scale", 1.0), 0.40, 1.0))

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

    v_target = float(np.clip(cfg.get("v_target", 0.85), 0.35, 1.30))
    trot_freq = float(np.clip(cfg.get("trot_freq", 2.30), 1.60, 3.20))
    duty_factor = float(np.clip(cfg.get("duty_factor", 0.56), 0.50, 0.68))
    stride_amp = float(np.clip(cfg.get("stride_amp", 0.110), 0.045, 0.16))
    swing_lift = float(np.clip(cfg.get("swing_lift", 0.045), 0.015, 0.13))
    k_step_lift = float(np.clip(cfg.get("k_step_lift", 0.45), 0.0, 2.2))
    step_clear_margin = float(np.clip(cfg.get("step_clear_margin", 0.005), 0.0, 0.065))
    k_cp_sag = float(np.clip(cfg.get("k_cp_sag", 0.08), 0.0, 0.30))
    k_cp_lat = float(np.clip(cfg.get("k_cp_lat", 0.10), 0.0, 0.40))
    k_yaw_steer = float(np.clip(cfg.get("k_yaw_steer", 0.12), 0.0, 0.45))

    try:
        # Configure stepping stones, open gaps, and ice patches in MuJoCo
        model.geom_friction[launch_id, 0] = mu_dry
        model.geom_friction[landing_id, 0] = mu_dry
        model.geom_pos[landing_id, 0] = landing_start_x + 2.50
        model.geom_pos[landing_id, 2] = -STONE_HALF_Z
        model.geom_friction[chasm_id, 0] = mu_dry

        for st, (sid_l, sid_r) in zip(stones, stone_ids_lr, strict=True):
            model.geom_pos[sid_l, 0] = st["x_center"]
            model.geom_pos[sid_r, 0] = st["x_center"]
            model.geom_size[sid_l, 0] = st["half_len"]
            model.geom_size[sid_r, 0] = st["half_len"]
            model.geom_pos[sid_l, 2] = st["h_l"] - STONE_HALF_Z
            model.geom_pos[sid_r, 2] = st["h_r"] - STONE_HALF_Z
            model.geom_friction[sid_l, 0] = st["mu"]
            model.geom_friction[sid_r, 0] = st["mu"]
            if st["is_ice"]:
                ice_geom_set.add(sid_l)
                ice_geom_set.add(sid_r)
                model.geom_rgba[sid_l] = np.array([0.48, 0.84, 0.98, 1.0])
                model.geom_rgba[sid_r] = np.array([0.42, 0.78, 0.96, 1.0])
            else:
                model.geom_rgba[sid_l] = np.array([0.58, 0.64, 0.72, 1.0])
                model.geom_rgba[sid_r] = np.array([0.54, 0.60, 0.68, 1.0])

        # Use geometric mean friction pairing cleanly by keeping foot friction at mu_dry;
        # MuJoCo default priority=0 takes max(geom1, geom2)!! Set stone geom_priority=1 on ice
        # stones so ice stones ACTUALLY enforce low friction `mu_ice` on contact!
        orig_geom_priority = model.geom_priority.copy()
        for sid_l, sid_r in stone_ids_lr:
            model.geom_priority[sid_l] = 1
            model.geom_priority[sid_r] = 1
        for fid in foot_geom_ids.values():
            model.geom_friction[fid, 0] = mu_dry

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

        h_under_leg = {leg: 0.0 for leg, *_ in LEG_SPECS}
        h_td_leg = {leg: 0.0 for leg, *_ in LEG_SPECS}
        h_td_lock_leg = {leg: 0.0 for leg, *_ in LEG_SPECS}
        x_td_world_leg = {
            leg: float(data.geom_xpos[foot_geom_ids[leg], 0]) for leg, *_ in LEG_SPECS
        }
        x_plant_world_leg = {
            leg: float(data.geom_xpos[foot_geom_ids[leg], 0]) for leg, *_ in LEG_SPECS
        }
        x_td_lock_rel = {leg: stride_amp for leg, *_ in LEG_SPECS}
        was_stance_leg = {leg: True for leg, *_ in LEG_SPECS}
        jumped_gap_leg = {leg: False for leg, *_ in LEG_SPECS}
        slip_est = {leg: 0.0 for leg, *_ in LEG_SPECS}
        in_gap_prev = {leg: False for leg, *_ in LEG_SPECS}
        x_bias_sign = -1.0 if float(rng.uniform()) < 0.5 else 1.0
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
        eff_eps_z_live = eps_z

        q_cmd_filt: dict[str, list[float]] = {
            leg: [0.0, q_hip_0, q_knee_0] for leg, *_ in LEG_SPECS
        }
        alpha_filt = 0.34
        gait_phase = 0.0

        active_work = 0.0
        peak_torque_ratio = 0.0
        torque_ratio_sq_sum = 0.0
        torque_ratio_count = 0
        peak_roll_rad = 0.0
        peak_pitch_rad = 0.0
        peak_yaw_rad = 0.0
        slip_steps = 0
        ice_slip_steps = 0
        gap_drops = 0
        fell = False
        canyon_cleared = False
        vel6 = np.zeros(6, dtype=np.float64)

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
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            vx_body = cos_y * float(data.qvel[0]) + sin_y * float(data.qvel[1])
            vy_body = -sin_y * float(data.qvel[0]) + cos_y * float(data.qvel[1])
            vz_world = float(data.qvel[2])

            trunk_x = float(data.qpos[0])
            trunk_y = float(data.qpos[1])
            trunk_z_actual = float(data.qpos[2])

            if trunk_x >= landing_start_x + 0.08 and trunk_z_actual >= 0.18:
                canyon_cleared = True

            peak_roll_rad = max(peak_roll_rad, abs(roll))
            peak_pitch_rad = max(peak_pitch_rad, abs(pitch))
            peak_yaw_rad = max(peak_yaw_rad, abs(yaw))

            drift_mult = (1.0 + drift_time_growth * t) * vo_scale_factor
            eps_r_t = eps_roll_0 * drift_mult * math.sin(1.4 * t + drift_phase_r)
            eps_p_t = eps_pitch_0 * drift_mult * math.sin(1.7 * t + drift_phase_p)
            eps_y_t = eps_yaw_0 * drift_mult * math.sin(1.1 * t + drift_phase_y)

            # Online slip level across all 4 legs drives ice speed moderation & cone shrinking
            slip_level = max(slip_est.values())
            v_ice_mult = 1.0 - (1.0 - ice_vel_scale) * slip_level
            ramp = min(1.0, t / 0.25)
            v_cmd = v_target * v_ice_mult * ramp

            gait_phase = (gait_phase + trot_freq * dt) % 1.0
            t_st = duty_factor / trot_freq
            t_sw = (1.0 - duty_factor) / trot_freq
            kin_half = 0.5 * v_cmd * t_st
            eff_stride = 0.45 * kin_half + 0.55 * stride_amp * (0.4 + 0.6 * ramp)
            vx_err = max(-0.5, min(0.5, v_cmd - last_vx_meas))
            x_td_base = max(0.03, min(0.155, eff_stride + k_cp_sag * (last_vx_meas - v_cmd)))
            x_lo_base = -max(0.03, min(0.155, eff_stride + 0.04 * vx_err))
            v_st_nom = (x_td_base - x_lo_base) / max(t_st, 1e-3)

            max_reach_fwd = min(0.24, 0.145 + 0.075 * gap_reach_gain)
            min_reach_back = -0.05

            leg_phases: list[tuple[float, bool]] = []
            t_rem_leg: dict[str, float] = {}
            n_stance = 0
            for leg_name, _, _, ph_trot, _ in LEG_SPECS:
                phi = (gait_phase + ph_trot) % 1.0
                is_st = phi < duty_factor
                leg_phases.append((phi, is_st))
                if is_st:
                    n_stance += 1
                    # Predict full upcoming swing duration so liftoff immediately has an
                    # accurate touchdown horizon (`t_rem = t_sw`) ready to commit!
                    t_rem_leg[leg_name] = t_sw
                else:
                    t_rem_leg[leg_name] = max(0.0, (1.0 - phi) / trot_freq)
            n_stance = max(1, n_stance)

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
                        ep_ctx = {
                            "half_length": half_length,
                            "half_width": half_width,
                            "x_td_base": x_td_base,
                            "stone_margin": stone_margin,
                            "max_reach_fwd": max_reach_fwd,
                            "min_reach_back": min_reach_back,
                            "vx_pred": max(0.0, last_vx_meas),
                            "t_rem_leg": t_rem_leg,
                            "foot_geom_ids": foot_geom_ids,
                        }
                        (
                            h_under_leg,
                            h_td_leg,
                            x_td_snap_rel,
                            jumped_gap_leg,
                            eff_eps_z_live,
                            _,
                        ) = perception_fn(model, data, t, ep_ctx)
                        vx_p = max(0.0, last_vx_meas)
                        for leg, x_sign, y_sign, _, _ in LEG_SPECS:
                            x_hip_w = (
                                trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
                            )
                            x_hip_td_w = x_hip_w + vx_p * t_rem_leg[leg] * cos_y
                            x_td_world_leg[leg] = x_hip_td_w + x_td_snap_rel[leg] * cos_y
                    else:
                        eff_eps_z_live = eps_z * (1.0 + 0.35 * drift_time_growth * t)
                        x_bias = x_bias_sign * eps_x_base * (1.0 + 0.35 * drift_time_growth * t)
                        vx_p = max(0.0, last_vx_meas)
                        for leg, x_sign, y_sign, _, _ in LEG_SPECS:
                            x_hip_w = (
                                trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
                            )
                            y_hip_w = (
                                trunk_y + x_sign * half_length * sin_y + y_sign * half_width * cos_y
                            )
                            x_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 0])
                            y_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 1])
                            h_u = _query_surface_at_xy(x_foot_w, y_foot_w, intervals)
                            h_under_leg[leg] = 0.0 if h_u is None else h_u

                            t_rem = t_rem_leg[leg]
                            x_hip_td_w = x_hip_w + vx_p * t_rem * cos_y
                            y_hip_td_w = y_hip_w + vx_p * t_rem * sin_y
                            x_nom_w = x_hip_td_w + x_td_base * cos_y
                            if stone_margin > 0.004:
                                x_safe_w, h_td, jumped = _snap_foothold_analytic(
                                    x_hip_td_w,
                                    x_nom_w,
                                    y_hip_td_w,
                                    intervals,
                                    x_bias=x_bias,
                                    stone_margin=stone_margin,
                                    max_reach_fwd=max_reach_fwd,
                                    min_reach_back=min_reach_back,
                                )
                                x_td_world_leg[leg] = x_safe_w
                                h_td_leg[leg] = max(0.0, h_td)
                                jumped_gap_leg[leg] = jumped
                            else:
                                h_t = _query_surface_at_xy(x_nom_w, y_hip_td_w, intervals)
                                h_td_leg[leg] = 0.0 if h_t is None else h_t
                                x_td_world_leg[leg] = x_nom_w
                                jumped_gap_leg[leg] = False

            bo_scale = 1.0 / (1.0 + 0.20 * blackout_damp) if in_blackout else 1.0
            kp_r_eff = (kp_roll_z / (1.0 + beta_roll * abs(eps_r_t))) * bo_scale
            kp_p_eff = (kp_pitch_z / (1.0 + beta_pitch * abs(eps_p_t))) * bo_scale
            kp_y_eff = (kp_yaw / (1.0 + beta_yaw * abs(eps_y_t))) * bo_scale

            dz_roll = max(-0.075, min(0.075, kp_r_eff * last_roll_meas + kd_roll_z * last_wx_meas))
            dz_pitch = max(
                -0.085, min(0.085, kp_p_eff * last_pitch_meas + kd_pitch_z * last_wy_meas)
            )
            yaw_cmd = max(-0.22, min(0.22, kp_y_eff * last_yaw_meas + kd_yaw * last_wz_meas))

            h_mean = 0.25 * sum(h_under_leg.values())
            z_target_trunk = min(0.86 * (l_thigh + l_shin), z_stand)

            # External disturbances
            data.xfrc_applied[trunk_id, :] = 0.0
            if push_t0 <= t <= push_t0 + push_dur:
                data.xfrc_applied[trunk_id, 0] = push_fx
                data.xfrc_applied[trunk_id, 1] = push_fy
            if yaw_push_t0 <= t <= yaw_push_t0 + yaw_push_dur:
                data.xfrc_applied[trunk_id, 5] = push_tz

            grf_r_scale = bo_scale / (1.0 + beta_roll * abs(eps_r_t))
            grf_p_scale = bo_scale / (1.0 + beta_pitch * abs(eps_p_t))
            grf_y_scale = bo_scale / (1.0 + beta_yaw * abs(eps_y_t))
            fn_base = (
                total_mass * GRAVITY
                + grf_kp_z * ((z_target_trunk + h_mean) - trunk_z_actual)
                - grf_kd_z * vz_world
            ) / n_stance

            # Adaptive runtime ice friction cone (`adaptive_ice_friction_cone_safe`)
            mu_eff_runtime = max(
                mu_ice_floor,
                grf_mu_est * (1.0 - slip_cone_decay * slip_level),
            )

            for leg_idx, (leg, x_sign, y_sign, _, _) in enumerate(LEG_SPECS):
                phi, in_stance = leg_phases[leg_idx]
                h_start = h_under_leg[leg]
                h_end = h_td_leg[leg]
                dh_step = max(0.0, h_end - h_start)
                z_hip_est = (
                    trunk_z_actual
                    - x_sign * half_length * math.sin(last_pitch_meas)
                    + y_sign * half_width * math.sin(last_roll_meas)
                )

                x_hip_w = trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
                x_yaw_off = -y_sign * 0.14 * yaw_cmd
                if not in_stance and was_stance_leg[leg]:
                    # Commit world stone target & elevation ONCE at swing liftoff
                    x_plant_world_leg[leg] = x_td_world_leg[leg]
                    h_td_lock_leg[leg] = h_td_leg[leg]
                target_w = x_plant_world_leg[leg]
                h_end = h_td_lock_leg[leg] if not in_stance else h_td_leg[leg]
                dh_step = max(0.0, h_end - h_start)
                x_td_rel_now = max(
                    -0.06,
                    min(max_reach_fwd, (target_w - x_hip_w) / max(0.35, cos_y)),
                )
                if in_stance and not was_stance_leg[leg]:
                    # Lock actual landing offset at touchdown for zero stance discontinuity!
                    x_td_lock_rel[leg] = x_td_rel_now if stone_margin > 0.004 else x_td_base
                was_stance_leg[leg] = in_stance

                x_td = (x_td_rel_now if stone_margin > 0.004 else x_td_base) + x_yaw_off
                x_lo = x_lo_base + x_yaw_off

                if in_stance:
                    u_st = phi / duty_factor
                    x_start_st = x_td_lock_rel[leg] + x_yaw_off
                    x_end_st = max(x_lo, x_start_st - 1.15 * max(0.08, v_cmd * t_st))
                    x_des = x_start_st + (x_end_st - x_start_st) * u_st
                    preload = 0.012 * math.sin(math.pi * u_st)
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
                    )
                else:
                    u_sw = (phi - duty_factor) / (1.0 - duty_factor)
                    if stone_margin > 0.004:
                        # Precision parkour arc: finish horizontal reach by u_sw=0.74 so
                        # q_cmd_filt settles directly over target_w, then drop vertically!
                        u_h = min(1.0, u_sw / 0.74)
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
                    lift_env = math.sin(math.pi * u_sw) ** 0.45
                    h_base = h_start + (h_end - h_start) * s_xy
                    gap_boost = 0.028 if jumped_gap_leg[leg] else 0.0
                    clear_h = swing_lift + step_clear_margin + gap_boost + k_step_lift * dh_step
                    clear_h = max(0.020, min(0.210, clear_h))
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
                    u_st = phi / duty_factor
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
                                * (
                                    grf_k_pitch * grf_p_scale * last_pitch_meas
                                    + 14.0 * last_wy_meas
                                )
                            )
                            * (0.55 + 0.45 * td_ramp),
                        ),
                    )
                    fx_des = (
                        grf_kx * (v_cmd - last_vx_meas) / n_stance
                        + y_sign * grf_k_yaw * grf_y_scale * last_yaw_meas
                    ) * td_ramp
                    fy_des = (
                        -grf_ky * last_vy_meas / n_stance
                        - x_sign * grf_k_yaw * grf_y_scale * last_yaw_meas
                    ) * td_ramp
                    fx_proj, fy_proj = _cone_project_l1(fx_des, fy_des, fn_leg, mu_eff_runtime)
                    z_eff = max(0.15, l_thigh * math.cos(q_h) + l_shin * math.cos(q_h + q_k))
                    tau_a_ff, tau_h_ff, tau_k_ff = _jacobian_transpose_grf(
                        q_h, q_k, l_thigh, l_shin, z_eff, fx_proj, fy_proj, fn_leg
                    )
                    st_pd = (
                        stance_pd_scale
                        * (0.55 + 0.45 * td_ramp)
                        * (1.0 - 0.55 * slip_cone_decay * slip_level)
                    )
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

                raw_ratio = max(
                    abs(tau_a) / MAX_ABD_TORQUE,
                    abs(tau_h) / MAX_HIP_TORQUE,
                    abs(tau_k) / MAX_KNEE_TORQUE,
                )
                tau_a = max(-MAX_ABD_TORQUE, min(MAX_ABD_TORQUE, tau_a))
                tau_h = max(-MAX_HIP_TORQUE, min(MAX_HIP_TORQUE, tau_h))
                tau_k = max(-MAX_KNEE_TORQUE, min(MAX_KNEE_TORQUE, tau_k))
                peak_torque_ratio = max(peak_torque_ratio, min(1.0, raw_ratio))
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

            mujoco.mj_step(model, data)

            if step % 4 == 0:
                # Detect feet dropping into open gaps (`z_foot < -0.05 m`)
                for leg, fid in foot_geom_ids.items():
                    fz = float(data.geom_xpos[fid, 2])
                    in_gap = fz < -0.045
                    if in_gap and not in_gap_prev[leg]:
                        gap_drops += 1
                    in_gap_prev[leg] = in_gap
                    slip_est[leg] *= 0.92

                skidded = False
                ice_skidded = False
                for c_idx in range(data.ncon):
                    con = data.contact[c_idx]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 in foot_id_to_leg:
                        foot_id, other_id = g1, g2
                    elif g2 in foot_id_to_leg:
                        foot_id, other_id = g2, g1
                    else:
                        continue
                    f_con = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(model, data, c_idx, f_con)
                    if abs(float(f_con[0])) <= 5.0:
                        continue
                    mujoco.mj_objectVelocity(
                        model, data, mujoco.mjtObj.mjOBJ_GEOM, foot_id, vel6, 0
                    )
                    r_rel = con.pos - data.geom_xpos[foot_id]
                    v_patch = vel6[3:6] + np.cross(vel6[0:3], r_rel)
                    v_tan = math.hypot(float(v_patch[0]), float(v_patch[1]))
                    if v_tan > 0.14:
                        leg_hit = foot_id_to_leg[foot_id]
                        slip_est[leg_hit] = min(1.0, max(slip_est[leg_hit], min(1.0, v_tan / 0.35)))
                        skidded = True
                        if other_id in ice_geom_set:
                            ice_skidded = True
                if skidded:
                    slip_steps += 1
                if ice_skidded:
                    ice_slip_steps += 1

            # Fall termination: trunk plunges into chasm or flips past 50 deg
            if trunk_z_actual < 0.06 or abs(roll) > 0.90 or abs(pitch) > 0.92:
                fell = True
                break

        forward_x = float(data.qpos[0])
        dist = max(0.30, forward_x)
        cot = active_work / (total_mass * GRAVITY * dist)
        return {
            "survived": not fell,
            "canyon_cleared": canyon_cleared and not fell,
            "forward_x_m": forward_x,
            "cot": cot,
            "peak_torque_ratio": peak_torque_ratio,
            "rms_torque_ratio": math.sqrt(torque_ratio_sq_sum / max(1, torque_ratio_count)),
            "peak_roll_deg": math.degrees(peak_roll_rad),
            "peak_pitch_deg": math.degrees(peak_pitch_rad),
            "peak_yaw_deg": math.degrees(peak_yaw_rad),
            "slip_steps": slip_steps,
            "ice_slip_steps": ice_slip_steps,
            "gap_drops": gap_drops,
            "eps_z_mm": eff_eps_z_live * 1000.0,
        }
    finally:
        model.body_mass[:] = orig_body_mass
        model.body_inertia[:] = orig_body_inertia
        model.body_pos[:] = orig_body_pos
        model.geom_pos[:] = orig_geom_pos
        model.geom_size[:] = orig_geom_size
        model.geom_friction[:] = orig_geom_friction
        model.geom_rgba[:] = orig_geom_rgba
        model.geom_priority[:] = orig_geom_priority
        model.jnt_stiffness[:] = orig_jnt_stiff
        model.dof_damping[:] = orig_dof_damp
        model.opt.gravity[:] = orig_gravity


def evaluate_quadruped_parkour_mujoco(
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
    blackout_dur_s: float = 0.25,
    perception_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run batched 12-DOF stepping-stone, open-gap, and slippery-ice parkour episodes."""
    merged = {**DEFAULT_BLIND_PARKOUR_BASELINE, **cfg}
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    rng = np.random.default_rng(seed)
    episodes = [
        _simulate_quadruped_parkour_episode(
            model,
            cfg=merged,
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
            perception_fn=perception_fn,
        )
        for _ in range(n_episodes)
    ]

    surv = sum(1 for e in episodes if e["survived"]) / n_episodes
    canyon_rate = sum(1 for e in episodes if e["canyon_cleared"]) / n_episodes
    mean_forward_x = float(np.mean([e["forward_x_m"] for e in episodes]))
    min_forward_x = float(np.min([e["forward_x_m"] for e in episodes]))
    mean_cot = float(np.mean([e["cot"] for e in episodes]))
    max_torque_ratio = float(np.max([e["peak_torque_ratio"] for e in episodes]))
    mean_rms_torque_ratio = float(np.mean([e["rms_torque_ratio"] for e in episodes]))
    med_peak_roll_deg = float(np.median([e["peak_roll_deg"] for e in episodes]))
    med_peak_pitch_deg = float(np.median([e["peak_pitch_deg"] for e in episodes]))
    med_peak_yaw_deg = float(np.median([e["peak_yaw_deg"] for e in episodes]))
    total_slip = int(sum(e["slip_steps"] for e in episodes))
    mean_slip_per_ep = total_slip / n_episodes
    total_ice_slip = int(sum(e["ice_slip_steps"] for e in episodes))
    total_gap_drops = int(sum(e["gap_drops"] for e in episodes))
    mean_gap_drops = total_gap_drops / n_episodes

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
        and canyon_rate >= 0.75
        and mean_forward_x >= 2.80
        and mean_gap_drops <= 1.25
        and mean_cot < 2.20
        and max_torque_ratio <= 1.0
    )
    score = (
        140.0 * surv
        + 45.0 * canyon_rate
        + (20.0 if surv >= 1.0 and canyon_rate >= 1.0 else 0.0)
        + 12.0 * min(mean_forward_x, 5.0)
        + 32.0 / (0.25 + mean_cot)
        - 16.0 * mean_gap_drops
        - 22.0 * max_torque_ratio
        - 28.0 * mean_rms_torque_ratio
        - 0.045 * mean_slip_per_ep
        - 0.06 * (total_ice_slip / n_episodes)
        - 0.30 * med_peak_yaw_deg
    )
    if not passed:
        score = min(score, 45.0)

    return {
        "n_episodes": n_episodes,
        "survival_rate": round(surv, 4),
        "recovery_rate": round(surv, 4),
        "canyon_clear_rate": round(canyon_rate, 4),
        "mean_forward_x_m": round(mean_forward_x, 3),
        "min_forward_x_m": round(min_forward_x, 3),
        "mean_cot": round(mean_cot, 4),
        "cost_of_transport": round(mean_cot, 4),
        "max_torque_ratio": round(max_torque_ratio, 4),
        "mean_rms_torque_ratio": round(mean_rms_torque_ratio, 4),
        "median_peak_roll_deg": round(med_peak_roll_deg, 2),
        "median_peak_pitch_deg": round(med_peak_pitch_deg, 2),
        "median_peak_yaw_deg": round(med_peak_yaw_deg, 2),
        "total_slip_steps": total_slip,
        "mean_slip_per_ep": round(mean_slip_per_ep, 2),
        "total_ice_slip_steps": total_ice_slip,
        "total_gap_drops": total_gap_drops,
        "mean_gap_drops": round(mean_gap_drops, 3),
        "friction_violations": total_slip,
        "passed": passed,
        "score": round(score, 2),
    }


def simulate_quadruped_parkour_mujoco(
    cfg: dict[str, float], *, n_episodes: int = 16
) -> dict[str, Any]:
    """Standard MAP-Elites falsifier entrypoint for `--track quadruped_parkour`."""
    return evaluate_quadruped_parkour_mujoco(cfg, n_episodes=n_episodes, seed=0)


def run_adversarial_suite(cfg: dict[str, float], *, n_episodes: int = 20) -> dict[str, Any]:
    """Adversarial parkour suite: 13-18 cm open gaps, mu=0.14-0.22 slick ice, 48 N push."""
    return evaluate_quadruped_parkour_mujoco(
        cfg,
        n_episodes=n_episodes,
        seed=42,
        duration_s=9.5,
        gap_width_range=(0.12, 0.17),
        stone_len_range=(0.26, 0.32),
        step_elev_max=0.095,
        mu_dry_range=(0.52, 0.88),
        mu_ice_range=(0.14, 0.22),
        payload_range=(0.82, 1.18),
        drift_max=0.080,
        lat_push_max_n=48.0,
        sag_push_max_n=26.0,
        yaw_push_max_nm=8.5,
        slope_roll_max=0.060,
        raw_z_err_max=0.026,
        blackout_dur_s=0.32,
    )


def benchmark_quadruped_parkour_ablation(n_episodes: int = 12) -> list[dict[str, Any]]:
    """Compare blind baseline vs unpatched GCT vs verified parkour stone+ice controller."""
    suites = [
        ("blind_fixed_trot_baseline", DEFAULT_BLIND_PARKOUR_BASELINE),
        (
            "unpatched_gct_no_ice_cone",
            {
                **VERIFIED_PARKOUR_SEED,
                "s_floor": 0.20,
                "use_spatial_rope": 0.0,
                "use_grf_cone_proj": 0.0,
                "stone_margin": 0.0,
                "gap_reach_gain": 0.0,
                "slip_cone_decay": 0.0,
                "mu_ice_floor": 0.65,
                "ice_vel_scale": 1.0,
            },
        ),
        ("verified_parkour_seed", VERIFIED_PARKOUR_SEED),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in suites:
        res = evaluate_quadruped_parkour_mujoco(cfg, n_episodes=n_episodes, seed=0)
        rows.append({"config": name, **res})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Real MuJoCo 4.1 stepping-stones, open-gaps, and ice parkour falsifier"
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
            else simulate_quadruped_parkour_mujoco(cfg, n_episodes=args.episodes)
        )
        print(json.dumps(res))
        return

    rows = benchmark_quadruped_parkour_ablation(n_episodes=args.episodes)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<28} surv={r['survival_rate']:.3f} "
            f"| canyon={r['canyon_clear_rate']:.3f} "
            f"| x={r['mean_forward_x_m']:>4.2f}m | CoT={r['mean_cot']:.3f} "
            f"| gaps={r['mean_gap_drops']:.2f}/ep | ice_slip={r['total_ice_slip_steps']:>4d} "
            f"| slip={r['mean_slip_per_ep']:>5.1f} | pass={str(r['passed']):<5} "
            f"| score={r['score']:.1f}"
        )


if __name__ == "__main__":
    main()
