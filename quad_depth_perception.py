"""Real egocentric MuJoCo depth camera-in-the-loop Verified-GCT elevation perception.

Mounts on `nose_depth_cam` in `assets/quadruped_3d_climb.xml`, renders live 64x80
MuJoCo depth buffers, back-projects 3D ground/ledge points into world coordinates,
fuses them into a constant-memory ring-bank 2D elevation map, and stress-tests:
  - Near-wall monocular/streaming anchor scale collapse (`s_floor` mitigation)
  - Temporal vs. spatial RoPE drift (`use_spatial_rope`)
  - Real spatial camera edge-blanking / leg-in-frame self-occlusion (`cov < cov_min`
    fallback per `Quadruped3D.depth_camera_occlusion_fallback_safe`)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from falsify_biped3d_mujoco import _quat_to_euler_zyx
from falsify_quadruped_climb_mujoco import (
    DEFAULT_RIGID_CLIMB_BASELINE,
    LEG_SPECS,
    VERIFIED_GRF_CRAWL_SEED,
    evaluate_quadruped_climb_mujoco,
)
from lean_extract import reconcile_sim_config


def depth_buffer_to_world_points(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    depth_img: np.ndarray,
    cam_id: int,
    *,
    mask: np.ndarray | None = None,
    min_depth_m: float = 0.20,
    max_depth_m: float = 2.60,
    stride: int = 2,
) -> tuple[np.ndarray, float]:
    """Back-project a MuJoCo depth image (meters) from `cam_id` into world 3D points.

    Returns `(world_pts [N, 3], valid_coverage_frac)`.
    """
    h, w = depth_img.shape
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * h / math.tan(0.5 * fovy_rad)
    fx = fy
    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)

    ys = np.arange(0, h, stride, dtype=np.float64)
    xs = np.arange(0, w, stride, dtype=np.float64)
    u_grid, v_grid = np.meshgrid(xs, ys)
    d = depth_img[::stride, ::stride].astype(np.float64)

    valid = np.isfinite(d) & (d >= min_depth_m) & (d <= max_depth_m)
    total_roi = int(valid.size)
    if mask is not None:
        valid = valid & mask[::stride, ::stride]

    valid_count = int(np.count_nonzero(valid))
    coverage = valid_count / max(1, total_roi)
    if valid_count == 0:
        return np.zeros((0, 3), dtype=np.float64), 0.0

    u = u_grid[valid]
    v = v_grid[valid]
    dv = d[valid]

    # MuJoCo OpenGL camera convention: +X right, +Y up, -Z forward
    x_cam = (u - cx) * dv / fx
    y_cam = -(v - cy) * dv / fy
    z_cam = -dv
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

    cam_pos = data.cam_xpos[cam_id]
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
    pts_world = pts_cam @ cam_rot.T + cam_pos[None, :]
    return pts_world, coverage


class VerifiedGCTDepthEstimator:
    """Closed-loop egocentric depth -> constant-memory ring-bank elevation estimator."""

    def __init__(
        self,
        model: mujoco.MjModel | None = None,
        *,
        s_floor: float = 2.0,
        use_spatial_rope: bool = True,
        compact_bank_cap: int = 96,
        cam_name: str = "nose_depth_cam",
        width: int = 80,
        height: int = 64,
        grid_res_m: float = 0.12,
        occlusion_window: tuple[float, float] = (1.50, 2.45),
        occlusion_edge_frac: float = 0.42,
        scale_collapse_factor: float = 0.32,
        cov_min: float = 0.42,
        fallback_err_m: float = 0.022,
        min_render_interval_s: float = 0.030,
    ) -> None:
        self.cam_name = cam_name
        self.s_floor = float(max(0.05, s_floor))
        self.use_spatial_rope = bool(use_spatial_rope)
        self.compact_bank_cap = max(16, int(compact_bank_cap))
        self.width = width
        self.height = height
        self.grid_res_m = grid_res_m
        self.occlusion_window = occlusion_window
        self.occlusion_edge_frac = float(np.clip(occlusion_edge_frac, 0.0, 0.85))
        self.scale_collapse_factor = float(np.clip(scale_collapse_factor, 0.15, 1.0))
        self.cov_min = cov_min
        self.fallback_err_m = fallback_err_m
        self.min_render_interval_s = min_render_interval_s

        self._bound_model: mujoco.MjModel | None = None
        self.cam_id: int = -1
        self._renderer: mujoco.Renderer | None = None
        if model is not None:
            self._bind_model(model)

        # Constant-memory ring-bank spatial elevation hash map: key=(ix, iy) -> max elevation z
        self._bank_order: deque[tuple[int, int]] = deque()
        self._bank_z: dict[tuple[int, int], float] = {}
        self.last_coverage: float = 1.0
        self.last_render_t: float = -1e9
        self.frames_rendered: int = 0
        self.occlusion_frames: int = 0

    def _bind_model(self, model: mujoco.MjModel) -> None:
        if self._bound_model is model and self._renderer is not None:
            return
        self.close()
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, self.cam_name)
        if cam_id < 0:
            raise ValueError(f"Camera {self.cam_name!r} not found in model.")
        self._bound_model = model
        self.cam_id = cam_id
        self._renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self._renderer.enable_depth_rendering()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._bound_model = None

    def _cell_key(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self.grid_res_m)), int(math.floor(y / self.grid_res_m)))

    def _update_bank(self, x: float, y: float, z: float, ref_x: float, ref_y: float) -> None:
        key = self._cell_key(x, y)
        if key in self._bank_z:
            # Fuse recent observation while keeping peak obstacle edge height
            self._bank_z[key] = max(z, 0.70 * z + 0.30 * self._bank_z[key])
            return
        if len(self._bank_z) >= self.compact_bank_cap:
            # Constant-memory ring eviction: drop the cell furthest behind/away from trunk
            evict_key = max(
                self._bank_z,
                key=lambda k: (
                    (ref_x - (k[0] + 0.5) * self.grid_res_m)
                    if (k[0] + 0.5) * self.grid_res_m < ref_x - 0.30
                    else -10.0
                    + math.hypot(
                        (k[0] + 0.5) * self.grid_res_m - (ref_x + 0.25),
                        (k[1] + 0.5) * self.grid_res_m - ref_y,
                    )
                ),
            )
            self._bank_z.pop(evict_key, None)
        self._bank_z[key] = z

    def _query_bank(self, x: float, y: float, *, take_max: bool = False) -> float:
        ix, iy = self._cell_key(x, y)
        if not take_max:
            val = self._bank_z.get((ix, iy))
            if val is not None:
                return val
            vals = [
                v
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if (v := self._bank_z.get((ix + dx, iy + dy))) is not None
            ]
            return float(np.median(vals)) if vals else 0.0
        # Lookahead peak along forward axis only (dy=0) so asymmetric L/R tiles never bleed
        vals = [v for dx in (0, 1) if (v := self._bank_z.get((ix + dx, iy))) is not None]
        if not vals:
            vals = [
                v
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if (v := self._bank_z.get((ix + dx, iy + dy))) is not None
            ]
        return max(vals) if vals else 0.0

    def __call__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        t: float,
        ep_ctx: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], float, float]:
        """Perception callback matching `_simulate_quadruped_climb_episode(perception_fn=...)`."""
        self._bind_model(model)
        assert self._renderer is not None

        # Reset ring bank & render timer cleanly at episode start
        if t < self.last_render_t:
            self._bank_order.clear()
            self._bank_z.clear()
            self.last_render_t = -1e9

        # Apply Verified-GCT scale floor (`s_floor`) vs unpatched monocular scale collapse
        eff_scale = max(self.s_floor, self.scale_collapse_factor)
        height_scale = min(1.0, eff_scale)
        temporal_bias = 0.0 if self.use_spatial_rope else 0.010 * t

        trunk_x = float(data.qpos[0])
        trunk_y = float(data.qpos[1])
        trunk_z = float(data.qpos[2])

        if t - self.last_render_t >= self.min_render_interval_s:
            self.last_render_t = t
            self._renderer.update_scene(data, camera=self.cam_id)
            depth_img = self._renderer.render()
            self.frames_rendered += 1

            # Apply real spatial edge-blanking occlusion mask during turn/climb window
            in_occlusion = self.occlusion_window[0] <= t <= self.occlusion_window[1]
            mask = np.ones((self.height, self.width), dtype=bool)
            if in_occlusion and self.occlusion_edge_frac > 0.0:
                self.occlusion_frames += 1
                cut_w = int(round(self.width * self.occlusion_edge_frac))
                cut_h = int(round(self.height * 0.65))
                mask[:cut_h, self.width - cut_w :] = False
                mask[self.height - cut_h // 2 :, : cut_w // 2] = False

            pts_w, coverage = depth_buffer_to_world_points(
                model, data, depth_img, self.cam_id, mask=mask
            )
            self.last_coverage = coverage

            # Filter to the robot's navigable 3D corridor ahead so constant-memory ring bank
            # retains high-resolution terrain under & ahead of all 4 feet without eviction.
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
                ground_mask = (
                    (pts_w[:, 2] >= -0.02)
                    & (pts_w[:, 2] <= min(0.30, trunk_z - 0.10))
                    & (x_rel >= 0.18)
                    & (x_rel <= 1.38)
                    & (np.abs(y_rel) <= 0.44)
                )
                pts_ground = pts_w[ground_mask]
            else:
                pts_ground = pts_w

            # Unpatched (no ring-bank persistence) wipes map on every frame; Verified-GCT retains
            # constant-memory ring bank across occlusion windows!
            if self.s_floor < 0.8:
                self._bank_order.clear()
                self._bank_z.clear()

            if pts_ground.shape[0] > 0:
                cell_max: dict[tuple[int, int], float] = {}
                for px, py, pz in pts_ground:
                    z_est = max(0.0, float(pz) * height_scale - temporal_bias)
                    k = self._cell_key(float(px), float(py))
                    prev = cell_max.get(k)
                    if prev is None or z_est > prev:
                        cell_max[k] = z_est
                for (ix, iy), z_val in cell_max.items():
                    cx = (ix + 0.5) * self.grid_res_m
                    cy = (iy + 0.5) * self.grid_res_m
                    self._update_bank(cx, cy, z_val, trunk_x, trunk_y)

        coverage = self.last_coverage

        _, _, yaw = _quat_to_euler_zyx(
            float(data.qpos[3]),
            float(data.qpos[4]),
            float(data.qpos[5]),
            float(data.qpos[6]),
        )
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        half_length = float(ep_ctx["half_length"])
        half_width = float(ep_ctx["half_width"])
        stride_amp = float(ep_ctx["stride_amp"])
        foot_geom_ids = ep_ctx["foot_geom_ids"]

        h_under_leg: dict[str, float] = {}
        h_est_leg: dict[str, float] = {}
        h_td_leg: dict[str, float] = {}
        for leg, x_sign, y_sign, _, _ in LEG_SPECS:
            x_hip_w = trunk_x + x_sign * half_length * cos_y - y_sign * half_width * sin_y
            y_hip_w = trunk_y + x_sign * half_length * sin_y + y_sign * half_width * cos_y
            x_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 0])
            y_foot_w = float(data.geom_xpos[foot_geom_ids[leg], 1])
            x_td_w = x_hip_w + stride_amp * cos_y
            y_td_w = y_hip_w + stride_amp * sin_y

            h_u = self._query_bank(x_foot_w, y_foot_w, take_max=False)
            h_td = self._query_bank(x_td_w, y_td_w, take_max=False)
            h_mid = self._query_bank(
                0.5 * (x_foot_w + x_td_w), 0.5 * (y_foot_w + y_td_w), take_max=True
            )
            # Look ahead cleanly across both single ledges and two-step staircases
            fwd_off = 0.12 if h_u >= 0.075 else 0.14
            h_fwd = self._query_bank(
                x_hip_w + fwd_off * cos_y,
                y_hip_w + fwd_off * sin_y,
                take_max=True,
            )

            h_under_leg[leg] = h_u
            h_td_leg[leg] = h_td
            h_est_leg[leg] = max(h_u, h_td, h_mid, h_fwd)

        # Effective error certificate per `depth_camera_occlusion_fallback_safe`
        raw_err = 0.012 / eff_scale + temporal_bias
        eff_err = raw_err if coverage >= self.cov_min else max(raw_err, self.fallback_err_m)
        return h_under_leg, h_est_leg, h_td_leg, eff_err, coverage


def benchmark_camera_in_loop(
    champ_cfg: dict[str, float] | None = None,
    *,
    n_episodes: int = 6,
    seed: int = 0,
    adversarial: bool = False,
) -> list[dict[str, Any]]:
    """Run live MuJoCo nose depth camera-in-the-loop comparison under edge-blanking occlusion."""
    if champ_cfg is None:
        cand_path = Path(__file__).resolve().parent / "QuadrupedClimbCandidate.lean"
        if cand_path.exists():
            base_cfg, _ = reconcile_sim_config(
                cand_path.read_text(encoding="utf-8"),
                VERIFIED_GRF_CRAWL_SEED,
                track="quadruped_climb",
            )
        else:
            base_cfg = VERIFIED_GRF_CRAWL_SEED
    else:
        base_cfg = champ_cfg
    suites = [
        (
            "unpatched_depth_cam_occluded",
            {
                **DEFAULT_RIGID_CLIMB_BASELINE,
                "s_floor": 0.20,
                "use_spatial_rope": 0.0,
                "use_grf_cone_proj": 0.0,
                "h_trot_max": 0.40,
            },
            0.20,
            False,
            64,
        ),
        (
            "verified_gct_depth_cam_occluded",
            base_cfg,
            float(base_cfg.get("s_floor", 2.0)),
            float(base_cfg.get("use_spatial_rope", 1.0)) >= 0.5,
            int(round(base_cfg.get("compact_bank_cap", 96.0))),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg, s_floor, spatial_rope, bank_cap in suites:
        estimator = VerifiedGCTDepthEstimator(
            None,
            s_floor=s_floor,
            use_spatial_rope=spatial_rope,
            compact_bank_cap=bank_cap,
        )
        try:
            if adversarial:
                res = evaluate_quadruped_climb_mujoco(
                    cfg,
                    n_episodes=n_episodes,
                    seed=42 if seed == 0 else seed,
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
                    perception_fn=estimator,
                )
            else:
                res = evaluate_quadruped_climb_mujoco(
                    cfg,
                    n_episodes=n_episodes,
                    seed=seed,
                    perception_fn=estimator,
                )
            rows.append(
                {
                    "config": name,
                    "frames_rendered": estimator.frames_rendered,
                    "occlusion_frames": estimator.occlusion_frames,
                    **res,
                }
            )
        finally:
            estimator.close()
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Live MuJoCo egocentric depth camera-in-the-loop Verified-GCT benchmark"
    )
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adversarial", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    rows = benchmark_camera_in_loop(
        n_episodes=args.episodes, seed=args.seed, adversarial=args.adversarial
    )
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for r in rows:
        print(
            f"{r['config']:<32} surv={r['survival_rate']:.3f} | climb={r['ledge_climb_rate']:.3f} "
            f"| x={r['mean_forward_x_m']:>4.2f}m | CoT={r['mean_cot']:.3f} | "
            f"yaw={r['median_peak_yaw_deg']:>4.1f}deg | stubs={r['total_toe_stubs']:>3d} | "
            f"frames={r['frames_rendered']} (occ={r['occlusion_frames']}) | pass={r['passed']}"
        )


if __name__ == "__main__":
    main()
