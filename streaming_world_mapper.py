"""Edge-budgeted streaming world-frame metric mapper (RGB / 360° / multi-view).

Implements the hardware-agnostic invariants proven in `Axioms/EdgeMapping.lean`:
  - `edge_vram_budget_invariant`: hard O(1) total memory cap across infinite
    streaming horizons (`t -> inf`) so co-resident depth streams and RL
    policies are never starved on memory-constrained edge accelerators.
  - `spatial_grid_360_rope_phase_bounded`: time-invariant clamped integer
    world-grid phase indices for 360° / loop-closure revisits.
  - `world_frame_grid_elevation_error_bound`: metric scale-floor (`s_floor >= 1`)
    protection preventing near-wall scale collapse from corrupting pose or
    2.5D elevation maps.

Outputs world-frame metric pose, 2.5D elevation/confidence/traversability
grids, and uncertainty-gated high-level `(v_cmd, w_cmd)` navigation commands
without touching inner-loop locomotion PD gains.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from onnx_shield_harness import nav_velocity_envelope

_BYTES_PER_MB = 1024.0 * 1024.0


@dataclass(frozen=True)
class EdgeMemoryBudget:
    """Reconcilable edge RAM/VRAM budget matching `EdgeMapping.EdgeMemoryConfig`."""

    m_model_mb: float
    m_policy_mb: float
    m_sensors_mb: float
    bytes_per_kv_token: float
    n_anchor: int
    k_window: int
    m_tokens: int
    c_compact: int
    compact_bank_cap: int
    budget_mb: float

    def __post_init__(self) -> None:
        if self.bytes_per_kv_token < 0.0:
            raise ValueError("bytes_per_kv_token must be non-negative")
        if self.budget_mb <= 0.0:
            raise ValueError("budget_mb must be strictly positive")
        for name in ("n_anchor", "k_window", "m_tokens", "c_compact", "compact_bank_cap"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")

    def ring_bank_kv_tokens(self, t_step: int) -> int:
        if t_step < 0:
            raise ValueError("t_step must be non-negative")
        return (self.n_anchor + self.k_window) * self.m_tokens + min(
            self.c_compact * t_step, self.compact_bank_cap
        )

    def max_kv_tokens(self) -> int:
        return (self.n_anchor + self.k_window) * self.m_tokens + self.compact_bank_cap

    def total_memory_mb(self, t_step: int) -> float:
        kv_mb = (self.bytes_per_kv_token * self.ring_bank_kv_tokens(t_step)) / _BYTES_PER_MB
        return self.m_model_mb + self.m_policy_mb + self.m_sensors_mb + kv_mb

    def peak_memory_mb(self) -> float:
        kv_mb = (self.bytes_per_kv_token * self.max_kv_tokens()) / _BYTES_PER_MB
        return self.m_model_mb + self.m_policy_mb + self.m_sensors_mb + kv_mb

    def headroom_mb(self) -> float:
        return self.budget_mb - self.peak_memory_mb()

    def fits_budget(self) -> bool:
        return self.peak_memory_mb() <= self.budget_mb

    def assert_budget(self) -> None:
        if not self.fits_budget():
            raise MemoryError(
                f"Peak edge memory {self.peak_memory_mb():.1f} MB exceeds budget "
                f"{self.budget_mb:.1f} MB (shortfall {-self.headroom_mb():.1f} MB)."
            )


def spatial_grid_phase(
    world_xyz: np.ndarray | tuple[float, float, float],
    *,
    cell_size_m: float = 0.5,
    max_phase: int = 512,
) -> tuple[int, int, int]:
    """Quantize world coordinates into time-invariant clamped integer spatial RoPE phase."""
    if cell_size_m <= 0.0:
        raise ValueError("cell_size_m must be strictly positive")
    if max_phase < 0:
        raise ValueError("max_phase must be non-negative")
    xyz = np.asarray(world_xyz, dtype=np.float64).reshape(3)
    out: list[int] = []
    for coord in xyz:
        idx = int(math.floor(float(coord) / cell_size_m))
        clamped = max(-max_phase, min(max_phase, idx))
        out.append(clamped)
    return out[0], out[1], out[2]


@dataclass(frozen=True)
class CompactKeyframeToken:
    """Fixed-size ring-bank keyframe entry keyed by time-invariant spatial phase."""

    spatial_phase: tuple[int, int, int]
    world_pos: tuple[float, float, float]
    yaw_rad: float
    last_step: int


@dataclass(frozen=True)
class WorldMapSnapshot:
    """Immutable telemetry snapshot emitted after each streaming map update."""

    step: int
    world_pos: np.ndarray
    yaw_rad: float
    effective_scale: float
    spatial_phase: tuple[int, int, int]
    ring_bank_len: int
    memory_mb: float
    local_confidence: float
    traversable_fraction: float


class StreamingWorldMapper:
    """Constant-memory world-frame metric pose & 2.5D traversability mapper."""

    def __init__(
        self,
        memory_budget: EdgeMemoryBudget,
        *,
        s_floor: float = 2.0,
        cell_size_m: float = 0.15,
        grid_half_extent_m: float = 6.0,
        spatial_rope_cell_m: float = 0.5,
        max_phase: int = 512,
        max_traversable_step_m: float = 0.18,
        min_traversable_drop_m: float = -0.20,
    ) -> None:
        if s_floor < 1.0:
            raise ValueError("s_floor must be >= 1.0 per Verified-GCT scale-floor invariant")
        if cell_size_m <= 0.0 or grid_half_extent_m <= 0.0:
            raise ValueError("cell_size_m and grid_half_extent_m must be positive")
        memory_budget.assert_budget()

        self.memory_budget = memory_budget
        self.s_floor = float(s_floor)
        self.cell_size_m = float(cell_size_m)
        self.grid_half_extent_m = float(grid_half_extent_m)
        self.spatial_rope_cell_m = float(spatial_rope_cell_m)
        self.max_phase = int(max_phase)
        self.max_traversable_step_m = float(max_traversable_step_m)
        self.min_traversable_drop_m = float(min_traversable_drop_m)

        self.grid_n = int(round((2.0 * self.grid_half_extent_m) / self.cell_size_m)) + 1
        self.height_map = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.confidence_map = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.traversable_map = np.ones((self.grid_n, self.grid_n), dtype=bool)

        self.world_pos = np.zeros(3, dtype=np.float64)
        self.yaw_rad: float = 0.0
        self.step_count: int = 0
        self._ring_order: deque[tuple[int, int, int]] = deque()
        self._ring_bank: dict[tuple[int, int, int], CompactKeyframeToken] = {}

    def _xy_to_grid(self, x: float, y: float) -> tuple[int, int] | None:
        ix = int(round((x + self.grid_half_extent_m) / self.cell_size_m))
        iy = int(round((y + self.grid_half_extent_m) / self.cell_size_m))
        if 0 <= ix < self.grid_n and 0 <= iy < self.grid_n:
            return ix, iy
        return None

    def _upsert_ring_token(self, phase: tuple[int, int, int]) -> None:
        cap = self.memory_budget.compact_bank_cap
        if cap == 0:
            return
        token = CompactKeyframeToken(
            spatial_phase=phase,
            world_pos=(
                float(self.world_pos[0]),
                float(self.world_pos[1]),
                float(self.world_pos[2]),
            ),
            yaw_rad=self.yaw_rad,
            last_step=self.step_count,
        )
        if phase in self._ring_bank:
            self._ring_bank[phase] = token
            return
        while len(self._ring_bank) >= cap and self._ring_order:
            oldest = self._ring_order.popleft()
            self._ring_bank.pop(oldest, None)
        self._ring_order.append(phase)
        self._ring_bank[phase] = token

    def _recompute_traversability(self) -> None:
        valid = self.confidence_map > 1e-6
        grad_x = np.zeros_like(self.height_map)
        grad_y = np.zeros_like(self.height_map)
        grad_x[1:, :] = self.height_map[1:, :] - self.height_map[:-1, :]
        grad_y[:, 1:] = self.height_map[:, 1:] - self.height_map[:, :-1]
        steep_up = (grad_x > self.max_traversable_step_m) | (grad_y > self.max_traversable_step_m)
        steep_drop = (grad_x < self.min_traversable_drop_m) | (grad_y < self.min_traversable_drop_m)
        self.traversable_map = ~(valid & (steep_up | steep_drop))

    def update(
        self,
        delta_pos_raw: np.ndarray,
        delta_yaw_rad: float,
        *,
        raw_scale: float,
        world_points_xyz: np.ndarray | None = None,
        point_confidences: np.ndarray | None = None,
    ) -> WorldMapSnapshot:
        """Fuse one streaming frame with floored metric scale and O(1) ring-bank memory."""
        self.step_count += 1
        eff_scale = max(self.s_floor, float(raw_scale))
        d_raw = np.asarray(delta_pos_raw, dtype=np.float64).reshape(3)
        # Apply scale-floored metric normalization so near-wall raw_scale -> 0 cannot explode pose.
        self.world_pos = self.world_pos + d_raw / eff_scale
        self.yaw_rad = float(self.yaw_rad + delta_yaw_rad)

        phase = spatial_grid_phase(
            self.world_pos, cell_size_m=self.spatial_rope_cell_m, max_phase=self.max_phase
        )
        self._upsert_ring_token(phase)

        if world_points_xyz is not None:
            pts = np.asarray(world_points_xyz, dtype=np.float64).reshape(-1, 3)
            confs = (
                np.ones(pts.shape[0], dtype=np.float64)
                if point_confidences is None
                else np.clip(np.asarray(point_confidences, dtype=np.float64).reshape(-1), 0.0, 1.0)
            )
            for idx in range(pts.shape[0]):
                cell = self._xy_to_grid(float(pts[idx, 0]), float(pts[idx, 1]))
                if cell is None:
                    continue
                ix, iy = cell
                w_new = float(confs[idx])
                if w_new <= 0.0:
                    continue
                w_old = float(self.confidence_map[ix, iy])
                z_meas = float(pts[idx, 2])
                if w_old <= 1e-9:
                    self.height_map[ix, iy] = z_meas
                    self.confidence_map[ix, iy] = w_new
                else:
                    alpha = min(0.5, w_new / (w_old + w_new))
                    self.height_map[ix, iy] = (1.0 - alpha) * self.height_map[
                        ix, iy
                    ] + alpha * z_meas
                    self.confidence_map[ix, iy] = min(1.0, max(w_old, w_new))
            self._recompute_traversability()

        local_conf = self.local_confidence(radius_m=1.0)
        trav_frac = self.local_traversable_fraction(radius_m=1.0)
        return WorldMapSnapshot(
            step=self.step_count,
            world_pos=self.world_pos.copy(),
            yaw_rad=self.yaw_rad,
            effective_scale=eff_scale,
            spatial_phase=phase,
            ring_bank_len=len(self._ring_bank),
            memory_mb=self.memory_budget.total_memory_mb(self.step_count),
            local_confidence=local_conf,
            traversable_fraction=trav_frac,
        )

    def query_elevation(self, x: float, y: float) -> tuple[float, float, bool]:
        """Return `(height_m, confidence, traversable)` at world `(x, y)`."""
        cell = self._xy_to_grid(x, y)
        if cell is None:
            return 0.0, 0.0, False
        ix, iy = cell
        return (
            float(self.height_map[ix, iy]),
            float(self.confidence_map[ix, iy]),
            bool(self.traversable_map[ix, iy]),
        )

    def _local_window_slices(self, radius_m: float) -> tuple[slice, slice]:
        cell = self._xy_to_grid(float(self.world_pos[0]), float(self.world_pos[1]))
        if cell is None:
            return slice(0, 0), slice(0, 0)
        ix, iy = cell
        r = max(1, int(round(radius_m / self.cell_size_m)))
        return slice(max(0, ix - r), min(self.grid_n, ix + r + 1)), slice(
            max(0, iy - r), min(self.grid_n, iy + r + 1)
        )

    def local_confidence(self, radius_m: float = 1.0) -> float:
        sx, sy = self._local_window_slices(radius_m)
        patch = self.confidence_map[sx, sy]
        return 0.0 if patch.size == 0 else float(np.mean(patch))

    def local_traversable_fraction(self, radius_m: float = 1.0) -> float:
        sx, sy = self._local_window_slices(radius_m)
        patch = self.traversable_map[sx, sy]
        return 0.0 if patch.size == 0 else float(np.mean(patch))

    def safe_nav_velocity(
        self,
        v_cmd: float,
        w_cmd: float,
        *,
        v_max: float,
        w_max: float,
        radius_m: float = 1.0,
    ) -> tuple[float, float]:
        """Gate high-level `(v_cmd, w_cmd)` by local map confidence & traversability."""
        eff_conf = self.local_confidence(radius_m=radius_m) * self.local_traversable_fraction(
            radius_m=radius_m
        )
        return nav_velocity_envelope(
            v_cmd, w_cmd, v_max=v_max, w_max=w_max, map_confidence=eff_conf
        )
