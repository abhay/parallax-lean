"""Contract tests for EdgeMemoryBudget and StreamingWorldMapper."""

from __future__ import annotations

import numpy as np
import pytest

from streaming_world_mapper import EdgeMemoryBudget, StreamingWorldMapper, spatial_grid_phase


def test_edge_vram_budget_rejects_oversized_model_and_bounds_infinite_horizon() -> None:
    """Protects `edge_vram_budget_invariant`: 8 GB budget rejects 3.8 GB bloat, passes compact."""
    # Oversized 3.8 GB model alongside 3 depth streams + RL policy violates 8 GB budget.
    bloated = EdgeMemoryBudget(
        m_model_mb=3800.0,
        m_policy_mb=1800.0,
        m_sensors_mb=2400.0,
        bytes_per_kv_token=65_536.0,
        n_anchor=8,
        k_window=32,
        m_tokens=500,
        c_compact=6,
        compact_bank_cap=144,
        budget_mb=8192.0,
    )
    assert not bloated.fits_budget()
    with pytest.raises(MemoryError):
        StreamingWorldMapper(bloated)

    # Compact quantized Verified-GCT mapper fits cleanly inside 8 GB for all t -> inf.
    compact = EdgeMemoryBudget(
        m_model_mb=950.0,
        m_policy_mb=1400.0,
        m_sensors_mb=2100.0,
        bytes_per_kv_token=16_384.0,
        n_anchor=8,
        k_window=16,
        m_tokens=256,
        c_compact=6,
        compact_bank_cap=128,
        budget_mb=8192.0,
    )
    assert compact.fits_budget()
    assert compact.total_memory_mb(0) <= compact.peak_memory_mb() <= compact.budget_mb
    assert compact.total_memory_mb(10_000_000) == pytest.approx(compact.peak_memory_mb())


def test_spatial_phase_time_invariance_and_ring_bank_boundedness() -> None:
    """Protects `spatial_grid_360_rope_phase_bounded` and O(1) spatial-deduplicated ring bank."""
    budget = EdgeMemoryBudget(
        m_model_mb=800.0,
        m_policy_mb=1200.0,
        m_sensors_mb=1800.0,
        bytes_per_kv_token=8_192.0,
        n_anchor=4,
        k_window=8,
        m_tokens=128,
        c_compact=6,
        compact_bank_cap=8,
        budget_mb=8192.0,
    )
    mapper = StreamingWorldMapper(budget, s_floor=2.0, max_phase=64)

    # Extreme coordinates clamp cleanly inside [-max_phase, max_phase].
    extreme_phase = spatial_grid_phase((1e5, -1e5, 500.0), cell_size_m=0.5, max_phase=64)
    assert extreme_phase == (64, -64, 64)

    # Stream 40 frames across > cap cells, then revisit origin cell: bank never exceeds cap.
    first_snap = mapper.update(np.array([0.0, 0.0, 0.0]), 0.0, raw_scale=2.0)
    for _ in range(20):
        snap = mapper.update(np.array([1.2, 0.0, 0.0]), 0.05, raw_scale=2.0)
        assert snap.ring_bank_len <= budget.compact_bank_cap
        assert snap.memory_mb <= budget.budget_mb

    # Return to origin and verify spatial phase matches the initial visit identically.
    for _ in range(20):
        revisit_snap = mapper.update(np.array([-1.2, 0.0, 0.0]), -0.05, raw_scale=2.0)
    assert revisit_snap.spatial_phase == first_snap.spatial_phase
    assert revisit_snap.ring_bank_len <= budget.compact_bank_cap


def test_scale_floor_protection_traversability_and_nav_velocity_gating() -> None:
    """Protects metric scale floor under near-wall collapse, 2.5D cliff checks, and nav gating."""
    budget = EdgeMemoryBudget(
        m_model_mb=800.0,
        m_policy_mb=1200.0,
        m_sensors_mb=1800.0,
        bytes_per_kv_token=8_192.0,
        n_anchor=4,
        k_window=8,
        m_tokens=128,
        c_compact=6,
        compact_bank_cap=16,
        budget_mb=8192.0,
    )
    mapper = StreamingWorldMapper(
        budget, s_floor=2.0, cell_size_m=0.20, max_traversable_step_m=0.15
    )

    # Zero confidence initially -> safe_nav_velocity must command full stop.
    assert mapper.safe_nav_velocity(1.0, 0.5, v_max=1.0, w_max=0.8) == (0.0, 0.0)

    # Near-wall degenerate raw_scale = 1e-4 must clamp to s_floor = 2.0 (no pose explosion).
    pts_flat = np.array(
        [[x, y, 0.0] for x in np.linspace(-0.6, 0.6, 7) for y in np.linspace(-0.6, 0.6, 7)]
    )
    pts_cliff = np.array([[0.40, 0.0, 0.45]])  # 45 cm vertical wall > 15 cm max_traversable_step_m
    snap = mapper.update(
        np.array([0.2, 0.0, 0.0]),
        0.0,
        raw_scale=1e-4,
        world_points_xyz=np.vstack([pts_flat, pts_cliff]),
    )
    assert snap.effective_scale == pytest.approx(2.0)
    assert snap.world_pos[0] == pytest.approx(0.1)

    z_wall, conf_wall, trav_wall = mapper.query_elevation(0.40, 0.0)
    assert z_wall > 0.20
    assert conf_wall > 0.0
    assert not trav_wall

    v_safe, w_safe = mapper.safe_nav_velocity(1.0, 0.8, v_max=1.0, w_max=0.8)
    assert 0.0 < v_safe <= 1.0
    assert 0.0 < w_safe <= 0.8
