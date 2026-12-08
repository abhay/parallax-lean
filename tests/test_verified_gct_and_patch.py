"""Contract tests for Verified-GCT JAX transformer and Robbyant/lingbot-map drop-in patch."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from benchmark_verified_gct import (
    benchmark_four_fix_ablation_matrix,
    benchmark_horizon_scaling_curve,
    benchmark_multilayer_causal_shift,
    benchmark_ringbank_loop_revisit,
    benchmark_training_stability,
)
from falsify_multilink import benchmark_multilink_ablation
from gct_verified_jax import (
    GCTModelConfig,
    init_gct_params,
    init_verified_kv_state,
    make_jit_verified_step,
)
from lingbot_verified_patch import (
    SpatialRingBankController,
    VerifiedLingBotConfig,
    apply_capped_special_eviction,
    compute_floored_scale,
)


def test_verified_gct_static_shape_and_spatial_dedup() -> None:
    cfg = GCTModelConfig(
        n_layers=2,
        n_heads=2,
        d_head=16,
        m_tokens=4,
        c_compact=2,
        n_anchor=2,
        k_window=3,
        compact_bank_cap=8,  # 4 spatial blocks
        spatial_grid_cell_m=0.5,
    )
    params = init_gct_params(cfg, seed=0)
    step_fn = make_jit_verified_step(cfg)
    state = init_verified_kv_state(cfg)
    initial_shapes = (state.anchor_k.shape, state.window_k.shape, state.compact_k.shape)

    frames = jax.random.normal(jax.random.PRNGKey(1), (12, cfg.m_tokens, cfg.d_model))

    # Visit 3 distinct cells -> compact_ptr advances to 3
    for i in range(3):
        pos = jnp.array([float(i) * 2.0, 0.0], dtype=jnp.float32)
        _, _, state, _ = step_fn(params, state, frames[i], pos)
    assert int(state.compact_ptr) == 3

    # Revisit cell (0, 0) -> refreshes in place without advancing compact_ptr
    _, _, state, _ = step_fn(params, state, frames[3], jnp.array([0.1, 0.1], dtype=jnp.float32))
    assert int(state.compact_ptr) == 3

    # Overflow capacity with novel cells -> shapes stay strictly constant
    for i in range(4, 12):
        pos = jnp.array([float(i) * 2.0, 1.0], dtype=jnp.float32)
        _, _, state, _ = step_fn(params, state, frames[i], pos)
        assert (state.anchor_k.shape, state.window_k.shape, state.compact_k.shape) == initial_shapes
    assert int(state.frame_idx) == 12


def test_multilayer_causal_shift_and_near_wall_training_stability() -> None:
    shift_rows = benchmark_multilayer_causal_shift(depths=(1, 4), k_window=6, m_tokens=4)
    for row in shift_rows:
        assert row["baseline_rel_hidden_shift"] > 0.10
        assert row["verified_rel_hidden_shift"] == 0.0
        assert row["verified_rel_pose_shift"] == 0.0

    stab = benchmark_training_stability(steps=20, lr=1e-3, near_wall_scale=0.05)
    assert stab["baseline"]["diverged"] is True
    assert stab["verified"]["diverged"] is False
    assert stab["verified"]["completed_steps"] == 20
    assert stab["verified"]["max_grad_norm"] < 20.0


def test_ringbank_loop_revisit_prefers_spatial_grid_rope() -> None:
    res = benchmark_ringbank_loop_revisit(temporal_gap=9000, seed=0)
    assert res["spatial_grid_rope"]["origin_share_of_compact_attn"] > 0.80
    assert res["temporal_rope"]["origin_share_of_compact_attn"] < 0.25


def test_lingbot_ring_bank_eviction_and_scale_floor_contracts() -> None:
    cfg = VerifiedLingBotConfig(compact_bank_cap_tokens=24, num_special_tokens=6, s_floor=1.0)
    assert cfg.max_special_frames == 4
    assert compute_floored_scale(0.05, cfg.s_floor) == 1.0
    assert compute_floored_scale(2.5, cfg.s_floor) == 2.5

    ctrl = SpatialRingBankController(max_frames=cfg.max_special_frames, cell_size_m=0.5)
    kv_cache: dict[str, object] = {}

    # Stream 40 frames across revisiting and novel cells -> strictly bounded by max_frames=4
    for t in range(40):
        pos = (float(t % 10) * 1.0, 0.0)
        new_k = np.full((1, 2, 1, 6, 8), float(t), dtype=np.float32)
        new_v = np.full((1, 2, 1, 6, 8), float(t), dtype=np.float32)
        k_sp, v_sp = apply_capped_special_eviction(
            kv_cache,
            global_idx=0,
            new_special_k=new_k,
            new_special_v=new_v,
            controller=ctrl,
            pos_xy=pos,
            cat_fn=lambda xs: np.concatenate(xs, axis=2),
        )
        assert k_sp.shape[2] <= cfg.max_special_frames
        assert v_sp.shape[2] <= cfg.max_special_frames

    # Revisit a currently resident cell -> action must be "refresh", never growing slot list
    resident_cell = ctrl.slot_cells[0]
    slot, action = ctrl.assign_slot((resident_cell[0] * 0.5 + 0.1, resident_cell[1] * 0.5 + 0.1))
    assert action == "refresh"
    assert slot == 0

    ctrl.reset()
    assert len(ctrl.slot_cells) == 0


def test_horizon_scaling_and_four_fix_ablation_contracts() -> None:
    curve = benchmark_horizon_scaling_curve(horizons=(32, 128), n_layers=2, m_tokens=8)
    assert curve[0]["verified_kv_tokens"] == curve[1]["verified_kv_tokens"]
    assert curve[1]["baseline_kv_tokens"] > curve[0]["baseline_kv_tokens"]

    ablation = {row["config"]: row for row in benchmark_four_fix_ablation_matrix(seed=0)}
    full = ablation["verified_gct_full"]
    assert full["train_diverged"] is False
    assert full["l4_causal_shift"] == 0.0
    assert full["loop9k_origin_share"] > 0.80
    assert ablation["no_ring_bank"]["kv_t512_kb"] > full["kv_t512_kb"]
    assert ablation["no_scale_floor"]["train_diverged"] is True
    assert ablation["no_causal_mask"]["l4_causal_shift"] > 0.10
    assert ablation["no_spatial_rope"]["loop9k_origin_share"] < 0.25


def test_multilink_biarticular_adaptive_kp_outperforms_rigid_pd() -> None:
    rows = {r["config"]: r for r in benchmark_multilink_ablation(n_rollouts=64)}
    rigid = rows["rigid_pd_fixed_kp"]
    bi_fixed = rows["biarticular_fixed_kp"]
    bi_adapt = rows["biarticular_adaptive_kp"]

    assert bi_adapt["mean_cot"] < bi_fixed["mean_cot"] < rigid["mean_cot"]
    assert bi_adapt["recovery_rate"] > rigid["recovery_rate"]
    assert bi_adapt["max_torque_ratio"] < rigid["max_torque_ratio"]
    assert bi_adapt["friction_violations"] < rigid["friction_violations"]
