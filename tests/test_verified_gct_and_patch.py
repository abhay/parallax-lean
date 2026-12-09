"""Contract tests for Verified-GCT JAX transformer and Robbyant/lingbot-map drop-in patch."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from archive import compute_niche, format_niche_key
from benchmark_verified_gct import (
    benchmark_four_fix_ablation_matrix,
    benchmark_horizon_scaling_curve,
    benchmark_multilayer_causal_shift,
    benchmark_ringbank_loop_revisit,
    benchmark_training_stability,
)
from falsify_biped_mujoco import benchmark_biped_mujoco_ablation, simulate_biped_mujoco
from falsify_multilink import benchmark_multilink_ablation, simulate_multilink_rollouts
from gct_verified_jax import (
    GCTModelConfig,
    init_gct_params,
    init_verified_kv_state,
    make_jit_verified_step,
)
from lean_extract import reconcile_sim_config
from lingbot_verified_patch import (
    SpatialRingBankController,
    VerifiedLingBotConfig,
    apply_capped_special_eviction,
    compute_floored_scale,
)
from scripts.eval_tum_rgbd import umeyama_ate_rmse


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


def test_multilink_track_extraction_niche_and_gate_contracts() -> None:
    lean_src = """
    def m1 : ℝ := 2.2
    def m2 : ℝ := 0.4
    def l1 : ℝ := 0.65
    def l2 : ℝ := 0.30
    def i1 : ℝ := 0.22
    def i2 : ℝ := 0.04
    def k_hip : ℝ := 11.0
    def k_knee : ℝ := 5.0
    def k_bi : ℝ := 1.5
    def k_cubic : ℝ := 0.5
    def c_hip : ℝ := 2.0
    def c_knee : ℝ := 0.9
    def kp1 : ℝ := 8.0
    def kp2 : ℝ := 6.0
    def kd1 : ℝ := 1.8
    def kd2 : ℝ := 1.0
    def adaptive_beta : ℝ := 6.0
    def tau_max : ℝ := 20.0
    def omega_max : ℝ := 12.0
    """
    cfg, mismatches = reconcile_sim_config(lean_src, {"kp1": 99.0}, track="multilink")
    assert cfg["kp1"] == 8.0
    assert any("kp1" in m for m in mismatches)

    baseline = simulate_multilink_rollouts({}, n_rollouts=64)
    assert baseline["passed"] is False

    res = simulate_multilink_rollouts(cfg, n_rollouts=64)
    assert res["passed"] is True
    assert res["friction_violations"] == 0
    assert res["recovery_rate"] >= 0.98
    niche = format_niche_key(compute_niche(cfg, res, track="multilink"), track="multilink")
    assert niche == "multilink:ultra:high:adaptive"


def test_mujoco_3link_biped_biarticular_adaptive_beats_rigid_pd() -> None:
    rows = {r["config"]: r for r in benchmark_biped_mujoco_ablation(n_episodes=12)}
    rigid = rows["rigid_pd_fixed_kp"]
    bi_fixed = rows["biarticular_fixed_kp"]
    bi_adapt = rows["biarticular_adaptive_kp"]

    assert bi_adapt["mean_cot"] < bi_fixed["mean_cot"] < rigid["mean_cot"]
    assert bi_adapt["survival_rate"] >= rigid["survival_rate"]
    assert bi_adapt["median_poincare_ratio"] < rigid["median_poincare_ratio"]


def test_biped_track_extraction_niche_and_gate_contracts() -> None:
    lean_src = """
    def m_stance : ℝ := 1.75
    def m_swing : ℝ := 1.75
    def m_torso : ℝ := 3.2
    def k_hip : ℝ := 125.0
    def k_knee : ℝ := 75.0
    def k_bi : ℝ := 18.0
    def c_pas : ℝ := 11.0
    def ankle_stiff : ℝ := 75.0
    def ankle_damp : ℝ := 12.0
    def kp_hip : ℝ := 30.0
    def kp_knee : ℝ := 20.0
    def kd_hip : ℝ := 3.0
    def kd_knee : ℝ := 2.0
    def adaptive_beta : ℝ := 8.0
    def gait_amp : ℝ := 0.08
    def gait_freq : ℝ := 1.2
    """
    cfg, mismatches = reconcile_sim_config(lean_src, {"kp_hip": 99.0}, track="biped")
    assert cfg["kp_hip"] == 30.0
    assert any("kp_hip" in m for m in mismatches)

    baseline = simulate_biped_mujoco({}, n_episodes=12)
    assert baseline["passed"] is False

    res = simulate_biped_mujoco(cfg, n_episodes=12)
    assert res["passed"] is True
    assert res["survival_rate"] >= 0.85
    niche = format_niche_key(compute_niche(cfg, res, track="biped"), track="biped")
    assert niche.startswith("biped:ultra:")
    assert niche.endswith(":adaptive")


def test_umeyama_sim3_recovers_zero_ate_under_similarity_transform() -> None:
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(50, 3))
    theta = 0.7
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    pred = (2.5 * (rot @ gt.T)).T + np.array([1.2, -3.4, 0.8])
    assert umeyama_ate_rmse(pred, gt) < 1e-10


def test_se3_relative_lora_loss_is_gauge_invariant_and_penalizes_rot_and_trans() -> None:
    torch = pytest.importorskip("torch")
    from scripts.finetune_lingbot_lora import compute_se3_relative_loss_torch

    # Build a smooth 6-frame ground-truth camera trajectory c2w (6, 4, 4)
    w = 6
    gt_c2w = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(w, 1, 1)
    for k in range(w):
        ang = 0.12 * k
        c, s = np.cos(ang), np.sin(ang)
        gt_c2w[k, :3, :3] = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        gt_c2w[k, :3, 3] = torch.tensor([0.15 * k, 0.03 * k, 0.25 * k])

    # Apply arbitrary world SE(3) + 2.0x scale to predicted c2w, then invert to w2c
    psi = 0.9
    r_world = torch.tensor(
        [[np.cos(psi), -np.sin(psi), 0.0], [np.sin(psi), np.cos(psi), 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    t_world = torch.tensor([3.2, -1.7, 0.9], dtype=torch.float32)
    pred_w2c = torch.zeros((w, 3, 4), dtype=torch.float32)
    for k in range(w):
        r_p = r_world @ gt_c2w[k, :3, :3]
        p_p = 2.0 * (r_world @ gt_c2w[k, :3, 3]) + t_world
        pred_w2c[k, :3, :3] = r_p.T
        pred_w2c[k, :3, 3] = -(r_p.T @ p_p)

    loss_exact, stats = compute_se3_relative_loss_torch(pred_w2c, gt_c2w)
    assert float(loss_exact.item()) < 1e-10
    assert abs(stats["s_align"] - 0.5) < 1e-4

    # Perturbing rotation alone must strictly increase loss with non-zero gradient
    pred_rot_err = pred_w2c.clone().requires_grad_(True)
    noise = torch.zeros_like(pred_rot_err)
    noise[2:, 0, 1] = 0.25
    loss_rot, stats_rot = compute_se3_relative_loss_torch(pred_rot_err + noise, gt_c2w)
    assert stats_rot["loss_rot"] > 0.01
    loss_rot.backward()
    assert pred_rot_err.grad is not None and float(pred_rot_err.grad.abs().sum().item()) > 0.0
