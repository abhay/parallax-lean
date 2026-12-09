from __future__ import annotations

from pathlib import Path

from archive import compute_niche, format_niche_key
from falsify_quadruped3d_mujoco import (
    benchmark_quadruped3d_mujoco_ablation,
    simulate_quadruped3d_mujoco,
)
from lean_extract import reconcile_sim_config
from promote import strip_candidate_wrapper
from verify import compute_axiom_hashes

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mujoco_quadruped3d_verified_gct_beats_unpatched_and_trots_forward() -> None:
    rows = {r["config"]: r for r in benchmark_quadruped3d_mujoco_ablation(n_episodes=12)}
    rigid = rows["rigid_unpatched_quad_trot"]
    unpatched = rows["unpatched_gct_quad_trot"]
    verified = rows["verified_gct_quadruped3d_seed"]

    assert rigid["passed"] is False
    assert unpatched["passed"] is False
    assert verified["passed"] is True
    assert verified["survival_rate"] > rigid["survival_rate"]
    assert verified["mean_forward_x_m"] >= 2.00
    assert verified["mean_forward_x_m"] > unpatched["mean_forward_x_m"]
    assert verified["mean_eps_z_mm"] < unpatched["mean_eps_z_mm"]
    assert verified["median_peak_yaw_deg"] < rigid["median_peak_yaw_deg"]
    assert verified["total_toe_stubs"] < unpatched["total_toe_stubs"]
    assert verified["mean_cot"] < unpatched["mean_cot"]


def test_quadruped3d_lean_extraction_hash_promotion_and_niche_contracts() -> None:
    lean_fixture = """
    namespace Quadruped3DCandidate
    def k_window : ℕ := 8
    def compact_bank_cap : ℕ := 128
    def s_floor : ℝ := 1.0
    def use_spatial_rope : ℝ := 1.0
    def m_trunk : ℝ := 7.2
    def m_leg : ℝ := 1.2
    def half_length : ℝ := 0.22
    def half_width : ℝ := 0.14
    def z_stand : ℝ := 0.325
    def k_abd_pas : ℝ := 2.0
    def k_hip_pas : ℝ := 2.0
    def k_knee_pas : ℝ := 2.5
    def c_pas : ℝ := 0.30
    def kp_abd : ℝ := 85.0
    def kd_abd : ℝ := 4.0
    def kp_hip : ℝ := 100.0
    def kd_hip : ℝ := 4.5
    def kp_knee : ℝ := 105.0
    def kd_knee : ℝ := 4.5
    def kp_roll_z : ℝ := 0.24
    def kd_roll_z : ℝ := 0.036
    def kp_pitch_z : ℝ := 0.28
    def kd_pitch_z : ℝ := 0.040
    def kp_yaw : ℝ := 0.45
    def kd_yaw : ℝ := 0.08
    def tau_yaw_cap : ℝ := 12.0
    def adaptive_beta_roll : ℝ := 2.4
    def adaptive_beta_pitch : ℝ := 2.4
    def adaptive_beta_yaw : ℝ := 2.2
    def blackout_damp : ℝ := 4.5
    def v_target : ℝ := 0.88
    def trot_freq : ℝ := 2.25
    def duty_factor : ℝ := 0.54
    def stride_amp : ℝ := 0.110
    def swing_lift : ℝ := 0.055
    def k_step_lift : ℝ := 1.10
    def step_clear_margin : ℝ := 0.028
    def k_cp_sag : ℝ := 0.08
    def k_cp_lat : ℝ := 0.18
    def k_yaw_steer : ℝ := 0.24
    end Quadruped3DCandidate
    """
    cfg, mismatches = reconcile_sim_config(
        lean_fixture,
        {
            "s_floor": 0.15,
            "use_spatial_rope": 0.0,
            "tau_yaw_cap": 20.0,
            "step_clear_margin": 0.001,
        },
        track="quadruped3d",
    )
    assert cfg["s_floor"] == 1.0
    assert cfg["use_spatial_rope"] == 1.0
    assert cfg["tau_yaw_cap"] == 12.0
    assert cfg["step_clear_margin"] == 0.028
    assert any("s_floor" in m for m in mismatches)
    assert any("use_spatial_rope" in m for m in mismatches)
    assert any("tau_yaw_cap" in m for m in mismatches)
    assert any("step_clear_margin" in m for m in mismatches)

    res = simulate_quadruped3d_mujoco(cfg, n_episodes=12)
    assert res["passed"] is True
    assert res["mean_forward_x_m"] >= 2.00
    niche = format_niche_key(compute_niche(cfg, res, track="quadruped3d"), track="quadruped3d")
    assert niche.startswith("quadruped3d:")
    assert niche.endswith(":verified")

    axiom_hashes = compute_axiom_hashes(REPO_ROOT)
    assert "Axioms/Quadruped3D.lean" in axiom_hashes

    candidate_src = (REPO_ROOT / "Quadruped3DCandidate.lean").read_text(encoding="utf-8")
    stripped = strip_candidate_wrapper(candidate_src)
    assert "namespace Quadruped3DCandidate" not in stripped
