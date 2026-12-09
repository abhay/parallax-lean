from __future__ import annotations

from pathlib import Path

from archive import compute_niche, format_niche_key
from falsify_coupled3d_mujoco import (
    benchmark_coupled3d_mujoco_ablation,
    simulate_coupled3d_mujoco,
)
from lean_extract import reconcile_sim_config
from promote import strip_candidate_wrapper
from verify import compute_axiom_hashes

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mujoco_coupled3d_verified_gct_beats_unpatched_and_walks_forward() -> None:
    rows = {r["config"]: r for r in benchmark_coupled3d_mujoco_ablation(n_episodes=12)}
    rigid = rows["rigid_unpatched_3d_walk"]
    unpatched = rows["unpatched_gct_compliant_walk"]
    verified = rows["verified_gct_coupled3d_seed"]

    assert rigid["passed"] is False
    assert unpatched["passed"] is False
    assert verified["passed"] is True
    assert verified["survival_rate"] > unpatched["survival_rate"]
    assert verified["mean_forward_x_m"] >= 1.50
    assert verified["mean_eps_z_mm"] < unpatched["mean_eps_z_mm"]
    assert verified["median_peak_yaw_deg"] < rigid["median_peak_yaw_deg"]
    assert verified["mean_cot"] < rigid["mean_cot"]


def test_coupled3d_lean_extraction_hash_promotion_and_niche_contracts() -> None:
    lean_fixture = """
    namespace Coupled3DCandidate
    def k_window : ℕ := 8
    def compact_bank_cap : ℕ := 128
    def s_floor : ℝ := 1.0
    def use_spatial_rope : ℝ := 1.0
    def m_torso : ℝ := 4.2
    def m_leg : ℝ := 1.7
    def hip_half_width : ℝ := 0.10
    def foot_half_width : ℝ := 0.056
    def foot_half_length : ℝ := 0.132
    def k_hip_yaw : ℝ := 0.0
    def k_hip_roll : ℝ := 2.0
    def k_hip_pitch : ℝ := 0.0
    def k_knee : ℝ := 2.0
    def k_bi : ℝ := 0.0
    def c_pas : ℝ := 0.2
    def ankle_pitch_stiff : ℝ := 14.0
    def ankle_pitch_damp : ℝ := 3.5
    def ankle_roll_stiff : ℝ := 50.0
    def ankle_roll_damp : ℝ := 8.0
    def kp_yaw : ℝ := 40.0
    def kd_yaw : ℝ := 5.5
    def tau_yaw_cap : ℝ := 12.0
    def yaw_sw_align : ℝ := 0.0
    def k_yaw_steer : ℝ := 0.0
    def kp_roll : ℝ := 88.0
    def kd_roll : ℝ := 9.0
    def kp_pitch : ℝ := 95.0
    def kd_pitch : ℝ := 10.0
    def kp_knee : ℝ := 85.0
    def kd_knee : ℝ := 7.0
    def kp_ankle_pitch : ℝ := 28.0
    def kd_ankle_pitch : ℝ := 3.0
    def kp_ankle_roll : ℝ := 24.0
    def kd_ankle_roll : ℝ := 3.0
    def ankle_deadband : ℝ := 0.0
    def adaptive_beta_roll : ℝ := 2.2
    def adaptive_beta_pitch : ℝ := 2.2
    def adaptive_beta_yaw : ℝ := 2.0
    def blackout_damp : ℝ := 6.5
    def pitch_blackout_gain : ℝ := 0.5
    def v_target : ℝ := 0.55
    def gait_amp : ℝ := 0.40
    def gait_freq : ℝ := 2.0
    def roll_sway_amp : ℝ := 0.032
    def pitch_lean_ref : ℝ := 0.075
    def ankle_pushoff : ℝ := 6.0
    def swing_knee_lift : ℝ := 0.50
    def k_step_lift : ℝ := 8.0
    def step_clear_margin : ℝ := 0.020
    def k_cp_sag : ℝ := 0.55
    def k_cp_lat : ℝ := 0.36
    def k_retract : ℝ := 0.0
    end Coupled3DCandidate
    """
    cfg, mismatches = reconcile_sim_config(
        lean_fixture,
        {
            "s_floor": 0.15,
            "use_spatial_rope": 0.0,
            "tau_yaw_cap": 18.0,
            "step_clear_margin": 0.001,
        },
        track="coupled3d",
    )
    assert cfg["s_floor"] == 1.0
    assert cfg["use_spatial_rope"] == 1.0
    assert cfg["tau_yaw_cap"] == 12.0
    assert cfg["step_clear_margin"] == 0.020
    assert any("s_floor" in m for m in mismatches)
    assert any("use_spatial_rope" in m for m in mismatches)
    assert any("tau_yaw_cap" in m for m in mismatches)
    assert any("step_clear_margin" in m for m in mismatches)

    res = simulate_coupled3d_mujoco(cfg, n_episodes=12)
    assert res["passed"] is True
    assert res["mean_forward_x_m"] >= 1.50
    niche = format_niche_key(compute_niche(cfg, res, track="coupled3d"), track="coupled3d")
    assert niche.startswith("coupled3d:")
    assert niche.endswith(":verified")

    axiom_hashes = compute_axiom_hashes(REPO_ROOT)
    assert "Axioms/Coupled3D.lean" in axiom_hashes

    candidate_src = (REPO_ROOT / "Coupled3DCandidate.lean").read_text(encoding="utf-8")
    stripped = strip_candidate_wrapper(candidate_src)
    assert "namespace Coupled3DCandidate" not in stripped
