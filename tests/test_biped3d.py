from __future__ import annotations

from pathlib import Path

from archive import compute_niche, format_niche_key
from falsify_biped3d_mujoco import benchmark_biped3d_mujoco_ablation, simulate_biped3d_mujoco
from lean_extract import reconcile_sim_config
from promote import strip_candidate_wrapper
from verify import compute_axiom_hashes

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mujoco_3d_biped_compliant_adaptive_beats_rigid_pd() -> None:
    rows = {r["config"]: r for r in benchmark_biped3d_mujoco_ablation(n_episodes=12)}
    rigid = rows["rigid_3d_pd_fixed"]
    compliant_fixed = rows["compliant_3d_fixed"]
    compliant_adapt = rows["compliant_3d_adaptive"]

    assert rigid["passed"] is False
    assert compliant_adapt["survival_rate"] > rigid["survival_rate"]
    assert compliant_adapt["mean_cot"] < compliant_fixed["mean_cot"] < rigid["mean_cot"]
    assert compliant_adapt["mean_slip_per_ep"] < rigid["mean_slip_per_ep"]
    assert compliant_adapt["median_peak_roll_deg"] < rigid["median_peak_roll_deg"]
    assert compliant_adapt["median_poincare_ratio"] < rigid["median_poincare_ratio"]


def test_biped3d_lean_extraction_hash_promotion_and_niche_contracts() -> None:
    lean_fixture = """
    namespace Biped3DCandidate
    def m_torso : ℝ := 2.6
    def m_leg : ℝ := 1.45
    def hip_half_width : ℝ := 0.165
    def foot_half_width : ℝ := 0.085
    def foot_half_length : ℝ := 0.16
    def k_hip_roll : ℝ := 100.0
    def k_hip_pitch : ℝ := 116.0
    def k_knee : ℝ := 66.0
    def k_bi : ℝ := 21.0
    def c_pas : ℝ := 15.5
    def ankle_pitch_stiff : ℝ := 110.0
    def ankle_pitch_damp : ℝ := 20.0
    def ankle_roll_stiff : ℝ := 75.0
    def ankle_roll_damp : ℝ := 18.0
    def kp_roll : ℝ := 36.0
    def kd_roll : ℝ := 4.8
    def kp_pitch : ℝ := 33.0
    def kd_pitch : ℝ := 4.2
    def kp_knee : ℝ := 22.0
    def kd_knee : ℝ := 2.9
    def adaptive_beta_roll : ℝ := 8.5
    def adaptive_beta_pitch : ℝ := 7.5
    def blackout_damp : ℝ := 18.0
    def gait_amp : ℝ := 0.066
    def gait_freq : ℝ := 1.08
    def roll_sway_amp : ℝ := 0.02
    def k_cp_sag : ℝ := 0.45
    def k_cp_lat : ℝ := 0.35
    def swing_knee_lift : ℝ := 0.07
    def pitch_blackout_gain : ℝ := 0.25
    def kp_ankle_pitch : ℝ := 25.0
    def kd_ankle_pitch : ℝ := 3.0
    def kp_ankle_roll : ℝ := 10.0
    def kd_ankle_roll : ℝ := 1.0
    def k_retract : ℝ := 0.6
    def ankle_deadband : ℝ := 0.18
    end Biped3DCandidate
    """
    cfg, mismatches = reconcile_sim_config(
        lean_fixture,
        {
            "kp_roll": 99.0,
            "hip_half_width": 0.05,
            "kp_ankle_pitch": 0.0,
            "ankle_deadband": 0.0,
        },
        track="biped3d",
    )
    assert cfg["kp_roll"] == 36.0
    assert cfg["hip_half_width"] == 0.165
    assert cfg["blackout_damp"] == 18.0
    assert cfg["kp_ankle_pitch"] == 25.0
    assert cfg["k_retract"] == 0.6
    assert cfg["ankle_deadband"] == 0.18
    assert any("kp_roll" in m for m in mismatches)
    assert any("hip_half_width" in m for m in mismatches)
    assert any("kp_ankle_pitch" in m for m in mismatches)
    assert any("ankle_deadband" in m for m in mismatches)

    res = simulate_biped3d_mujoco(cfg, n_episodes=12)
    assert res["passed"] is True
    assert res["survival_rate"] == 1.0
    niche = format_niche_key(compute_niche(cfg, res, track="biped3d"), track="biped3d")
    assert niche.startswith("biped3d:")
    assert niche.endswith(":adaptive")

    axiom_hashes = compute_axiom_hashes(REPO_ROOT)
    assert "Axioms/Biped3D.lean" in axiom_hashes

    candidate_src = (REPO_ROOT / "Biped3DCandidate.lean").read_text(encoding="utf-8")
    stripped = strip_candidate_wrapper(candidate_src)
    assert "namespace Biped3DCandidate" not in stripped
