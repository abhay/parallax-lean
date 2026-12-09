from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from archive import compute_niche, format_niche_key
from falsify_quadruped_climb_mujoco import (
    MODEL_XML,
    benchmark_quadruped_climb_ablation,
    evaluate_quadruped_climb_mujoco,
    simulate_quadruped_climb_mujoco,
)
from lean_extract import reconcile_sim_config
from promote import strip_candidate_wrapper
from quad_depth_perception import depth_buffer_to_world_points
from verify import compute_axiom_hashes

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mujoco_quadruped_climb_grf_crawl_beats_fixed_trot_and_climbs_ledge() -> None:
    rows = {r["config"]: r for r in benchmark_quadruped_climb_ablation(n_episodes=10)}
    rigid = rows["rigid_fixed_trot_baseline"]
    unpatched = rows["unpatched_gct_no_crawl"]
    verified = rows["verified_grf_crawl_seed"]

    assert rigid["passed"] is False
    assert unpatched["passed"] is False
    assert verified["passed"] is True
    assert verified["survival_rate"] > rigid["survival_rate"]
    assert verified["ledge_climb_rate"] > unpatched["ledge_climb_rate"]
    assert verified["mean_forward_x_m"] >= 2.20
    assert verified["mean_slip_per_ep"] < rigid["mean_slip_per_ep"]
    assert verified["total_toe_stubs"] < unpatched["total_toe_stubs"]
    assert verified["mean_crawl_frac"] > 0.05


def test_quadruped_climb_extraction_niche_depth_backprojection_and_promotion() -> None:
    lean_fixture = """
    namespace QuadrupedClimbCandidate
    def k_window : ℕ := 8
    def compact_bank_cap : ℕ := 96
    def s_floor : ℝ := 2.0
    def use_spatial_rope : ℝ := 1.0
    def m_trunk : ℝ := 7.0
    def m_leg : ℝ := 1.05
    def l_thigh : ℝ := 0.245
    def l_shin : ℝ := 0.240
    def half_length : ℝ := 0.245
    def half_width : ℝ := 0.160
    def z_stand : ℝ := 0.355
    def k_abd_pas : ℝ := 1.2
    def k_hip_pas : ℝ := 1.4
    def k_knee_pas : ℝ := 1.6
    def c_pas : ℝ := 0.12
    def use_grf_cone_proj : ℝ := 1.0
    def grf_mu_est : ℝ := 0.42
    def grf_kp_z : ℝ := 440.0
    def grf_kd_z : ℝ := 36.0
    def grf_k_roll : ℝ := 150.0
    def grf_k_pitch : ℝ := 185.0
    def grf_kx : ℝ := 105.0
    def grf_ky : ℝ := 55.0
    def grf_k_yaw : ℝ := 56.0
    def stance_pd_scale : ℝ := 0.58
    def grf_td_ramp : ℝ := 0.06
    def climb_lift_delay : ℝ := 0.18
    def k_climb_pitch : ℝ := 0.45
    def edge_avoid_margin : ℝ := 0.032
    def grf_fn_ratio : ℝ := 0.68
    def kp_abd : ℝ := 60.0
    def kd_abd : ℝ := 3.4
    def kp_hip : ℝ := 70.0
    def kd_hip : ℝ := 3.8
    def kp_knee : ℝ := 74.0
    def kd_knee : ℝ := 4.0
    def kp_roll_z : ℝ := 0.26
    def kd_roll_z : ℝ := 0.042
    def kp_pitch_z : ℝ := 0.28
    def kd_pitch_z : ℝ := 0.044
    def kp_yaw : ℝ := 0.58
    def kd_yaw : ℝ := 0.095
    def adaptive_beta_roll : ℝ := 3.4
    def adaptive_beta_pitch : ℝ := 3.4
    def adaptive_beta_yaw : ℝ := 3.8
    def blackout_damp : ℝ := 6.5
    def h_trot_max : ℝ := 0.078
    def crawl_freq : ℝ := 1.85
    def crawl_duty : ℝ := 0.76
    def crawl_com_shift : ℝ := 0.032
    def v_target : ℝ := 0.98
    def trot_freq : ℝ := 2.20
    def duty_factor : ℝ := 0.56
    def stride_amp : ℝ := 0.125
    def swing_lift : ℝ := 0.072
    def k_step_lift : ℝ := 1.12
    def step_clear_margin : ℝ := 0.036
    def k_cp_sag : ℝ := 0.11
    def k_cp_lat : ℝ := 0.20
    def k_yaw_steer : ℝ := 0.28
    end QuadrupedClimbCandidate
    """
    cfg, mismatches = reconcile_sim_config(
        lean_fixture,
        {
            "use_grf_cone_proj": 0.0,
            "grf_mu_est": 0.85,
            "l_thigh": 0.20,
            "h_trot_max": 0.40,
            "stance_pd_scale": 0.80,
            "climb_lift_delay": 0.0,
            "k_climb_pitch": 0.0,
            "edge_avoid_margin": 0.0,
            "grf_fn_ratio": 0.92,
        },
        track="quadruped_climb",
    )
    assert cfg["use_grf_cone_proj"] == 1.0
    assert cfg["grf_mu_est"] == 0.42
    assert cfg["l_thigh"] == 0.245
    assert cfg["h_trot_max"] == 0.078
    assert cfg["stance_pd_scale"] == 0.58
    assert cfg["climb_lift_delay"] == 0.18
    assert cfg["k_climb_pitch"] == 0.45
    assert cfg["edge_avoid_margin"] == 0.032
    assert cfg["grf_fn_ratio"] == 0.68
    assert any("use_grf_cone_proj" in m for m in mismatches)
    assert any("grf_mu_est" in m for m in mismatches)
    assert any("l_thigh" in m for m in mismatches)
    assert any("h_trot_max" in m for m in mismatches)
    assert any("stance_pd_scale" in m for m in mismatches)
    assert any("climb_lift_delay" in m for m in mismatches)
    assert any("k_climb_pitch" in m for m in mismatches)
    assert any("edge_avoid_margin" in m for m in mismatches)
    assert any("grf_fn_ratio" in m for m in mismatches)

    res = simulate_quadruped_climb_mujoco(cfg, n_episodes=10)
    assert res["passed"] is True
    two_step = evaluate_quadruped_climb_mujoco(
        cfg,
        n_episodes=4,
        seed=42,
        duration_s=7.2,
        ledge_height_range=(0.21, 0.24),
        two_step_course=True,
    )
    assert two_step["survival_rate"] >= 0.75
    assert two_step["ledge_climb_rate"] >= 0.75
    niche = format_niche_key(
        compute_niche(cfg, res, track="quadruped_climb"), track="quadruped_climb"
    )
    assert niche.startswith("quadruped_climb:")
    assert niche.endswith(":grf_crawl")

    # Verify synthetic nose_depth_cam pinhole back-projection geometry & occlusion mask coverage
    model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    data = mujoco.MjData(model)
    data.qpos[2] = 0.36
    data.qpos[3] = 1.0
    mujoco.mj_forward(model, data)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "nose_depth_cam")
    depth = np.full((64, 80), 1.0, dtype=np.float32)
    mask = np.ones((64, 80), dtype=bool)
    mask[:, 40:] = False
    pts, cov = depth_buffer_to_world_points(model, data, depth, cam_id, mask=mask, stride=2)
    assert 0.45 <= cov <= 0.55
    assert pts.shape[1] == 3
    # Center optical ray points forward (+X) and downward (-Z) from trunk camera
    assert float(np.mean(pts[:, 0])) > float(data.cam_xpos[cam_id, 0]) + 0.5

    axiom_hashes = compute_axiom_hashes(REPO_ROOT)
    assert "Axioms/Quadruped3D.lean" in axiom_hashes

    candidate_src = (REPO_ROOT / "QuadrupedClimbCandidate.lean").read_text(encoding="utf-8")
    stripped = strip_candidate_wrapper(candidate_src)
    assert "namespace QuadrupedClimbCandidate" not in stripped
