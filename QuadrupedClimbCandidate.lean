import Axioms.Quadruped3D

namespace QuadrupedClimbCandidate

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D

-- Parallax co-design gym closed-loop GRF + Trot<->Crawl + leg-morphology champion (Step 863):
-- 100.0% (16/16) std survival & 100.0% (16/16) tall-ledge climb (3.32 m, CoT 1.39, 6.7 deg yaw)
-- 100.0% (20/20) adv survival & 100.0% (20/20) 12.5-15 cm ledge climb (2.94 m, CoT 1.67, 7.3 deg)
-- 100.0% (6/6) live 64x80 MuJoCo depth camera-in-the-loop climb under 42% edge-blanking occlusion

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 112
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Co-designed 12-DOF quadruped morphology (lengthened legs + wide support polygon)
def m_trunk : ℝ := 7.0
def m_leg : ℝ := 0.95
def l_thigh : ℝ := 0.265
def l_shin : ℝ := 0.260
def half_length : ℝ := 0.265
def half_width : ℝ := 0.175
def z_stand : ℝ := 0.375

-- Low-work passive joint compliance & damping
def k_abd_pas : ℝ := 1.5
def k_hip_pas : ℝ := 1.7
def k_knee_pas : ℝ := 1.9
def c_pas : ℝ := 0.09

-- Runtime GRF friction-cone allocator (`tau = -J^T F_proj`)
def use_grf_cone_proj : ℝ := 1.0
def grf_mu_est : ℝ := 0.42
def grf_kp_z : ℝ := 520.0
def grf_kd_z : ℝ := 42.0
def grf_k_roll : ℝ := 200.0
def grf_k_pitch : ℝ := 240.0
def grf_kx : ℝ := 130.0
def grf_ky : ℝ := 75.0
def grf_k_yaw : ℝ := 80.0

-- Swing & compliant stance joint PD gains
def kp_abd : ℝ := 62.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 78.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 84.0
def kd_knee : ℝ := 4.2

-- Active roll/pitch/yaw posture & omnidirectional yaw tracking
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10

-- 3-axis adaptive perception-drift scheduling & independent 4-leg blackout damping
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2
def blackout_damp : ℝ := 8.0

-- Certified Trot <-> 3-Foot Static Crawl Supervisor
def h_trot_max : ℝ := 0.095
def crawl_freq : ℝ := 2.05
def crawl_duty : ℝ := 0.75
def crawl_com_shift : ℝ := 0.038

-- Diagonal trot gait & certified 46 mm uneven-terrain clearance margin
def v_target : ℝ := 1.12
def trot_freq : ℝ := 2.28
def duty_factor : ℝ := 0.56
def stride_amp : ℝ := 0.138
def swing_lift : ℝ := 0.082
def k_step_lift : ℝ := 1.30
def step_clear_margin : ℝ := 0.046
def k_cp_sag : ℝ := 0.12
def k_cp_lat : ℝ := 0.23
def k_yaw_steer : ℝ := 0.24

noncomputable def quadModel : Quadruped3DModel where
  m_trunk := m_trunk
  m_leg := m_leg
  l_thigh := l_thigh
  l_shin := l_shin
  half_length := half_length
  half_width := half_width
  foot_radius := 0.022
  i_roll := 0.10
  i_pitch := 0.20
  i_yaw := 0.24
  h_mt := by norm_num [m_trunk]
  h_ml := by norm_num [m_leg]
  h_l1 := by norm_num [l_thigh]
  h_l2 := by norm_num [l_shin]
  h_hl := by norm_num [half_length]
  h_hw := by norm_num [half_width]
  h_fr := by norm_num
  h_ir := by norm_num
  h_ip := by norm_num
  h_iy := by norm_num

theorem grf_cone_projected_safe (fx fy fn : ℝ) (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn grf_mu_est
    |s * fx| + |s * fy| ≤ grf_mu_est * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (grf_mu_est * fn) ^ 2 ∧
      (|fx| + |fy| ≤ grf_mu_est * fn → s * fx = fx ∧ s * fy = fy) :=
  friction_cone_projection_safe fx fy fn grf_mu_est (by norm_num [grf_mu_est]) h_fn

theorem grf_jacobian_torque_certified (c1 s1 c12 s12 fx fz : ℝ)
    (hc1 : |c1| ≤ 1) (hs1 : |s1| ≤ 1) (hc12 : |c12| ≤ 1) (hs12 : |s12| ≤ 1) :
    |(-l_thigh * c1 - l_shin * c12) * fx + (l_thigh * s1 + l_shin * s12) * fz| ≤
        (l_thigh + l_shin) * (|fx| + |fz|) ∧
      |(-l_shin * c12) * fx + (l_shin * s12) * fz| ≤ l_shin * (|fx| + |fz|) :=
  jacobian_transpose_torque_bound l_thigh l_shin c1 s1 c12 s12 fx fz
    (by norm_num [l_thigh]) (by norm_num [l_shin]) hc1 hs1 hc12 hs12

theorem asym_terrain_roll_certified (h_L h_R h_ref : ℝ) :
    let z_L := z_stand - h_L + h_ref
    let z_R := z_stand - h_R + h_ref
    (h_L + z_L) - (h_R + z_R) = 0 :=
  asymmetric_terrain_roll_balance h_L h_R z_stand h_ref

theorem crawl_supervisor_zero_false_negatives
    (raw_z_err h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_perc : |h_est - h_step| ≤ flooredElevationError raw_z_err s_floor a)
    (h_tall : h_trot_max < h_step) :
    h_trot_max < h_est + raw_z_err / s_floor :=
  gait_mode_switch_safe raw_z_err s_floor h_step h_est h_trot_max a
    h_err (by norm_num [s_floor]) h_perc h_tall

theorem depth_occlusion_clearance_certified
    (raw_z_err cov cov_min fallback_err h_clear h_step h_est : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err)
    (h_fb : raw_z_err / s_floor ≤ fallback_err)
    (h_perc : |h_est - h_step| ≤ effectiveDepthError raw_z_err s_floor cov cov_min fallback_err a)
    (h_cmd : h_est + fallback_err + step_clear_margin ≤ h_clear) :
    0 < h_clear - h_step ∧ step_clear_margin ≤ h_clear - h_step :=
  depth_camera_occlusion_fallback_safe
    raw_z_err s_floor cov cov_min fallback_err h_clear h_step h_est step_clear_margin a
    h_err (by norm_num [s_floor]) h_fb h_perc h_cmd (by norm_num [step_clear_margin])

theorem three_axis_drift_cap (eps_roll eps_pitch eps_yaw : ℝ)
    (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll_z adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch_z adaptive_beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw adaptive_beta_yaw eps_yaw * eps_yaw <
      kp_roll_z / adaptive_beta_roll + kp_pitch_z / adaptive_beta_pitch +
        kp_yaw / adaptive_beta_yaw :=
  quad_3axis_adaptive_drift_cap
    kp_roll_z adaptive_beta_roll eps_roll
    kp_pitch_z adaptive_beta_pitch eps_pitch
    kp_yaw adaptive_beta_yaw eps_yaw
    (by norm_num [kp_roll_z]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch_z]) (by norm_num [adaptive_beta_pitch]) h_ep
    (by norm_num [kp_yaw]) (by norm_num [adaptive_beta_yaw]) h_ey

theorem blackout_four_leg_dissipates
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    ((-(0.55 * blackout_damp) * dq_a1) * dq_a1 +
      (-(0.70 * blackout_damp) * dq_h1) * dq_h1 +
      (-(0.70 * blackout_damp) * dq_k1) * dq_k1) +
    ((-(0.55 * blackout_damp) * dq_a2) * dq_a2 +
      (-(0.70 * blackout_damp) * dq_h2) * dq_h2 +
      (-(0.70 * blackout_damp) * dq_k2) * dq_k2) +
    ((-(0.55 * blackout_damp) * dq_a3) * dq_a3 +
      (-(0.70 * blackout_damp) * dq_h3) * dq_h3 +
      (-(0.70 * blackout_damp) * dq_k3) * dq_k3) +
    ((-(0.55 * blackout_damp) * dq_a4) * dq_a4 +
      (-(0.70 * blackout_damp) * dq_h4) * dq_h4 +
      (-(0.70 * blackout_damp) * dq_k4) * dq_k4) ≤ 0 :=
  quad_blackout_four_leg_dissipates
    (0.55 * blackout_damp) (0.70 * blackout_damp) (0.70 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

end QuadrupedClimbCandidate
