import Axioms.Quadruped3D

namespace QuadrupedParkourCandidate

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 10
def compact_bank_cap : ℕ := 128
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Co-designed 12-DOF quadruped morphology
def m_trunk : ℝ := 8.8
def m_leg : ℝ := 0.92
def l_thigh : ℝ := 0.268
def l_shin : ℝ := 0.263
def half_length : ℝ := 0.276
def half_width : ℝ := 0.180
def z_stand : ℝ := 0.382

-- Passive joint compliance & damping
def k_abd_pas : ℝ := 1.5
def k_hip_pas : ℝ := 1.7
def k_knee_pas : ℝ := 1.9
def c_pas : ℝ := 0.09

-- Runtime GRF friction-cone allocator (`tau = -J^T F_proj`)
def use_grf_cone_proj : ℝ := 1.0
def grf_mu_est : ℝ := 0.46
def grf_kp_z : ℝ := 540.0
def grf_kd_z : ℝ := 40.0
def grf_k_roll : ℝ := 210.0
def grf_k_pitch : ℝ := 250.0
def grf_kx : ℝ := 140.0
def grf_ky : ℝ := 80.0
def grf_k_yaw : ℝ := 85.0
def stance_pd_scale : ℝ := 0.55
def grf_td_ramp : ℝ := 0.08
def grf_fn_ratio : ℝ := 0.78

-- Parkour discrete stepping-stone foothold targeting, gap bridging, and adaptive ice cone
def stone_margin : ℝ := 0.072
def gap_reach_gain : ℝ := 1.42
def mu_ice_floor : ℝ := 0.22
def slip_cone_decay : ℝ := 0.85
def ice_vel_scale : ℝ := 0.86

-- Swing & compliant stance joint PD gains
def kp_abd : ℝ := 60.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 76.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 82.0
def kd_knee : ℝ := 4.2

-- Active posture & yaw tracking
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10

-- Adaptive 3-axis perception-drift scheduling & 4-leg blackout damping
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2
def blackout_damp : ℝ := 8.0

-- Brisk stepping-stone trot gait
def v_target : ℝ := 1.20
def trot_freq : ℝ := 2.38
def duty_factor : ℝ := 0.57
def stride_amp : ℝ := 0.148
def swing_lift : ℝ := 0.090
def k_step_lift : ℝ := 1.35
def step_clear_margin : ℝ := 0.050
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

theorem stone_foothold_certified (x_foot x_est x_center half_stone eps_x : ℝ)
    (h_loc : |x_est - x_center| ≤ eps_x)
    (h_cmd : |x_foot - x_est| ≤ half_stone - eps_x - stone_margin) :
    |x_foot - x_center| ≤ half_stone - stone_margin ∧
      stone_margin ≤ half_stone - |x_foot - x_center| ∧
      0 < half_stone - |x_foot - x_center| :=
  foothold_inside_stone_safe x_foot x_est x_center half_stone eps_x stone_margin
    (by norm_num [stone_margin]) h_loc h_cmd

theorem gap_leap_certified (x_lo x_td x_gap_end z_foot h_next : ℝ)
    (h_span : x_gap_end + stone_margin ≤ x_lo + (x_td - x_lo))
    (h_z : h_next + step_clear_margin ≤ z_foot) :
    stone_margin ≤ x_td - x_gap_end ∧
      0 < x_td - x_gap_end ∧
      step_clear_margin ≤ z_foot - h_next ∧
      0 < z_foot - h_next :=
  gap_leap_clearance_safe x_lo x_td x_gap_end stone_margin z_foot h_next step_clear_margin
    (by norm_num [stone_margin]) (by norm_num [step_clear_margin]) h_span h_z

theorem adaptive_ice_cone_certified (fx fy fn mu_ice : ℝ)
    (h_ice : mu_ice_floor ≤ mu_ice)
    (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn mu_ice_floor
    |s * fx| + |s * fy| ≤ mu_ice * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (mu_ice * fn) ^ 2 :=
  adaptive_ice_friction_cone_safe fx fy fn mu_ice_floor mu_ice
    (by norm_num [mu_ice_floor]) h_ice h_fn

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

theorem stance_grf_pd_unsaturated (tau_ff tau_pd : ℝ)
    (hff : |tau_ff| ≤ 22.0) (hpd : |tau_pd| ≤ 25.0) :
    |tau_ff + stance_pd_scale * tau_pd| ≤ 36.0 :=
  compliant_grf_torque_unsaturated tau_ff tau_pd stance_pd_scale 22.0 25.0 36.0
    (by norm_num [stance_pd_scale]) hff hpd (by norm_num [stance_pd_scale])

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

end QuadrupedParkourCandidate
