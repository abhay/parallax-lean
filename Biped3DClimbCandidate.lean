import Axioms.VerifiedShield

namespace Biped3DClimbCandidate

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D
open VerifiedShield

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 128
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Co-designed 12-DOF 3D biped morphology
def m_torso : ℝ := 4.0
def m_leg : ℝ := 1.45
def l_leg : ℝ := 0.89
def l_torso : ℝ := 0.36
def hip_half_width : ℝ := 0.178
def foot_half_width : ℝ := 0.092
def foot_half_length : ℝ := 0.178

-- Compliant stride tendons & 2-axis ankles
def k_hip_yaw : ℝ := 0.8
def k_hip_roll : ℝ := 1.8
def k_hip_pitch : ℝ := 1.0
def k_knee : ℝ := 1.8
def k_bi : ℝ := 0.0
def c_pas : ℝ := 0.06
def ankle_pitch_stiff : ℝ := 15.0
def ankle_pitch_damp : ℝ := 3.8
def ankle_roll_stiff : ℝ := 26.0
def ankle_roll_damp : ℝ := 6.0

-- 12-DOF walking PD & cone-capped yaw stabilization
def kp_yaw : ℝ := 62.0
def kd_yaw : ℝ := 7.4
def tau_yaw_cap : ℝ := 14.0
def yaw_sw_align : ℝ := 0.0
def k_yaw_steer : ℝ := 0.0
def kp_roll : ℝ := 78.0
def kd_roll : ℝ := 7.4
def kp_pitch : ℝ := 80.0
def kd_pitch : ℝ := 7.8
def kp_knee : ℝ := 64.0
def kd_knee : ℝ := 4.8
def kp_ankle_pitch : ℝ := 24.0
def kd_ankle_pitch : ℝ := 3.0
def kp_ankle_roll : ℝ := 20.0
def kd_ankle_roll : ℝ := 2.8
def ankle_deadband : ℝ := 0.04

-- Adaptive 3-axis perception-drift scheduling & blackout damping
def adaptive_beta_roll : ℝ := 3.0
def adaptive_beta_pitch : ℝ := 3.0
def adaptive_beta_yaw : ℝ := 3.5
def blackout_damp : ℝ := 18.0
def pitch_blackout_gain : ℝ := 0.30

-- Stair climbing, tread-edge avoidance, icy ZMP cone, & Lean runtime safety shield
def climb_lift_delay : ℝ := 0.16
def k_climb_pitch : ℝ := 1.65
def edge_avoid_margin : ℝ := 0.040
def mu_ice_floor : ℝ := 0.28
def slip_cone_decay : ℝ := 0.85
def ice_vel_scale : ℝ := 0.75
def zmp_margin : ℝ := 0.036
def shield_enabled : ℝ := 1.0
def neural_policy_gain : ℝ := 0.63
def tau_max_shield : ℝ := 44.0
def tau_res_cap : ℝ := 2.0
def dtau_rate_cap : ℝ := 34.0
def cbf_tilt_max : ℝ := 0.44
def cbf_gamma_dt : ℝ := 0.30
def cbf_corr_gain : ℝ := 120.0
def cov_min_gate : ℝ := 0.20

-- Stair-climbing gait
def v_target : ℝ := 0.70
def gait_amp : ℝ := 0.42
def gait_freq : ℝ := 1.96
def roll_sway_amp : ℝ := 0.010
def pitch_lean_ref : ℝ := 0.089
def ankle_pushoff : ℝ := 9.5
def swing_knee_lift : ℝ := 0.58
def k_step_lift : ℝ := 10.0
def step_clear_margin : ℝ := 0.058
def k_cp_sag : ℝ := 0.40
def k_cp_lat : ℝ := 0.24
def k_retract : ℝ := 0.015

noncomputable def bipedModel : Biped3DModel where
  m_torso := m_torso
  m_leg := m_leg
  l_leg := l_leg
  l_torso := l_torso
  hip_half_width := hip_half_width
  foot_half_width := foot_half_width
  foot_half_length := foot_half_length
  i_roll := 0.24
  i_pitch := 0.23
  i_yaw := 0.16
  h_mt := by norm_num [m_torso]
  h_ml := by norm_num [m_leg]
  h_ll := by norm_num [l_leg]
  h_lt := by norm_num [l_torso]
  h_hw := by norm_num [hip_half_width]
  h_fw := by norm_num [foot_half_width]
  h_fl := by norm_num [foot_half_length]
  h_ir := by norm_num
  h_ip := by norm_num
  h_iy := by norm_num

theorem stair_edge_overhang_certified (x_foot x_est x_center half_tread eps_x : ℝ)
    (h_loc : |x_est - x_center| ≤ eps_x)
    (h_cmd : |x_foot - x_est| ≤ half_tread - bipedModel.foot_half_length - eps_x - edge_avoid_margin) :
    |x_foot - x_center| + bipedModel.foot_half_length ≤ half_tread - edge_avoid_margin ∧
      edge_avoid_margin ≤ half_tread - (|x_foot - x_center| + bipedModel.foot_half_length) ∧
      0 < half_tread - (|x_foot - x_center| + bipedModel.foot_half_length) :=
  biped_stair_edge_margin_safe bipedModel x_foot x_est x_center half_tread eps_x edge_avoid_margin
    (by norm_num [edge_avoid_margin]) h_loc h_cmd

theorem stair_lift_first_clearance_certified (h_apex h_riser h_est eps_z : ℝ)
    (h_perc : |h_est - h_riser| ≤ eps_z)
    (h_cmd : h_est + eps_z + step_clear_margin ≤ h_apex) :
    step_clear_margin ≤ h_apex - h_riser ∧ 0 < h_apex - h_riser :=
  biped_lift_first_stair_clearance h_apex h_riser h_est eps_z step_clear_margin
    (by norm_num [step_clear_margin]) h_perc h_cmd

theorem icy_stair_ankle_zmp_cone_certified
    (tau_ankle fx fy f_z mu_ice : ℝ)
    (h_fz : 0 < f_z)
    (h_ice : mu_ice_floor ≤ mu_ice)
    (h_tau : |tau_ankle| ≤ f_z * (bipedModel.foot_half_length - zmp_margin))
    (h_l1 : |fx| + |fy| ≤ mu_ice_floor * f_z) :
    |tau_ankle / f_z| + zmp_margin ≤ bipedModel.foot_half_length ∧
      fx ^ 2 + fy ^ 2 ≤ (mu_ice * f_z) ^ 2 :=
  biped_adaptive_ice_ankle_zmp_safe bipedModel tau_ankle fx fy f_z mu_ice_floor mu_ice zmp_margin
    h_fz (by norm_num [mu_ice_floor]) h_ice h_tau h_l1

theorem neural_residual_box_minimal (u_nn : ℝ) :
    |clip u_nn (-tau_res_cap) tau_res_cap| ≤ tau_res_cap ∧
      (|u_nn| ≤ tau_res_cap → clip u_nn (-tau_res_cap) tau_res_cap = u_nn) ∧
      (∀ v : ℝ, |v| ≤ tau_res_cap →
        |clip u_nn (-tau_res_cap) tau_res_cap - u_nn| ≤ |v - u_nn|) :=
  shield_minimal_intervention_box u_nn tau_res_cap (by norm_num [tau_res_cap])

theorem actuator_rate_sat_certified (tau_prev tau_nn : ℝ)
    (h_prev : |tau_prev| ≤ tau_max_shield) :
    |rateSatShield tau_prev tau_nn dtau_rate_cap tau_max_shield| ≤ tau_max_shield ∧
      |rateSatShield tau_prev tau_nn dtau_rate_cap tau_max_shield - tau_prev| ≤ dtau_rate_cap :=
  shield_rate_and_saturation_safe tau_prev tau_nn dtau_rate_cap tau_max_shield
    (by norm_num [dtau_rate_cap]) (by norm_num [tau_max_shield]) h_prev

theorem cbf_tilt_barrier_certified (theta theta_nn : ℝ)
    (h_cur : |theta| ≤ cbf_tilt_max) :
    let lo := (1 - cbf_gamma_dt) * theta - cbf_gamma_dt * cbf_tilt_max
    let hi := (1 - cbf_gamma_dt) * theta + cbf_gamma_dt * cbf_tilt_max
    let theta_safe := clip theta_nn lo hi
    |theta_safe| ≤ cbf_tilt_max ∧
      cbf_tilt_max - theta_safe ≥ (1 - cbf_gamma_dt) * (cbf_tilt_max - theta) ∧
      cbf_tilt_max + theta_safe ≥ (1 - cbf_gamma_dt) * (cbf_tilt_max + theta) ∧
      (lo ≤ theta_nn → theta_nn ≤ hi → theta_safe = theta_nn) :=
  shield_cbf_tilt_invariance theta theta_nn cbf_tilt_max cbf_gamma_dt
    (by norm_num [cbf_tilt_max]) (by norm_num [cbf_gamma_dt]) (by norm_num [cbf_gamma_dt]) h_cur

theorem blackout_biped_isolation_certified
    (tl_hy tl_hr tl_hp tl_k tl_ap tl_ar tr_hy tr_hr tr_hp tr_k tr_ap tr_ar : ℝ)
    (dql_hy dql_hr dql_hp dql_k dql_ap dql_ar dqr_hy dqr_hr dqr_hp dqr_k dqr_ap dqr_ar : ℝ) :
    (gatedNeuralTorque 0 (0.35 * blackout_damp) tl_hy dql_hy * dql_hy +
      gatedNeuralTorque 0 (0.35 * blackout_damp) tl_hr dql_hr * dql_hr +
      gatedNeuralTorque 0 (0.45 * blackout_damp) tl_hp dql_hp * dql_hp +
      gatedNeuralTorque 0 (0.35 * blackout_damp) tl_k dql_k * dql_k +
      gatedNeuralTorque 0 (0.20 * blackout_damp) tl_ap dql_ap * dql_ap +
      gatedNeuralTorque 0 (0.20 * blackout_damp) tl_ar dql_ar * dql_ar) +
    (gatedNeuralTorque 0 (0.35 * blackout_damp) tr_hy dqr_hy * dqr_hy +
      gatedNeuralTorque 0 (0.35 * blackout_damp) tr_hr dqr_hr * dqr_hr +
      gatedNeuralTorque 0 (0.45 * blackout_damp) tr_hp dqr_hp * dqr_hp +
      gatedNeuralTorque 0 (0.35 * blackout_damp) tr_k dqr_k * dqr_k +
      gatedNeuralTorque 0 (0.20 * blackout_damp) tr_ap dqr_ap * dqr_ap +
      gatedNeuralTorque 0 (0.20 * blackout_damp) tr_ar dqr_ar * dqr_ar) ≤ 0 :=
  shield_biped_blackout_isolation_dissipates
    (0.35 * blackout_damp) (0.35 * blackout_damp) (0.45 * blackout_damp)
    (0.35 * blackout_damp) (0.20 * blackout_damp) (0.20 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    tl_hy tl_hr tl_hp tl_k tl_ap tl_ar tr_hy tr_hr tr_hp tr_k tr_ap tr_ar
    dql_hy dql_hr dql_hp dql_k dql_ap dql_ar dqr_hy dqr_hr dqr_hp dqr_k dqr_ap dqr_ar

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

end Biped3DClimbCandidate
