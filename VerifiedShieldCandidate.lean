import Axioms.VerifiedShield

namespace VerifiedShieldCandidate

open Biped3D
open Coupled3D
open GCTRobotics
open Quadruped3D
open VerifiedShield

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 10
def compact_bank_cap : ℕ := 128
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- Agile 12-DOF quadruped morphology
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

-- Nominal GRF friction-cone allocator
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

-- Co-designed Neural Policy + Lean-Certified Runtime Safety Shield (Step 1017)
def shield_enabled : ℝ := 1.0
def neural_policy_gain : ℝ := 0.75
def tau_max_shield : ℝ := 35.0
def tau_res_cap : ℝ := 2.8
def dtau_rate_cap : ℝ := 28.0
def grf_trust_radius : ℝ := 10.0
def foothold_trust_radius : ℝ := 0.018
def stone_margin : ℝ := 0.072
def gap_reach_gain : ℝ := 1.42
def mu_ice_floor : ℝ := 0.22
def slip_cone_decay : ℝ := 0.77
def ice_vel_scale : ℝ := 0.86
def cbf_tilt_max : ℝ := 0.44
def cbf_gamma_dt : ℝ := 0.28
def cbf_corr_gain : ℝ := 160.0
def cov_min_gate : ℝ := 0.32
def blackout_damp : ℝ := 9.0

-- Swing & stance joint PD gains
def kp_abd : ℝ := 60.0
def kd_abd : ℝ := 3.6
def kp_hip : ℝ := 76.0
def kd_hip : ℝ := 4.0
def kp_knee : ℝ := 82.0
def kd_knee : ℝ := 4.2

-- Active posture, yaw tracking, and adaptive perception-drift scheduling
def kp_roll_z : ℝ := 0.30
def kd_roll_z : ℝ := 0.045
def kp_pitch_z : ℝ := 0.32
def kd_pitch_z : ℝ := 0.045
def kp_yaw : ℝ := 0.66
def kd_yaw : ℝ := 0.10
def adaptive_beta_roll : ℝ := 3.8
def adaptive_beta_pitch : ℝ := 3.8
def adaptive_beta_yaw : ℝ := 4.2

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

theorem neural_grf_ice_cone_certified
    (fx_nom fy_nom fx_nn fy_nn fn mu_surface : ℝ)
    (h_ice : mu_ice_floor ≤ mu_surface)
    (h_fn : 0 ≤ fn) :
    let fx_tr := fx_nom + clip (fx_nn - fx_nom) (-grf_trust_radius) grf_trust_radius
    let fy_tr := fy_nom + clip (fy_nn - fy_nom) (-grf_trust_radius) grf_trust_radius
    let s := coneScale fx_tr fy_tr fn mu_ice_floor
    (|s * fx_tr| + |s * fy_tr| ≤ mu_surface * fn ∧
      (s * fx_tr) ^ 2 + (s * fy_tr) ^ 2 ≤ (mu_surface * fn) ^ 2) ∧
    (|fx_nn - fx_nom| ≤ grf_trust_radius → |fy_nn - fy_nom| ≤ grf_trust_radius →
      |fx_nn| + |fy_nn| ≤ mu_ice_floor * fn →
      s * fx_tr = fx_nn ∧ s * fy_tr = fy_nn) :=
  shield_neural_grf_cone_invariant fx_nom fy_nom fx_nn fy_nn fn grf_trust_radius
    mu_ice_floor mu_surface (by norm_num [mu_ice_floor]) h_ice h_fn

theorem neural_foothold_barrier_certified
    (x_nn x_est x_center half_stone eps_x : ℝ)
    (h_r : 0 ≤ half_stone - eps_x - stone_margin)
    (h_loc : |x_est - x_center| ≤ eps_x) :
    let r_safe := half_stone - eps_x - stone_margin
    let x_safe := clip x_nn (x_est - r_safe) (x_est + r_safe)
    (|x_safe - x_center| ≤ half_stone - stone_margin ∧
      stone_margin ≤ half_stone - |x_safe - x_center| ∧
      0 < half_stone - |x_safe - x_center|) ∧
    (|x_nn - x_est| ≤ r_safe → x_safe = x_nn) :=
  shield_neural_foothold_barrier x_nn x_est x_center half_stone eps_x stone_margin
    (by norm_num [stone_margin]) h_r h_loc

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

theorem blackout_neural_isolation_certified
    (t_a1 t_h1 t_k1 t_a2 t_h2 t_k2 t_a3 t_h3 t_k3 t_a4 t_h4 t_k4 : ℝ)
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    (gatedNeuralTorque 0 (0.55 * blackout_damp) t_a1 dq_a1 * dq_a1 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_h1 dq_h1 * dq_h1 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_k1 dq_k1 * dq_k1) +
    (gatedNeuralTorque 0 (0.55 * blackout_damp) t_a2 dq_a2 * dq_a2 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_h2 dq_h2 * dq_h2 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_k2 dq_k2 * dq_k2) +
    (gatedNeuralTorque 0 (0.55 * blackout_damp) t_a3 dq_a3 * dq_a3 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_h3 dq_h3 * dq_h3 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_k3 dq_k3 * dq_k3) +
    (gatedNeuralTorque 0 (0.55 * blackout_damp) t_a4 dq_a4 * dq_a4 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_h4 dq_h4 * dq_h4 +
      gatedNeuralTorque 0 (0.70 * blackout_damp) t_k4 dq_k4 * dq_k4) ≤ 0 :=
  shield_blackout_isolation_dissipates
    (0.55 * blackout_damp) (0.70 * blackout_damp) (0.70 * blackout_damp)
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp]) (by norm_num [blackout_damp])
    t_a1 t_h1 t_k1 t_a2 t_h2 t_k2 t_a3 t_h3 t_k3 t_a4 t_h4 t_k4
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

end VerifiedShieldCandidate
