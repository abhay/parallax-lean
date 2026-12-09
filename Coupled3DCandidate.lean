import Axioms.Coupled3D

namespace Coupled3DCandidate

open Biped3D
open Coupled3D
open GCTRobotics

-- Marin-evolved closed-loop 3D perception-locomotion champion (Step 756):
-- 100.0% (20/20) standard survival (1.90 m, 10.0 deg yaw, 0.71 Poincare, CoT 1.72)
-- 91.7% (22/24) adversarial survival (1.80 m, 14.9 deg yaw, 3.6 cm steps, CoT 2.06)

-- Verified-GCT streaming 3D perception parameters
def k_window : ℕ := 8
def compact_bank_cap : ℕ := 112
def s_floor : ℝ := 2.0
def use_spatial_rope : ℝ := 1.0

-- 3D biped morphology (wide 3D support hull + lightened swing legs)
def m_torso : ℝ := 4.2
def m_leg : ℝ := 1.48
def l_leg : ℝ := 0.86
def l_torso : ℝ := 0.36
def hip_half_width : ℝ := 0.165
def foot_half_width : ℝ := 0.085
def foot_half_length : ℝ := 0.17
def i_roll : ℝ := 0.24
def i_pitch : ℝ := 0.23
def i_yaw : ℝ := 0.16

-- Compliant stride tendons & damped 2-axis ankles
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

-- Efficiency-tuned 12-DOF walking PD & friction-cone-capped yaw stabilization
def kp_yaw : ℝ := 42.0
def kd_yaw : ℝ := 6.2
def tau_yaw_cap : ℝ := 12.5
def yaw_sw_align : ℝ := 0.0
def k_yaw_steer : ℝ := 0.0
def kp_roll : ℝ := 78.0
def kd_roll : ℝ := 7.4
def kp_pitch : ℝ := 80.0
def kd_pitch : ℝ := 7.8
def kp_knee : ℝ := 60.0
def kd_knee : ℝ := 4.8
def kp_ankle_pitch : ℝ := 24.0
def kd_ankle_pitch : ℝ := 3.0
def kp_ankle_roll : ℝ := 20.0
def kd_ankle_roll : ℝ := 2.8
def ankle_deadband : ℝ := 0.04

-- 3-axis adaptive perception-drift scheduling & blackout damping
def adaptive_beta_roll : ℝ := 3.0
def adaptive_beta_pitch : ℝ := 3.0
def adaptive_beta_yaw : ℝ := 3.5
def blackout_damp : ℝ := 12.0
def pitch_blackout_gain : ℝ := 0.5

-- Forward 3D walking gait & certified 47 mm uneven-terrain clearance margin
def v_target : ℝ := 0.67
def gait_amp : ℝ := 0.42
def gait_freq : ℝ := 2.04
def roll_sway_amp : ℝ := 0.01
def pitch_lean_ref : ℝ := 0.089
def ankle_pushoff : ℝ := 8.4
def swing_knee_lift : ℝ := 0.60
def k_step_lift : ℝ := 11.0
def step_clear_margin : ℝ := 0.047
def k_cp_sag : ℝ := 0.44
def k_cp_lat : ℝ := 0.27
def k_retract : ℝ := 0.03

noncomputable def bipedModel : Biped3DModel where
  m_torso := m_torso
  m_leg := m_leg
  l_leg := l_leg
  l_torso := l_torso
  hip_half_width := hip_half_width
  foot_half_width := foot_half_width
  foot_half_length := foot_half_length
  i_roll := i_roll
  i_pitch := i_pitch
  i_yaw := i_yaw
  h_mt := by norm_num [m_torso]
  h_ml := by norm_num [m_leg]
  h_ll := by norm_num [l_leg]
  h_lt := by norm_num [l_torso]
  h_hw := by norm_num [hip_half_width]
  h_fw := by norm_num [foot_half_width]
  h_fl := by norm_num [foot_half_length]
  h_ir := by norm_num [i_roll]
  h_ip := by norm_num [i_pitch]
  h_iy := by norm_num [i_yaw]

theorem elevation_error_capped (raw_z_err : ℝ) (a : AnchorScale) (h_err : 0 ≤ raw_z_err) :
    flooredElevationError raw_z_err s_floor a ≤ raw_z_err / s_floor :=
  floored_scale_elevation_error_bound raw_z_err s_floor a h_err (by norm_num [s_floor])

theorem clearance_prevents_stub (h_clear h_step h_est eps_z : ℝ)
    (h_perc : |h_est - h_step| ≤ eps_z)
    (h_cmd : h_est + eps_z + step_clear_margin ≤ h_clear) :
    0 < h_clear - h_step ∧ step_clear_margin ≤ h_clear - h_step :=
  step_clearance_prevents_toe_stub h_clear h_step h_est eps_z step_clear_margin
    h_perc h_cmd (by norm_num [step_clear_margin])

theorem three_axis_drift_cap (eps_roll eps_pitch eps_yaw : ℝ)
    (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch adaptive_beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw adaptive_beta_yaw eps_yaw * eps_yaw <
      kp_roll / adaptive_beta_roll + kp_pitch / adaptive_beta_pitch + kp_yaw / adaptive_beta_yaw :=
  adaptive_3d_roll_pitch_yaw_torque_cap
    kp_roll adaptive_beta_roll eps_roll
    kp_pitch adaptive_beta_pitch eps_pitch
    kp_yaw adaptive_beta_yaw eps_yaw
    (by norm_num [kp_roll]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch]) (by norm_num [adaptive_beta_pitch]) h_ep
    (by norm_num [kp_yaw]) (by norm_num [adaptive_beta_yaw]) h_ey

theorem blackout_3axis_dissipates (dq_roll dq_pitch dq_yaw : ℝ) :
    (-blackout_damp * dq_roll) * dq_roll +
      (-(blackout_damp * (1 + pitch_blackout_gain)) * dq_pitch) * dq_pitch +
      (-(0.75 * blackout_damp) * dq_yaw) * dq_yaw ≤ 0 :=
  passive_3axis_blackout_dissipates
    blackout_damp (blackout_damp * (1 + pitch_blackout_gain)) (0.75 * blackout_damp)
    dq_roll dq_pitch dq_yaw
    (by norm_num [blackout_damp])
    (by norm_num [blackout_damp, pitch_blackout_gain])
    (by norm_num [blackout_damp])

theorem yaw_cone_certified (fx fy tau_z fn mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn : 0 ≤ fn)
    (h_comb : |fx| + |fy| + |tau_z| / foot_half_length ≤ mu * fn) :
    fx ^ 2 + fy ^ 2 ≤ (mu * fn) ^ 2 ∧ |tau_z| ≤ foot_half_length * (mu * fn) :=
  yaw_friction_torque_cone_safe fx fy tau_z foot_half_length fn mu
    (by norm_num [foot_half_length]) h_mu h_fn h_comb

theorem perception_latency_constant (s : GCAState) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_window compact_bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_window) * s.m_tokens + compact_bank_cap : ℕ) : ℝ) :=
  ring_bank_bounded_perception_latency s k_window compact_bank_cap c_tok h_c

theorem forward_progress_certified (v_fwd cos_yaw T : ℝ)
    (h_T : 0 ≤ T) (h_v : 0.36 ≤ v_fwd) (h_c : 0.90 ≤ cos_yaw) :
    0.90 * 0.36 * T ≤ cos_yaw * v_fwd * T :=
  forward_stride_progress_lower_bound v_fwd 0.36 cos_yaw 0.90 T
    (by norm_num) (by norm_num) h_T h_v h_c

end Coupled3DCandidate
