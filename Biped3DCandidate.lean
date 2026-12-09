import Axioms.Biped3D
import Axioms.Coupled

namespace Biped3DCandidate

/-- Exact simulator morphology and inertia parameters. -/
def m_torso : ℝ := 2.6
def m_leg : ℝ := 1.45
def l_leg : ℝ := 0.86
def l_torso : ℝ := 0.34
def hip_half_width : ℝ := 0.165
def foot_half_width : ℝ := 0.085
def foot_half_length : ℝ := 0.17
def i_roll : ℝ := 0.24
def i_pitch : ℝ := 0.23
def i_yaw : ℝ := 0.16

/-- Passive joint, tendon, and two-axis ankle parameters. -/
def k_hip_roll : ℝ := 100.0
def k_hip_pitch : ℝ := 116.0
def k_knee : ℝ := 66.0
def k_bi : ℝ := 21.0
def c_pas : ℝ := 15.5
def ankle_pitch_stiff : ℝ := 112.0
def ankle_pitch_damp : ℝ := 22.0
def ankle_roll_stiff : ℝ := 78.0
def ankle_roll_damp : ℝ := 20.0

/-- Coupled perception-aware PD schedule and passive blackout damping. -/
def kp_roll : ℝ := 36.0
def kd_roll : ℝ := 4.8
def kp_pitch : ℝ := 34.0
def kd_pitch : ℝ := 4.4
def kp_knee : ℝ := 22.0
def kd_knee : ℝ := 2.9
def adaptive_beta_roll : ℝ := 8.5
def adaptive_beta_pitch : ℝ := 7.5
def blackout_damp : ℝ := 20.0
def pitch_blackout_gain : ℝ := 0.0

/-- Low-excitation 3D stepping and capture-point parameters. -/
def gait_amp : ℝ := 0.062
def gait_freq : ℝ := 1.05
def roll_sway_amp : ℝ := 0.016
def swing_knee_lift : ℝ := 0.03
def k_cp_sag : ℝ := 0.0
def k_cp_lat : ℝ := 0.0

/-- Deadbanded drift-free active ankle strategy and swing retraction. -/
def kp_ankle_pitch : ℝ := 25.0
def kd_ankle_pitch : ℝ := 3.0
def kp_ankle_roll : ℝ := 10.0
def kd_ankle_roll : ℝ := 1.0
def k_retract : ℝ := 0.6
def ankle_deadband : ℝ := 0.18

/-- The simulator morphology, with positivity witnesses checked by Lean. -/
def candidate : Biped3D.Biped3DModel where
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

/-- Every stipulated strict physical-feasibility interval is satisfied. -/
theorem simulator_feasibility_bounds :
    (2.2 ≤ m_torso ∧ m_torso ≤ 6.0) ∧
    (1.0 ≤ m_leg ∧ m_leg ≤ 3.0) ∧
    (0.075 ≤ hip_half_width ∧ hip_half_width ≤ 0.165) ∧
    (0.040 ≤ foot_half_width ∧ foot_half_width ≤ 0.085) ∧
    (0.10 ≤ foot_half_length ∧ foot_half_length ≤ 0.17) ∧
    (15.0 ≤ ankle_pitch_stiff ∧ ankle_pitch_stiff ≤ 240.0) ∧
    (10.0 ≤ ankle_roll_stiff ∧ ankle_roll_stiff ≤ 180.0) ∧
    (0.0 ≤ k_cp_sag ∧ k_cp_sag ≤ 0.85) ∧
    (0.0 ≤ k_cp_lat ∧ k_cp_lat ≤ 0.85) ∧
    (0.03 ≤ swing_knee_lift ∧ swing_knee_lift ≤ 0.35) ∧
    (0.0 ≤ pitch_blackout_gain ∧ pitch_blackout_gain ≤ 2.0) := by
  norm_num [m_torso, m_leg, hip_half_width, foot_half_width,
    foot_half_length, ankle_pitch_stiff, ankle_roll_stiff,
    k_cp_sag, k_cp_lat, swing_knee_lift, pitch_blackout_gain]

/-- Positive-definite 3D kinetic energy is nonnegative for this morphology. -/
theorem kineticEnergy3D_nonneg
    (vx vy vz wx wy wz dq_roll dq_pitch : ℝ) :
    0 ≤ Biped3D.kineticEnergy3D candidate vx vy vz wx wy wz dq_roll dq_pitch := by
  exact Biped3D.kineticEnergy3D_nonneg candidate
    vx vy vz wx wy wz dq_roll dq_pitch

/-- A lateral ZMP inside the declared support hull has nonnegative margin. -/
theorem zmp_3d_lateral_inside_support (y_zmp : ℝ)
    (h_in : |y_zmp| ≤ Biped3D.lateralSupportHalfWidth candidate) :
    0 ≤ Biped3D.lateralZMPMargin candidate y_zmp := by
  exact Biped3D.zmp_3d_lateral_inside_support candidate y_zmp h_in

/-- The coupled adaptive roll/pitch drift perturbation has a uniform cap. -/
theorem adaptive_3d_roll_pitch_torque_cap
    (eps_roll eps_pitch : ℝ) (h_er : 0 ≤ eps_roll) (h_ep : 0 ≤ eps_pitch) :
    Coupled.adaptiveGain kp_roll adaptive_beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch adaptive_beta_pitch eps_pitch * eps_pitch <
      kp_roll / adaptive_beta_roll + kp_pitch / adaptive_beta_pitch := by
  exact Biped3D.adaptive_3d_roll_pitch_torque_cap
    kp_roll adaptive_beta_roll eps_roll kp_pitch adaptive_beta_pitch eps_pitch
    (by norm_num [kp_roll]) (by norm_num [adaptive_beta_roll]) h_er
    (by norm_num [kp_pitch]) (by norm_num [adaptive_beta_pitch]) h_ep

/-- Passive roll/pitch blackout damping has nonpositive mechanical power. -/
theorem passive_3d_blackout_dissipates (dq_roll dq_pitch : ℝ) :
    (-blackout_damp * dq_roll) * dq_roll +
      (-blackout_damp * dq_pitch) * dq_pitch ≤ 0 := by
  exact Biped3D.passive_3d_blackout_dissipates
    blackout_damp blackout_damp dq_roll dq_pitch
    (by norm_num [blackout_damp]) (by norm_num [blackout_damp])

/-- Passive blackout torque remains inside an explicitly supplied envelope. -/
theorem blackout_passive_envelope_safe (dq tau_max : ℝ)
    (h_bound : blackout_damp * |dq| ≤ tau_max) :
    |-blackout_damp * dq| ≤ tau_max := by
  exact Biped3D.blackout_passive_envelope_safe
    blackout_damp dq tau_max (by norm_num [blackout_damp]) h_bound

/-- Capture-point containment follows from the CoM/velocity support bound. -/
theorem capture_point_within_support
    (p_com v_com k_cp half_support : ℝ)
    (h_k : 0 ≤ k_cp)
    (h_bound : |p_com| + k_cp * |v_com| ≤ half_support) :
    |Biped3D.capturePoint p_com v_com k_cp| ≤ half_support := by
  exact Biped3D.capture_point_within_support
    p_com v_com k_cp half_support h_k h_bound

/-- The disabled capture channels are nonnegative and within their bounds. -/
theorem capture_channels_safe : 0 ≤ k_cp_sag ∧ 0 ≤ k_cp_lat := by
  norm_num [k_cp_sag, k_cp_lat]

/-- L1 shear inside the Coulomb bound implies Euclidean cone safety. -/
theorem coulomb_3d_friction_cone_safe
    (fx fy fn mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn : 0 ≤ fn)
    (h_l1 : |fx| + |fy| ≤ mu * fn) :
    fx ^ 2 + fy ^ 2 ≤ (mu * fn) ^ 2 := by
  exact Biped3D.coulomb_3d_friction_cone_safe
    fx fy fn mu h_mu h_fn h_l1

/-- A sole-limited ankle torque induces a Center of Pressure inside the foot. -/
theorem ankle_strategy_zmp_safe (tau_ankle f_z : ℝ)
    (h_fz : 0 < f_z)
    (h_tau : |tau_ankle| ≤ f_z * candidate.foot_half_length) :
    |tau_ankle / f_z| ≤ candidate.foot_half_length := by
  exact Biped3D.ankle_strategy_zmp_safe candidate tau_ankle f_z h_fz h_tau

/-- Exact ground-speed matching gives zero horizontal touchdown slip speed. -/
theorem touchdown_velocity_zero_slip (v_com : ℝ) :
    Biped3D.touchdownSlipVelocity candidate v_com
      (v_com / candidate.l_leg) = 0 := by
  exact Biped3D.touchdown_velocity_zero_slip candidate v_com

/-- Swing-retraction tracking error bounds touchdown slip linearly. -/
theorem touchdown_velocity_error_bound
    (v_com dq_swing delta : ℝ)
    (h_err : |dq_swing - v_com / candidate.l_leg| ≤ delta) :
    |Biped3D.touchdownSlipVelocity candidate v_com dq_swing| ≤
      candidate.l_leg * delta := by
  exact Biped3D.touchdown_velocity_error_bound
    candidate v_com dq_swing delta h_err

/-- Conditional sagittal/lateral stride-energy composition contracts as (αγ)^k. -/
theorem poincare_3d_coupled_contraction
    (V_sag V_lat V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha) (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * (V_sag k + V_lat k))
    (h_impact : ∀ k : ℕ,
      V_sag (k + 1) + V_lat (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V_sag k + V_lat k ≤
      (alpha * gamma) ^ k * (V_sag 0 + V_lat 0) := by
  exact Biped3D.poincare_3d_coupled_contraction
    V_sag V_lat V_pre alpha gamma h_alpha h_gamma h_stance h_impact

end Biped3DCandidate
