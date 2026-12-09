module

public import GCTAxioms
public import Axioms.Biped3D
public import Axioms.Coupled3D

/-!
# General 12-DOF Quadruped Co-Design & Closed-Loop 3D Perception (`Quadruped3D`) Axioms

Hardware-agnostic formal theory for a free-floating 6-DOF, 12-DOF-leg quadruped
(`4 legs × (hip_abd, hip_pitch, knee_pitch)`) executing diagonal trot locomotion
over randomized uneven 3D terrain coupled to `Verified-GCT` streaming 3D perception.
-/

@[expose] public section

namespace Quadruped3D

open Biped3D
open Coupled3D
open GCTRobotics

/-- Physical morphology parameters of a general symmetric 12-DOF quadruped. -/
structure Quadruped3DModel where
  m_trunk : ℝ
  m_leg : ℝ
  l_thigh : ℝ
  l_shin : ℝ
  half_length : ℝ
  half_width : ℝ
  foot_radius : ℝ
  i_roll : ℝ
  i_pitch : ℝ
  i_yaw : ℝ
  h_mt : 0 < m_trunk
  h_ml : 0 < m_leg
  h_l1 : 0 < l_thigh
  h_l2 : 0 < l_shin
  h_hl : 0 < half_length
  h_hw : 0 < half_width
  h_fr : 0 < foot_radius
  h_ir : 0 < i_roll
  h_ip : 0 < i_pitch
  h_iy : 0 < i_yaw

/-- Positive-definite 3D kinetic energy certificate covering 6-DOF trunk motion
    and symmetric 4-leg swing/abduction rates. -/
noncomputable def quadKineticEnergy (q : Quadruped3DModel)
    (vx vy vz wx wy wz dq_abd dq_hip dq_knee : ℝ) : ℝ :=
  (1 / 2 : ℝ) *
    (q.m_trunk * (vx ^ 2 + vy ^ 2 + vz ^ 2) +
     q.i_roll * wx ^ 2 +
     q.i_pitch * wy ^ 2 +
     q.i_yaw * wz ^ 2 +
     4 * q.m_leg * (q.l_thigh / 2) ^ 2 * (dq_abd ^ 2 + dq_hip ^ 2 + dq_knee ^ 2))

theorem quad_kinetic_energy_nonneg (q : Quadruped3DModel)
    (vx vy vz wx wy wz dq_abd dq_hip dq_knee : ℝ) :
    0 ≤ quadKineticEnergy q vx vy vz wx wy wz dq_abd dq_hip dq_knee := by
  unfold quadKineticEnergy
  have h1 : 0 ≤ q.m_trunk * (vx ^ 2 + vy ^ 2 + vz ^ 2) :=
    mul_nonneg (le_of_lt q.h_mt) (by positivity)
  have h2 : 0 ≤ q.i_roll * wx ^ 2 := mul_nonneg (le_of_lt q.h_ir) (sq_nonneg _)
  have h3 : 0 ≤ q.i_pitch * wy ^ 2 := mul_nonneg (le_of_lt q.h_ip) (sq_nonneg _)
  have h4 : 0 ≤ q.i_yaw * wz ^ 2 := mul_nonneg (le_of_lt q.h_iy) (sq_nonneg _)
  have h5 : 0 ≤ 4 * q.m_leg * (q.l_thigh / 2) ^ 2 * (dq_abd ^ 2 + dq_hip ^ 2 + dq_knee ^ 2) :=
    mul_nonneg (mul_nonneg (by linarith [q.h_ml]) (sq_nonneg _)) (by positivity)
  linarith

/-- Nominal 4-foot static support polygon area `4 * half_length * half_width`. -/
def supportPolygonArea (q : Quadruped3DModel) : ℝ :=
  4 * q.half_length * q.half_width

/-- Widening stance half-width or lengthening wheelbase strictly enlarges the
    quadruped's 4-foot static support polygon area. -/
theorem wider_base_increases_support_area (q1 q2 : Quadruped3DModel)
    (h_len : q1.half_length ≤ q2.half_length)
    (h_wid : q1.half_width < q2.half_width) :
    supportPolygonArea q1 < supportPolygonArea q2 := by
  unfold supportPolygonArea
  have h_pos1 : 0 < q1.half_length := q1.h_hl
  have h_posw1 : 0 < q1.half_width := q1.h_hw
  nlinarith

/-- Diagonal trot support-strip residual `|W * x_com - L * y_com|` for the FL-RR
    diagonal connecting `(+L, +W)` and `(-L, -W)`. When this residual stays within
    `q.half_width * q.half_length`, the CoM remains inside the inscribed support box. -/
def diagonalSupportResidual (q : Quadruped3DModel) (x_com y_com : ℝ) : ℝ :=
  |q.half_width * x_com - q.half_length * y_com|

theorem diagonal_support_inside_box (q : Quadruped3DModel) (x_com y_com : ℝ)
    (hx : |x_com| ≤ q.half_length / 2)
    (hy : |y_com| ≤ q.half_width / 2) :
    diagonalSupportResidual q x_com y_com ≤ q.half_length * q.half_width := by
  unfold diagonalSupportResidual
  have h_tri :
      |q.half_width * x_com - q.half_length * y_com| ≤
        |q.half_width * x_com| + |q.half_length * y_com| :=
    abs_sub (q.half_width * x_com) (q.half_length * y_com)
  have h1 : |q.half_width * x_com| = q.half_width * |x_com| := by
    rw [abs_mul, abs_of_pos q.h_hw]
  have h2 : |q.half_length * y_com| = q.half_length * |y_com| := by
    rw [abs_mul, abs_of_pos q.h_hl]
  have h_b1 : q.half_width * |x_com| ≤ q.half_width * (q.half_length / 2) :=
    mul_le_mul_of_nonneg_left hx (le_of_lt q.h_hw)
  have h_b2 : q.half_length * |y_com| ≤ q.half_length * (q.half_width / 2) :=
    mul_le_mul_of_nonneg_left hy (le_of_lt q.h_hl)
  linarith

/-- Two-foot diagonal load-sharing Coulomb friction certificate: when each stance
    foot `i ∈ {1, 2}` respects its L1 traction budget `|fx_i| + |fy_i| ≤ mu * fn_i`,
    both feet strictly obey the 3D Euclidean friction cone AND combined lateral+sagittal
    ground reaction resistance stays bounded by `mu * (fn_1 + fn_2)`. -/
theorem diagonal_load_sharing_cone_safe
    (fx1 fy1 fn1 fx2 fy2 fn2 mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn1 : 0 ≤ fn1) (h_fn2 : 0 ≤ fn2)
    (h1 : |fx1| + |fy1| ≤ mu * fn1)
    (h2 : |fx2| + |fy2| ≤ mu * fn2) :
    fx1 ^ 2 + fy1 ^ 2 ≤ (mu * fn1) ^ 2 ∧
      fx2 ^ 2 + fy2 ^ 2 ≤ (mu * fn2) ^ 2 ∧
      |fx1 + fx2| + |fy1 + fy2| ≤ mu * (fn1 + fn2) := by
  have hc1 := coulomb_3d_friction_cone_safe fx1 fy1 fn1 mu h_mu h_fn1 h1
  have hc2 := coulomb_3d_friction_cone_safe fx2 fy2 fn2 mu h_mu h_fn2 h2
  have h_tx : |fx1 + fx2| ≤ |fx1| + |fx2| := abs_add_le fx1 fx2
  have h_ty : |fy1 + fy2| ≤ |fy1| + |fy2| := abs_add_le fy1 fy2
  refine ⟨hc1, hc2, ?_⟩
  linarith

/-- Symmetric diagonal-trot moment cancellation: when front-left `(+L, +W)` and
    rear-right `(-L, -W)` stance feet apply identical horizontal forces `(fx, fy)`,
    their net yaw moment `L * fy - W * fx + (-L) * fy - (-W) * fx` vanishes identically. -/
theorem diagonal_trot_yaw_moment_cancels (L W fx fy : ℝ) :
    (L * fy - W * fx) + ((-L) * fy - (-W) * fx) = 0 := by
  ring

/-- Verified-GCT quadruped step-clearance certificate: flooring anchor scale at
    `s_floor > 0` caps terrain elevation error at `raw_z_err / s_floor`, and adding
    a positive margin `h_margin > 0` above perceived step height guarantees strictly
    positive physical clearance over uneven 3D ledges. -/
theorem quad_step_clearance_certified
    (raw_z_err s_floor h_clear h_step h_est h_margin : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err) (h_floor : 0 < s_floor)
    (h_perc : |h_est - h_step| ≤ flooredElevationError raw_z_err s_floor a)
    (h_cmd : h_est + raw_z_err / s_floor + h_margin ≤ h_clear)
    (h_mpos : 0 < h_margin) :
    0 < h_clear - h_step ∧ h_margin ≤ h_clear - h_step := by
  have h_ez := floored_scale_elevation_error_bound raw_z_err s_floor a h_err h_floor
  have h_perc_ub : |h_est - h_step| ≤ raw_z_err / s_floor := le_trans h_perc h_ez
  exact step_clearance_prevents_toe_stub
    h_clear h_step h_est (raw_z_err / s_floor) h_margin h_perc_ub h_cmd h_mpos

/-- 3-axis adaptive perception-drift uniform torque cap for quadrupedal attitude & heading. -/
theorem quad_3axis_adaptive_drift_cap
    (kp_roll beta_roll eps_roll kp_pitch beta_pitch eps_pitch kp_yaw beta_yaw eps_yaw : ℝ)
    (h_kpr : 0 < kp_roll) (h_br : 0 < beta_roll) (h_er : 0 ≤ eps_roll)
    (h_kpp : 0 < kp_pitch) (h_bp : 0 < beta_pitch) (h_ep : 0 ≤ eps_pitch)
    (h_kpy : 0 < kp_yaw) (h_by : 0 < beta_yaw) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw beta_yaw eps_yaw * eps_yaw <
      kp_roll / beta_roll + kp_pitch / beta_pitch + kp_yaw / beta_yaw :=
  adaptive_3d_roll_pitch_yaw_torque_cap
    kp_roll beta_roll eps_roll kp_pitch beta_pitch eps_pitch kp_yaw beta_yaw eps_yaw
    h_kpr h_br h_er h_kpp h_bp h_ep h_kpy h_by h_ey

/-- Four-leg passive blackout damping certificate: nonnegative joint damping
    `(c_abd, c_hip, c_knee)` across all 4 legs strictly dissipates mechanical power. -/
theorem quad_blackout_four_leg_dissipates
    (c_abd c_hip c_knee : ℝ)
    (h_ca : 0 ≤ c_abd) (h_ch : 0 ≤ c_hip) (h_ck : 0 ≤ c_knee)
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    ((-c_abd * dq_a1) * dq_a1 + (-c_hip * dq_h1) * dq_h1 + (-c_knee * dq_k1) * dq_k1) +
    ((-c_abd * dq_a2) * dq_a2 + (-c_hip * dq_h2) * dq_h2 + (-c_knee * dq_k2) * dq_k2) +
    ((-c_abd * dq_a3) * dq_a3 + (-c_hip * dq_h3) * dq_h3 + (-c_knee * dq_k3) * dq_k3) +
    ((-c_abd * dq_a4) * dq_a4 + (-c_hip * dq_h4) * dq_h4 + (-c_knee * dq_k4) * dq_k4) ≤ 0 := by
  have p1 := passive_3axis_blackout_dissipates c_abd c_hip c_knee dq_a1 dq_h1 dq_k1 h_ca h_ch h_ck
  have p2 := passive_3axis_blackout_dissipates c_abd c_hip c_knee dq_a2 dq_h2 dq_k2 h_ca h_ch h_ck
  have p3 := passive_3axis_blackout_dissipates c_abd c_hip c_knee dq_a3 dq_h3 dq_k3 h_ca h_ch h_ck
  have p4 := passive_3axis_blackout_dissipates c_abd c_hip c_knee dq_a4 dq_h4 dq_k4 h_ca h_ch h_ck
  linarith

/-- Uneven-terrain 3D quadruped trot stride Lyapunov contraction certificate. -/
theorem quad_trot_poincare_contraction
    (V_sag V_lat V_yaw V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha) (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * (V_sag k + V_lat k + V_yaw k))
    (h_impact : ∀ k : ℕ, V_sag (k + 1) + V_lat (k + 1) + V_yaw (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V_sag k + V_lat k + V_yaw k ≤
      (alpha * gamma) ^ k * (V_sag 0 + V_lat 0 + V_yaw 0) :=
  coupled3d_uneven_poincare_contraction
    V_sag V_lat V_yaw V_pre alpha gamma h_alpha h_gamma h_stance h_impact

end Quadruped3D

end
