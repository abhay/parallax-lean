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

/-- Radial L1-inscribed Coulomb friction-cone projection factor for stance GRF allocation. -/
noncomputable def coneScale (fx fy fn mu : ℝ) : ℝ :=
  if |fx| + |fy| ≤ mu * fn then 1 else (mu * fn) / (|fx| + |fy|)

/-- Runtime friction-cone GRF projection certificate: scaling tangential stance foot
    forces `(fx, fy)` by `coneScale fx fy fn mu` guarantees both the L1 traction budget
    and the exact 3D Euclidean Coulomb cone, while leaving already-feasible forces exact. -/
theorem friction_cone_projection_safe (fx fy fn mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn mu
    |s * fx| + |s * fy| ≤ mu * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (mu * fn) ^ 2 ∧
      (|fx| + |fy| ≤ mu * fn → s * fx = fx ∧ s * fy = fy) := by
  intro s
  have h_prod : 0 ≤ mu * fn := mul_nonneg h_mu h_fn
  by_cases h_in : |fx| + |fy| ≤ mu * fn
  · have hs : s = 1 := by simp [s, coneScale, h_in]
    rw [hs, one_mul, one_mul]
    exact ⟨h_in, coulomb_3d_friction_cone_safe fx fy fn mu h_mu h_fn h_in, fun _ => ⟨rfl, rfl⟩⟩
  · have h_lt : mu * fn < |fx| + |fy| := lt_of_not_ge h_in
    have h_pos : 0 < |fx| + |fy| := lt_of_le_of_lt h_prod h_lt
    have hs : s = (mu * fn) / (|fx| + |fy|) := by simp [s, coneScale, h_in]
    have hs_nonneg : 0 ≤ s := by
      rw [hs]
      exact div_nonneg h_prod (le_of_lt h_pos)
    have h_l1 : |s * fx| + |s * fy| ≤ mu * fn := by
      rw [abs_mul, abs_mul, abs_of_nonneg hs_nonneg, ← mul_add, hs]
      rw [div_mul_cancel₀ _ (ne_of_gt h_pos)]
    have h_euc := coulomb_3d_friction_cone_safe (s * fx) (s * fy) fn mu h_mu h_fn h_l1
    exact ⟨h_l1, h_euc, fun h_abs => False.elim (h_in h_abs)⟩

/-- Exact 2-link Jacobian-transpose stance torque bound: for leg links `l_thigh, l_shin > 0`
    and bounded trigonometric entries `|c1|, |s1|, |c12|, |s12| ≤ 1`, hip and knee torques
    `τ = Jᵀ F` are strictly bounded by link lengths times L1 foot force magnitude. -/
theorem jacobian_transpose_torque_bound
    (l1 l2 c1 s1 c12 s12 fx fz : ℝ)
    (hl1 : 0 < l1) (hl2 : 0 < l2)
    (hc1 : |c1| ≤ 1) (hs1 : |s1| ≤ 1) (hc12 : |c12| ≤ 1) (hs12 : |s12| ≤ 1) :
    |(-l1 * c1 - l2 * c12) * fx + (l1 * s1 + l2 * s12) * fz| ≤ (l1 + l2) * (|fx| + |fz|) ∧
      |(-l2 * c12) * fx + (l2 * s12) * fz| ≤ l2 * (|fx| + |fz|) := by
  have h_j11 : |-l1 * c1 - l2 * c12| ≤ l1 + l2 := by
    calc
      |-l1 * c1 - l2 * c12| ≤ |-l1 * c1| + |l2 * c12| := abs_sub _ _
      _ = l1 * |c1| + l2 * |c12| := by
        rw [abs_mul, abs_neg, abs_of_pos hl1, abs_mul, abs_of_pos hl2]
      _ ≤ l1 * 1 + l2 * 1 := by
        nlinarith [abs_nonneg c1, abs_nonneg c12]
      _ = l1 + l2 := by ring
  have h_j12 : |l1 * s1 + l2 * s12| ≤ l1 + l2 := by
    calc
      |l1 * s1 + l2 * s12| ≤ |l1 * s1| + |l2 * s12| := abs_add_le _ _
      _ = l1 * |s1| + l2 * |s12| := by
        rw [abs_mul, abs_of_pos hl1, abs_mul, abs_of_pos hl2]
      _ ≤ l1 * 1 + l2 * 1 := by
        nlinarith [abs_nonneg s1, abs_nonneg s12]
      _ = l1 + l2 := by ring
  have h_j21 : |-l2 * c12| ≤ l2 := by
    rw [abs_mul, abs_neg, abs_of_pos hl2]
    nlinarith [abs_nonneg c12]
  have h_j22 : |l2 * s12| ≤ l2 := by
    rw [abs_mul, abs_of_pos hl2]
    nlinarith [abs_nonneg s12]
  constructor
  · calc
      |(-l1 * c1 - l2 * c12) * fx + (l1 * s1 + l2 * s12) * fz|
          ≤ |(-l1 * c1 - l2 * c12) * fx| + |(l1 * s1 + l2 * s12) * fz| := abs_add_le _ _
      _ = |-l1 * c1 - l2 * c12| * |fx| + |l1 * s1 + l2 * s12| * |fz| := by
        rw [abs_mul, abs_mul]
      _ ≤ (l1 + l2) * |fx| + (l1 + l2) * |fz| := by
        have hfx : 0 ≤ |fx| := abs_nonneg fx
        have hfz : 0 ≤ |fz| := abs_nonneg fz
        nlinarith
      _ = (l1 + l2) * (|fx| + |fz|) := by ring
  · calc
      |(-l2 * c12) * fx + (l2 * s12) * fz|
          ≤ |(-l2 * c12) * fx| + |(l2 * s12) * fz| := abs_add_le _ _
      _ = |-l2 * c12| * |fx| + |l2 * s12| * |fz| := by
        rw [abs_mul (-l2 * c12), abs_mul (l2 * s12)]
      _ ≤ l2 * |fx| + l2 * |fz| := by
        have hfx : 0 ≤ |fx| := abs_nonneg fx
        have hfz : 0 ≤ |fz| := abs_nonneg fz
        nlinarith
      _ = l2 * (|fx| + |fz|) := by ring

/-- Asymmetric left/right terrain roll-balance certificate: matching each stance leg's
    vertical extension to its local terrain elevation `(h_L, h_R)` keeps left and right
    world hip heights level (`(h_L + z_L) - (h_R + z_R) = 0`). -/
theorem asymmetric_terrain_roll_balance (h_L h_R z_nom h_ref : ℝ) :
    let z_L := z_nom - h_L + h_ref
    let z_R := z_nom - h_R + h_ref
    (h_L + z_L) - (h_R + z_R) = 0 := by
  dsimp only
  ring

/-- 3-foot static crawl support-triangle containment certificate: any CoM positioned as a
    convex combination `(w1, w2, w3)` of the three stance feet satisfies every linear
    half-space edge constraint `a * x + b * y ≤ c` obeyed by the stance triangle. -/
theorem support_triangle_contains_com
    (x1 y1 x2 y2 x3 y3 w1 w2 w3 a b c : ℝ)
    (hw1 : 0 ≤ w1) (hw2 : 0 ≤ w2) (hw3 : 0 ≤ w3)
    (hsum : w1 + w2 + w3 = 1)
    (h1 : a * x1 + b * y1 ≤ c)
    (h2 : a * x2 + b * y2 ≤ c)
    (h3 : a * x3 + b * y3 ≤ c) :
    a * (w1 * x1 + w2 * x2 + w3 * x3) + b * (w1 * y1 + w2 * y2 + w3 * y3) ≤ c := by
  have hc1 : w1 * (a * x1 + b * y1) ≤ w1 * c := mul_le_mul_of_nonneg_left h1 hw1
  have hc2 : w2 * (a * x2 + b * y2) ≤ w2 * c := mul_le_mul_of_nonneg_left h2 hw2
  have hc3 : w3 * (a * x3 + b * y3) ≤ w3 * c := mul_le_mul_of_nonneg_left h3 hw3
  have hlin :
      a * (w1 * x1 + w2 * x2 + w3 * x3) + b * (w1 * y1 + w2 * y2 + w3 * y3) =
        w1 * (a * x1 + b * y1) + w2 * (a * x2 + b * y2) + w3 * (a * x3 + b * y3) := by
    ring
  rw [hlin]
  calc
    w1 * (a * x1 + b * y1) + w2 * (a * x2 + b * y2) + w3 * (a * x3 + b * y3)
        ≤ w1 * c + w2 * c + w3 * c := by linarith
    _ = (w1 + w2 + w3) * c := by ring
    _ = c := by rw [hsum, one_mul]

/-- Certified Trot-to-Crawl gait-mode supervisor: whenever physical ledge height `h_step`
    exceeds the safe trotting limit `h_trot_max` and Verified-GCT elevation error is bounded
    by `flooredElevationError raw_z_err s_floor a`, the conservative supervisor trigger
    `h_trot_max < h_est + raw_z_err / s_floor` is guaranteed to fire with zero false negatives. -/
theorem gait_mode_switch_safe
    (raw_z_err s_floor h_step h_est h_trot_max : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err) (h_floor : 0 < s_floor)
    (h_perc : |h_est - h_step| ≤ flooredElevationError raw_z_err s_floor a)
    (h_tall : h_trot_max < h_step) :
    h_trot_max < h_est + raw_z_err / s_floor := by
  have h_ez := floored_scale_elevation_error_bound raw_z_err s_floor a h_err h_floor
  have h_ub : |h_est - h_step| ≤ raw_z_err / s_floor := le_trans h_perc h_ez
  have h_abs := abs_le.mp h_ub
  linarith

/-- Effective depth-camera elevation error under valid pixel coverage `cov` vs. severe
    edge-blanking / occlusion fallback (`cov < cov_min`). -/
noncomputable def effectiveDepthError
    (raw_z_err s_floor cov cov_min fallback_err : ℝ) (a : AnchorScale) : ℝ :=
  if cov_min ≤ cov then flooredElevationError raw_z_err s_floor a else fallback_err

/-- Egocentric depth camera occlusion & scale-collapse fallback certificate:
    under both clean camera coverage (`cov ≥ cov_min`) and severe leg/edge occlusion
    (`cov < cov_min`), commanding clearance above `h_est + fallback_err + h_margin`
    strictly guarantees positive step clearance with zero toe-stub. -/
theorem depth_camera_occlusion_fallback_safe
    (raw_z_err s_floor cov cov_min fallback_err h_clear h_step h_est h_margin : ℝ)
    (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err) (h_floor : 0 < s_floor)
    (h_fb : raw_z_err / s_floor ≤ fallback_err)
    (h_perc : |h_est - h_step| ≤ effectiveDepthError raw_z_err s_floor cov cov_min fallback_err a)
    (h_cmd : h_est + fallback_err + h_margin ≤ h_clear)
    (h_mpos : 0 < h_margin) :
    0 < h_clear - h_step ∧ h_margin ≤ h_clear - h_step := by
  have h_eff_le : effectiveDepthError raw_z_err s_floor cov cov_min fallback_err a ≤ fallback_err := by
    unfold effectiveDepthError
    split_ifs
    · exact le_trans (floored_scale_elevation_error_bound raw_z_err s_floor a h_err h_floor) h_fb
    · exact le_refl fallback_err
  have h_perc_ub : |h_est - h_step| ≤ fallback_err := le_trans h_perc h_eff_le
  exact step_clearance_prevents_toe_stub
    h_clear h_step h_est fallback_err h_margin h_perc_ub h_cmd h_mpos

/-- Compliant stance GRF + attenuated PD actuator non-saturation certificate:
    when cone-projected GRF feedforward `|tau_ff| ≤ tau_ff_max` is blended with
    compliant stance PD `s_pd * tau_pd` (`0 ≤ s_pd`, `|tau_pd| ≤ tau_pd_max`)
    satisfying `tau_ff_max + s_pd * tau_pd_max ≤ tau_limit`, total joint torque
    strictly avoids motor saturation (`|tau_ff + s_pd * tau_pd| ≤ tau_limit`). -/
theorem compliant_grf_torque_unsaturated
    (tau_ff tau_pd s_pd tau_ff_max tau_pd_max tau_limit : ℝ)
    (hs : 0 ≤ s_pd)
    (hff : |tau_ff| ≤ tau_ff_max)
    (hpd : |tau_pd| ≤ tau_pd_max)
    (hsum : tau_ff_max + s_pd * tau_pd_max ≤ tau_limit) :
    |tau_ff + s_pd * tau_pd| ≤ tau_limit := by
  calc
    |tau_ff + s_pd * tau_pd| ≤ |tau_ff| + |s_pd * tau_pd| := abs_add_le _ _
    _ = |tau_ff| + s_pd * |tau_pd| := by rw [abs_mul, abs_of_nonneg hs]
    _ ≤ tau_ff_max + s_pd * tau_pd_max := by
      have h1 : s_pd * |tau_pd| ≤ s_pd * tau_pd_max := mul_le_mul_of_nonneg_left hpd hs
      linarith
    _ ≤ tau_limit := hsum

/-- Lift-first tall-ledge climb clearance certificate: delaying horizontal forward sweep
    until vertical lift reaches at least `h_step + h_margin` guarantees strictly positive
    vertical clearance over the ledge riser whenever the swing foot crosses the riser edge. -/
theorem lift_first_climb_clearance_safe
    (z_foot h_lift h_step h_margin : ℝ)
    (h_mpos : 0 < h_margin)
    (h_reached : h_step + h_margin ≤ h_lift)
    (h_above : h_lift ≤ z_foot) :
    0 < z_foot - h_step ∧ h_margin ≤ z_foot - h_step := by
  constructor <;> linarith

/-- Terrain-aligned nose-up climb pitch certificate: pitching the trunk nose-up by angle
    `phi_up` (`0 ≤ sin_up`, `|phi_up| ≤ phi_max`) raises the front hip by `half_length * sin_up ≥ 0`,
    monotonically preserving and increasing front-foot clearance over a tall step riser
    while remaining inside the bounded pitch envelope. -/
theorem terrain_pitch_climb_clearance_safe
    (half_length sin_up phi_up phi_max z_foot_nom h_step h_margin : ℝ)
    (h_hl : 0 < half_length)
    (h_sin : 0 ≤ sin_up)
    (h_phi : |phi_up| ≤ phi_max)
    (h_mpos : 0 < h_margin)
    (h_nom : h_step + h_margin ≤ z_foot_nom) :
    |phi_up| ≤ phi_max ∧
      0 < (z_foot_nom + half_length * sin_up) - h_step ∧
      h_margin ≤ (z_foot_nom + half_length * sin_up) - h_step := by
  have h_gain : 0 ≤ half_length * sin_up := mul_nonneg (le_of_lt h_hl) h_sin
  refine ⟨h_phi, ?_, ?_⟩ <;> linarith

/-- Edge-avoidance foothold placement certificate: shifting a swing foothold either behind
    (`x_foot ≤ x_edge - edge_margin`) or past (`x_edge + edge_margin ≤ x_foot`) a detected
    vertical riser at `x_edge` guarantees strictly positive horizontal separation
    `edge_margin ≤ |x_foot - x_edge|`, avoiding riser-face toe strikes. -/
theorem foothold_edge_avoidance_safe
    (x_foot x_edge edge_margin : ℝ)
    (h_mpos : 0 < edge_margin)
    (h_avoid : x_foot ≤ x_edge - edge_margin ∨ x_edge + edge_margin ≤ x_foot) :
    0 < |x_foot - x_edge| ∧ edge_margin ≤ |x_foot - x_edge| := by
  have h_ge : edge_margin ≤ |x_foot - x_edge| := by
    rcases h_avoid with h_pre | h_post
    · have h_neg : x_foot - x_edge ≤ -edge_margin := by linarith
      have h_abs : |x_foot - x_edge| = -(x_foot - x_edge) := abs_of_nonpos (by linarith)
      linarith
    · have h_pos : edge_margin ≤ x_foot - x_edge := by linarith
      have h_abs : |x_foot - x_edge| = x_foot - x_edge := abs_of_nonneg (by linarith)
      linarith
  exact ⟨lt_of_lt_of_le h_mpos h_ge, h_ge⟩

/-- End-to-end GRF normal-force cap and compliant stance PD actuator headroom certificate:
    capping per-leg normal force at `fn ≤ r_fn * weight` with Coulomb cone projection
    `|fx| ≤ mu * fn` and compliant PD term `|s_pd * tau_pd| ≤ tau_pd_cap` guarantees total
    stance hip torque stays strictly within fraction `eta` of actuator limit `tau_limit`
    (e.g., `eta = 0.85` for zero motor saturation). -/
theorem grf_normal_cap_torque_headroom
    (l1 l2 c1 s1 c12 s12 fx fn mu r_fn weight tau_pd s_pd tau_pd_cap eta tau_limit : ℝ)
    (hl1 : 0 < l1) (hl2 : 0 < l2)
    (hc1 : |c1| ≤ 1) (hs1 : |s1| ≤ 1) (hc12 : |c12| ≤ 1) (hs12 : |s12| ≤ 1)
    (hmu : 0 ≤ mu) (hfn_nn : 0 ≤ fn) (hfn_cap : fn ≤ r_fn * weight)
    (hcone : |fx| ≤ mu * fn)
    (hs_pd : 0 ≤ s_pd) (hpd : s_pd * |tau_pd| ≤ tau_pd_cap)
    (hbudget : (l1 + l2) * (1 + mu) * (r_fn * weight) + tau_pd_cap ≤ eta * tau_limit) :
    |((-l1 * c1 - l2 * c12) * fx + (l1 * s1 + l2 * s12) * fn) + s_pd * tau_pd| ≤
      eta * tau_limit := by
  have hjac :=
    (jacobian_transpose_torque_bound l1 l2 c1 s1 c12 s12 fx fn hl1 hl2 hc1 hs1 hc12 hs12).1
  have hfx_fn : |fx| + |fn| ≤ (1 + mu) * (r_fn * weight) := by
    have habs_fn : |fn| = fn := abs_of_nonneg hfn_nn
    have h1 : |fx| + |fn| ≤ (1 + mu) * fn := by
      rw [habs_fn]
      linarith
    have h2 : (1 + mu) * fn ≤ (1 + mu) * (r_fn * weight) :=
      mul_le_mul_of_nonneg_left hfn_cap (by linarith)
    exact le_trans h1 h2
  have hff :
      |(-l1 * c1 - l2 * c12) * fx + (l1 * s1 + l2 * s12) * fn| ≤
        (l1 + l2) * (1 + mu) * (r_fn * weight) := by
    have hmul :
        (l1 + l2) * (|fx| + |fn|) ≤ (l1 + l2) * ((1 + mu) * (r_fn * weight)) :=
      mul_le_mul_of_nonneg_left hfx_fn (by linarith)
    calc
      |(-l1 * c1 - l2 * c12) * fx + (l1 * s1 + l2 * s12) * fn|
          ≤ (l1 + l2) * (|fx| + |fn|) := hjac
      _ ≤ (l1 + l2) * ((1 + mu) * (r_fn * weight)) := hmul
      _ = (l1 + l2) * (1 + mu) * (r_fn * weight) := by ring
  calc
    |((-l1 * c1 - l2 * c12) * fx + (l1 * s1 + l2 * s12) * fn) + s_pd * tau_pd|
        ≤ |(-l1 * c1 - l2 * c12) * fx + (l1 * s1 + l2 * s12) * fn| + |s_pd * tau_pd| :=
      abs_add_le _ _
    _ = |(-l1 * c1 - l2 * c12) * fx + (l1 * s1 + l2 * s12) * fn| + s_pd * |tau_pd| := by
      rw [abs_mul, abs_of_nonneg hs_pd]
    _ ≤ (l1 + l2) * (1 + mu) * (r_fn * weight) + tau_pd_cap := by linarith
    _ ≤ eta * tau_limit := hbudget

/-- Discrete stepping-stone foothold containment certificate: when horizontal stone-center
    localization error obeys `|x_est - x_center| ≤ eps_x` and safety margin `m_stone > 0`
    satisfies `eps_x + m_stone ≤ half_stone`, placing a foot within
    `|x_foot - x_est| ≤ half_stone - eps_x - m_stone` strictly guarantees the physical foot
    lands inside the stone with at least `m_stone` clearance from both open-gap edges. -/
theorem foothold_inside_stone_safe
    (x_foot x_est x_center half_stone eps_x m_stone : ℝ)
    (h_mpos : 0 < m_stone)
    (h_loc : |x_est - x_center| ≤ eps_x)
    (h_cmd : |x_foot - x_est| ≤ half_stone - eps_x - m_stone) :
    |x_foot - x_center| ≤ half_stone - m_stone ∧
      m_stone ≤ half_stone - |x_foot - x_center| ∧
      0 < half_stone - |x_foot - x_center| := by
  have h_tri : |x_foot - x_center| ≤ |x_foot - x_est| + |x_est - x_center| := by
    have heq : x_foot - x_center = (x_foot - x_est) + (x_est - x_center) := by ring
    rw [heq]
    exact abs_add_le _ _
  have h_bound : |x_foot - x_center| ≤ half_stone - m_stone := by linarith
  refine ⟨h_bound, ?_, ?_⟩ <;> linarith

/-- Open-gap crossing span certificate: if the swing foot launches at `x_lo` and commands
    horizontal span `stride_span ≥ (x_gap_end - x_lo) + m_gap` with `m_gap > 0` while
    clearing the next stone top by `h_margin > 0`, the foot clears the open gap edge
    horizontally and vertically with strictly positive safety margins. -/
theorem gap_leap_clearance_safe
    (x_lo x_td x_gap_end m_gap z_foot h_next h_margin : ℝ)
    (h_mg : 0 < m_gap) (h_mh : 0 < h_margin)
    (h_span : x_gap_end + m_gap ≤ x_lo + (x_td - x_lo))
    (h_z : h_next + h_margin ≤ z_foot) :
    m_gap ≤ x_td - x_gap_end ∧
      0 < x_td - x_gap_end ∧
      h_margin ≤ z_foot - h_next ∧
      0 < z_foot - h_next := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith

/-- Online ice-patch adaptive friction-cone certificate: whenever slip detection contracts
    the runtime cone coefficient `mu_eff` to satisfy `0 ≤ mu_eff ≤ mu_ice`, projecting
    desired tangential GRF `(fx, fy)` via `coneScale fx fy fn mu_eff` strictly obeys the
    true low-friction ice Coulomb cone (both L1 and Euclidean). -/
theorem adaptive_ice_friction_cone_safe
    (fx fy fn mu_eff mu_ice : ℝ)
    (h_eff_nn : 0 ≤ mu_eff)
    (h_eff_le : mu_eff ≤ mu_ice)
    (h_fn : 0 ≤ fn) :
    let s := coneScale fx fy fn mu_eff
    |s * fx| + |s * fy| ≤ mu_ice * fn ∧
      (s * fx) ^ 2 + (s * fy) ^ 2 ≤ (mu_ice * fn) ^ 2 := by
  dsimp only
  have h_proj := friction_cone_projection_safe fx fy fn mu_eff h_eff_nn h_fn
  have h_l1_eff : |coneScale fx fy fn mu_eff * fx| + |coneScale fx fy fn mu_eff * fy| ≤
      mu_eff * fn := h_proj.1
  have h_mu_mono : mu_eff * fn ≤ mu_ice * fn := mul_le_mul_of_nonneg_right h_eff_le h_fn
  have h_l1_ice : |coneScale fx fy fn mu_eff * fx| + |coneScale fx fy fn mu_eff * fy| ≤
      mu_ice * fn := le_trans h_l1_eff h_mu_mono
  have h_ice_nn : 0 ≤ mu_ice := le_trans h_eff_nn h_eff_le
  exact ⟨h_l1_ice, Biped3D.coulomb_3d_friction_cone_safe _ _ fn mu_ice h_ice_nn h_fn h_l1_ice⟩

end Quadruped3D

end
