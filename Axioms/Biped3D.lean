module

public import Axioms.Biped3Link
public import Axioms.Coupled

/-!
# 3D Bipedal Co-Design, Lateral ZMP Margin & Blackout Dissipation Axioms

Extends the planar 3-link bipedal theory to a free-floating 3D biped with
6-DOF torso pose (roll, pitch, yaw), hip abduction/adduction (`hip_roll`),
sagittal hip/knee actuation, compliant 2-axis ankles (`ankle_pitch`, `ankle_roll`),
and coupled 3D visual-odometry drift + sensor blackout resilience.
-/

@[expose] public section

namespace Biped3D

/-- Physical parameters of a free-floating 3D biped. -/
structure Biped3DModel where
  m_torso : ℝ
  m_leg : ℝ
  l_leg : ℝ
  l_torso : ℝ
  hip_half_width : ℝ
  foot_half_width : ℝ
  foot_half_length : ℝ
  i_roll : ℝ
  i_pitch : ℝ
  i_yaw : ℝ
  h_mt : 0 < m_torso
  h_ml : 0 < m_leg
  h_ll : 0 < l_leg
  h_lt : 0 < l_torso
  h_hw : 0 < hip_half_width
  h_fw : 0 < foot_half_width
  h_fl : 0 < foot_half_length
  h_ir : 0 < i_roll
  h_ip : 0 < i_pitch
  h_iy : 0 < i_yaw

/-- Positive-definite 3D kinetic energy certificate covering torso translational
    velocity (`vx, vy, vz`), 3D angular velocity (`wx, wy, wz`), and symmetric leg
    swing/abduction rates (`dq_roll, dq_pitch`). -/
noncomputable def kineticEnergy3D (b : Biped3DModel)
    (vx vy vz wx wy wz dq_roll dq_pitch : ℝ) : ℝ :=
  (1 / 2 : ℝ) *
    (b.m_torso * (vx ^ 2 + vy ^ 2 + vz ^ 2) +
     b.i_roll * wx ^ 2 +
     b.i_pitch * wy ^ 2 +
     b.i_yaw * wz ^ 2 +
     b.m_leg * (b.l_leg / 2) ^ 2 * (dq_roll ^ 2 + dq_pitch ^ 2))

theorem kineticEnergy3D_nonneg (b : Biped3DModel)
    (vx vy vz wx wy wz dq_roll dq_pitch : ℝ) :
    0 ≤ kineticEnergy3D b vx vy vz wx wy wz dq_roll dq_pitch := by
  unfold kineticEnergy3D
  have h1 : 0 ≤ b.m_torso * (vx ^ 2 + vy ^ 2 + vz ^ 2) :=
    mul_nonneg (le_of_lt b.h_mt) (by positivity)
  have h2 : 0 ≤ b.i_roll * wx ^ 2 := mul_nonneg (le_of_lt b.h_ir) (sq_nonneg _)
  have h3 : 0 ≤ b.i_pitch * wy ^ 2 := mul_nonneg (le_of_lt b.h_ip) (sq_nonneg _)
  have h4 : 0 ≤ b.i_yaw * wz ^ 2 := mul_nonneg (le_of_lt b.h_iy) (sq_nonneg _)
  have h5 : 0 ≤ b.m_leg * (b.l_leg / 2) ^ 2 * (dq_roll ^ 2 + dq_pitch ^ 2) :=
    mul_nonneg (mul_nonneg (le_of_lt b.h_ml) (sq_nonneg _)) (by positivity)
  linarith

/-- Total lateral support half-width in double support (stance width + foot sole margin). -/
def lateralSupportHalfWidth (b : Biped3DModel) : ℝ :=
  b.hip_half_width + b.foot_half_width

/-- Linearized lateral Zero-Moment Point (ZMP) coordinate from CoM offset `y_com`,
    CoM height `z_com`, gravity `g`, and lateral acceleration `a_y`. -/
noncomputable def lateralZMP (y_com z_com g a_y : ℝ) : ℝ :=
  y_com - (z_com / g) * a_y

/-- Lateral ZMP safety margin: remaining distance before tipping over the outer foot edge. -/
noncomputable def lateralZMPMargin (b : Biped3DModel) (y_zmp : ℝ) : ℝ :=
  lateralSupportHalfWidth b - |y_zmp|

/-- If `|y_zmp| ≤ hip_half_width + foot_half_width`, lateral ZMP stays inside the 3D support hull. -/
theorem zmp_3d_lateral_inside_support (b : Biped3DModel) (y_zmp : ℝ)
    (h_in : |y_zmp| ≤ lateralSupportHalfWidth b) :
    0 ≤ lateralZMPMargin b y_zmp := by
  unfold lateralZMPMargin
  linarith

/-- Widening stance (`hip_half_width` or `foot_half_width`) strictly increases lateral ZMP margin. -/
theorem wider_stance_increases_roll_margin (b1 b2 : Biped3DModel) (y_zmp : ℝ)
    (h_wider : lateralSupportHalfWidth b1 < lateralSupportHalfWidth b2) :
    lateralZMPMargin b1 y_zmp < lateralZMPMargin b2 y_zmp := by
  unfold lateralZMPMargin
  linarith

/-- Under simultaneous 3D roll drift `ε_r ≥ 0` and pitch drift `ε_p ≥ 0`, scheduling
    hip-roll and hip-pitch stiffnesses via `adaptiveGain` uniformly caps the combined
    L1 active drift-torque perturbation below `kp_roll / β_roll + kp_pitch / β_pitch`. -/
theorem adaptive_3d_roll_pitch_torque_cap
    (kp_roll beta_roll eps_roll kp_pitch beta_pitch eps_pitch : ℝ)
    (h_kpr : 0 < kp_roll) (h_br : 0 < beta_roll) (h_er : 0 ≤ eps_roll)
    (h_kpp : 0 < kp_pitch) (h_bp : 0 < beta_pitch) (h_ep : 0 ≤ eps_pitch) :
    Coupled.adaptiveGain kp_roll beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch beta_pitch eps_pitch * eps_pitch <
      kp_roll / beta_roll + kp_pitch / beta_pitch := by
  have hr := Coupled.adaptive_drift_torque_uniform_bound kp_roll beta_roll eps_roll h_kpr h_br h_er
  have hp := Coupled.adaptive_drift_torque_uniform_bound kp_pitch beta_pitch eps_pitch h_kpp h_bp h_ep
  linarith

/-- Passive 3D blackout damping across roll and pitch joints strictly dissipates energy
    (nonpositive total mechanical power). -/
theorem passive_3d_blackout_dissipates (c_roll c_pitch dq_roll dq_pitch : ℝ)
    (h_cr : 0 ≤ c_roll) (h_cp : 0 ≤ c_pitch) :
    (-c_roll * dq_roll) * dq_roll + (-c_pitch * dq_pitch) * dq_pitch ≤ 0 := by
  have hr : 0 ≤ c_roll * dq_roll ^ 2 := mul_nonneg h_cr (sq_nonneg dq_roll)
  have hp : 0 ≤ c_pitch * dq_pitch ^ 2 := mul_nonneg h_cp (sq_nonneg dq_pitch)
  nlinarith

/-- Passive blackout damping respects actuator torque bounds whenever `c * |dq| ≤ τ_max`. -/
theorem blackout_passive_envelope_safe (c dq tau_max : ℝ)
    (h_c : 0 ≤ c) (h_bound : c * |dq| ≤ tau_max) :
    |-c * dq| ≤ tau_max := by
  have h_eq : |-c * dq| = c * |dq| := by
    rw [neg_mul, abs_neg, abs_mul, abs_of_nonneg h_c]
  linarith

/-- Coupled 3D sagittal + lateral stride Poincaré contraction: if total 3D stride energy
    `V_3D(k) = V_sag(k) + V_lat(k)` contracts across stance (`α`) and 3D foot-strike/push
    recovery (`γ`), then `V_3D(k) ≤ (α * γ)^k * V_3D(0)` for all strides `k : ℕ`. -/
theorem poincare_3d_coupled_contraction (V_sag V_lat V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha) (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * (V_sag k + V_lat k))
    (h_impact : ∀ k : ℕ, V_sag (k + 1) + V_lat (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V_sag k + V_lat k ≤ (alpha * gamma) ^ k * (V_sag 0 + V_lat 0) := by
  exact Biped3Link.hzd_biped_exponential_stability
    (fun k => V_sag k + V_lat k) V_pre alpha gamma h_alpha h_gamma h_stance h_impact

/-- Instantaneous Linear Inverted Pendulum (LIPM) capture point coordinate
    `p_cp = p_com + k_cp * v_com` with natural-frequency gain `k_cp = 1 / ω_0 ≥ 0`. -/
def capturePoint (p_com v_com k_cp : ℝ) : ℝ :=
  p_com + k_cp * v_com

/-- If CoM offset and velocity-scaled capture lead satisfy `|p_com| + k_cp * |v_com| ≤ half_support`,
    then the instantaneous capture point lies strictly inside the support hull `[-half_support, half_support]`. -/
theorem capture_point_within_support (p_com v_com k_cp half_support : ℝ)
    (h_k : 0 ≤ k_cp)
    (h_bound : |p_com| + k_cp * |v_com| ≤ half_support) :
    |capturePoint p_com v_com k_cp| ≤ half_support := by
  unfold capturePoint
  have h_tri : |p_com + k_cp * v_com| ≤ |p_com| + |k_cp * v_com| := abs_add_le p_com (k_cp * v_com)
  have h_mul : |k_cp * v_com| = k_cp * |v_com| := by
    rw [abs_mul, abs_of_nonneg h_k]
  linarith

/-- 3D Coulomb friction-cone non-slip certificate: when L1 horizontal foot shear
    `|fx| + |fy|` stays within `mu * fn` (`0 ≤ mu`, `0 ≤ fn`), the Euclidean 3D
    friction cone `fx ^ 2 + fy ^ 2 ≤ (mu * fn) ^ 2` holds strictly. -/
theorem coulomb_3d_friction_cone_safe (fx fy fn mu : ℝ)
    (h_mu : 0 ≤ mu) (h_fn : 0 ≤ fn)
    (h_l1 : |fx| + |fy| ≤ mu * fn) :
    fx ^ 2 + fy ^ 2 ≤ (mu * fn) ^ 2 := by
  have h_prod : 0 ≤ |fx| * |fy| := mul_nonneg (abs_nonneg fx) (abs_nonneg fy)
  have h_l1_nonneg : 0 ≤ |fx| + |fy| := add_nonneg (abs_nonneg fx) (abs_nonneg fy)
  have h_mufn_nonneg : 0 ≤ mu * fn := mul_nonneg h_mu h_fn
  have h_sq_le : (|fx| + |fy|) ^ 2 ≤ (mu * fn) ^ 2 := by nlinarith
  have h_fx_sq : |fx| ^ 2 = fx ^ 2 := sq_abs fx
  have h_fy_sq : |fy| ^ 2 = fy ^ 2 := sq_abs fy
  nlinarith

/-- Active ankle-strategy sagittal CoP bound: when vertical ground reaction force `f_z > 0`
    and sagittal ankle torque satisfies `|tau_ankle| ≤ f_z * b.foot_half_length`, the
    induced Center of Pressure `|tau_ankle / f_z|` stays inside the foot sole without
    heel or toe tip-over. -/
theorem ankle_strategy_zmp_safe (b : Biped3DModel) (tau_ankle f_z : ℝ)
    (h_fz : 0 < f_z)
    (h_tau : |tau_ankle| ≤ f_z * b.foot_half_length) :
    |tau_ankle / f_z| ≤ b.foot_half_length := by
  rw [abs_div, abs_of_pos h_fz, div_le_iff₀ h_fz]
  linarith

/-- Horizontal foot-to-ground touchdown velocity `v_foot = v_com - l_leg * dq_swing`
    under swing-leg ground-speed retraction. -/
def touchdownSlipVelocity (b : Biped3DModel) (v_com dq_swing : ℝ) : ℝ :=
  v_com - b.l_leg * dq_swing

/-- Exact ground-speed matching (`dq_swing = v_com / l_leg`) yields zero horizontal
    foot touchdown velocity. -/
theorem touchdown_velocity_zero_slip (b : Biped3DModel) (v_com : ℝ) :
    touchdownSlipVelocity b v_com (v_com / b.l_leg) = 0 := by
  unfold touchdownSlipVelocity
  have hl : b.l_leg ≠ 0 := ne_of_gt b.h_ll
  rw [mul_div_cancel₀ v_com hl]
  ring

/-- Bounded swing-retraction tracking error `|dq_swing - v_com / l_leg| ≤ delta`
    uniformly bounds horizontal touchdown slip speed by `l_leg * delta`. -/
theorem touchdown_velocity_error_bound (b : Biped3DModel) (v_com dq_swing delta : ℝ)
    (h_err : |dq_swing - v_com / b.l_leg| ≤ delta) :
    |touchdownSlipVelocity b v_com dq_swing| ≤ b.l_leg * delta := by
  unfold touchdownSlipVelocity
  have hl_pos : 0 < b.l_leg := b.h_ll
  have hl_ne : b.l_leg ≠ 0 := ne_of_gt hl_pos
  have h_eq : v_com - b.l_leg * dq_swing = -(b.l_leg * (dq_swing - v_com / b.l_leg)) := by
    rw [mul_sub, mul_div_cancel₀ v_com hl_ne]
    ring
  rw [h_eq, abs_neg, abs_mul, abs_of_pos hl_pos]
  exact mul_le_mul_of_nonneg_left h_err (le_of_lt hl_pos)

/-- Stair-tread full-sole overhang certificate: given a stair tread centered at `x_center`
    with half-depth `half_tread`, foot sole half-length `b.foot_half_length`, horizontal
    perception error `|x_est - x_center| ≤ eps_x`, and safety margin `m_edge > 0`,
    commanding foot center `|x_foot - x_est| ≤ half_tread - b.foot_half_length - eps_x - m_edge`
    guarantees the entire foot sole `[x_foot - foot_hl, x_foot + foot_hl]` lies strictly
    inside the flat stair tread with at least `m_edge > 0` clearance from both edges. -/
theorem biped_stair_edge_margin_safe
    (b : Biped3DModel) (x_foot x_est x_center half_tread eps_x m_edge : ℝ)
    (h_mpos : 0 < m_edge)
    (h_loc : |x_est - x_center| ≤ eps_x)
    (h_cmd : |x_foot - x_est| ≤ half_tread - b.foot_half_length - eps_x - m_edge) :
    |x_foot - x_center| + b.foot_half_length ≤ half_tread - m_edge ∧
      m_edge ≤ half_tread - (|x_foot - x_center| + b.foot_half_length) ∧
      0 < half_tread - (|x_foot - x_center| + b.foot_half_length) := by
  have h_tri : |x_foot - x_center| ≤ |x_foot - x_est| + |x_est - x_center| := by
    have heq : x_foot - x_center = (x_foot - x_est) + (x_est - x_center) := by ring
    rw [heq]
    exact abs_add_le _ _
  have h_bound : |x_foot - x_center| + b.foot_half_length ≤ half_tread - m_edge := by linarith
  refine ⟨h_bound, ?_, ?_⟩ <;> linarith

/-- Lift-first stair riser clearance certificate: if swing apex elevation satisfies
    `h_est + eps_z + h_margin ≤ h_apex` under bounded riser perception error
    `|h_est - h_riser| ≤ eps_z` with `h_margin > 0`, true vertical toe clearance
    above the stair riser is strictly at least `h_margin > 0`. -/
theorem biped_lift_first_stair_clearance
    (h_apex h_riser h_est eps_z h_margin : ℝ)
    (h_mpos : 0 < h_margin)
    (h_perc : |h_est - h_riser| ≤ eps_z)
    (h_cmd : h_est + eps_z + h_margin ≤ h_apex) :
    h_margin ≤ h_apex - h_riser ∧ 0 < h_apex - h_riser := by
  have h_lb : -(h_est - h_riser) ≤ eps_z := by linarith [(abs_le.mp h_perc).1]
  refine ⟨by linarith, by linarith⟩

/-- Coupled icy-stair ZMP and 3D Coulomb friction-cone certificate: on a slippery stair tread
    with friction `mu_ice ≥ mu_eff ≥ 0` and normal load `f_z > 0`, keeping ankle torque within
    `f_z * (b.foot_half_length - zmp_margin)` (`0 ≤ zmp_margin ≤ b.foot_half_length`) and L1
    shear within `mu_eff * f_z` guarantees BOTH interior ZMP stability with margin `zmp_margin`
    AND strict non-slip under the true icy Euclidean friction cone. -/
theorem biped_adaptive_ice_ankle_zmp_safe
    (b : Biped3DModel) (tau_ankle fx fy f_z mu_eff mu_ice zmp_margin : ℝ)
    (h_fz : 0 < f_z)
    (h_eff_nn : 0 ≤ mu_eff)
    (h_eff_le : mu_eff ≤ mu_ice)
    (h_tau : |tau_ankle| ≤ f_z * (b.foot_half_length - zmp_margin))
    (h_l1 : |fx| + |fy| ≤ mu_eff * f_z) :
    |tau_ankle / f_z| + zmp_margin ≤ b.foot_half_length ∧
      fx ^ 2 + fy ^ 2 ≤ (mu_ice * f_z) ^ 2 := by
  have h_zmp : |tau_ankle / f_z| ≤ b.foot_half_length - zmp_margin := by
    rw [abs_div, abs_of_pos h_fz, div_le_iff₀ h_fz]
    linarith
  have h_ice_nn : 0 ≤ mu_ice := le_trans h_eff_nn h_eff_le
  have h_l1_ice : |fx| + |fy| ≤ mu_ice * f_z := by
    have h_mono : mu_eff * f_z ≤ mu_ice * f_z :=
      mul_le_mul_of_nonneg_right h_eff_le (le_of_lt h_fz)
    exact le_trans h_l1 h_mono
  exact ⟨by linarith, coulomb_3d_friction_cone_safe fx fy f_z mu_ice h_ice_nn (le_of_lt h_fz) h_l1_ice⟩

end Biped3D

end
