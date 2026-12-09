module

public import GCTAxioms
public import Axioms.Biped3D

/-!
# Closed-Loop 3D Perception-Locomotion (`Coupled3D`) Axioms

Connects `Verified-GCT` streaming 3D perception invariants (constant-memory ring
bank, floored anchor scale, spatial-grid RoPE) to a 12-DOF-leg free-floating 3D
walking biped (`hip_yaw`, `hip_roll`, `hip_pitch`, `knee`, `ankle_pitch`,
`ankle_roll`) traversing uneven 3D step terrain under yaw torque impulses,
lateral/sagittal pushes, cross-slope camber, elevation estimation error `ε_z`,
and mid-walk perception/IMU blackouts.
-/

@[expose] public section

namespace Coupled3D

open Biped3D
open GCTRobotics

/-- Elevation error normalized by a floored anchor scale `max(s_floor, a.s_val)`. -/
noncomputable def flooredElevationError (raw_z_err s_floor : ℝ) (a : AnchorScale) : ℝ :=
  raw_z_err / max s_floor a.s_val

/-- Bounded compact ring-bank KV token count for constant-memory 3D streaming perception. -/
def ringBankKV (s : GCAState) (k_win bank_cap : ℕ) : ℕ :=
  (s.n_anchor + k_win) * s.m_tokens + min (s.c_compact * s.t_step) bank_cap

/-- Floored anchor scale bounds perceived step-elevation error: whenever `s_floor > 0`
    and raw depth-to-elevation residual `raw_z_err ≥ 0`, the effective elevation error
    `flooredElevationError raw_z_err s_floor a` never exceeds `raw_z_err / s_floor`. -/
theorem floored_scale_elevation_error_bound
    (raw_z_err s_floor : ℝ) (a : AnchorScale)
    (h_err : 0 ≤ raw_z_err) (h_floor : 0 < s_floor) :
    flooredElevationError raw_z_err s_floor a ≤ raw_z_err / s_floor := by
  unfold flooredElevationError
  have h_le : s_floor ≤ max s_floor a.s_val := le_max_left s_floor a.s_val
  have h_max_pos : 0 < max s_floor a.s_val := lt_of_lt_of_le h_floor h_le
  rw [div_le_div_iff₀ h_max_pos h_floor]
  exact mul_le_mul_of_nonneg_left h_le h_err

/-- Worst-case vertical foot-to-ledge clearance when true step height is `h_step`,
    nominal swing apex height is `h_clear`, and elevation perception error is `eps_z`. -/
def effectiveStepClearance (h_clear h_step eps_z : ℝ) : ℝ :=
  h_clear - (h_step + eps_z)

/-- Toe-stub prevention certificate: if the commanded swing clearance adds a safety margin
    `h_margin > 0` above perceived step height `h_est` (`|h_est - h_step| ≤ eps_z`),
    namely `h_clear ≥ h_est + eps_z + h_margin`, then true physical clearance above
    the ledge `h_clear - h_step` is strictly at least `h_margin > 0`. -/
theorem step_clearance_prevents_toe_stub
    (h_clear h_step h_est eps_z h_margin : ℝ)
    (h_perc : |h_est - h_step| ≤ eps_z)
    (h_cmd : h_est + eps_z + h_margin ≤ h_clear)
    (h_mpos : 0 < h_margin) :
    0 < h_clear - h_step ∧ h_margin ≤ h_clear - h_step := by
  have h_abs : -(h_est - h_step) ≤ eps_z := (abs_le.mp h_perc).1 |> fun h => by linarith
  have h_lb : h_step - eps_z ≤ h_est := by linarith
  have h_gap : h_margin ≤ h_clear - h_step := by linarith
  exact ⟨lt_of_lt_of_le h_mpos h_gap, h_gap⟩

/-- Coupled 3-axis (roll, pitch, yaw) adaptive drift-torque uniform cap: scheduling all
    three rotational stiffnesses via `Coupled.adaptiveGain` caps total L1 drift torque
    strictly below `kp_roll / β_roll + kp_pitch / β_pitch + kp_yaw / β_yaw`. -/
theorem adaptive_3d_roll_pitch_yaw_torque_cap
    (kp_roll beta_roll eps_roll kp_pitch beta_pitch eps_pitch kp_yaw beta_yaw eps_yaw : ℝ)
    (h_kpr : 0 < kp_roll) (h_br : 0 < beta_roll) (h_er : 0 ≤ eps_roll)
    (h_kpp : 0 < kp_pitch) (h_bp : 0 < beta_pitch) (h_ep : 0 ≤ eps_pitch)
    (h_kpy : 0 < kp_yaw) (h_by : 0 < beta_yaw) (h_ey : 0 ≤ eps_yaw) :
    Coupled.adaptiveGain kp_roll beta_roll eps_roll * eps_roll +
      Coupled.adaptiveGain kp_pitch beta_pitch eps_pitch * eps_pitch +
      Coupled.adaptiveGain kp_yaw beta_yaw eps_yaw * eps_yaw <
      kp_roll / beta_roll + kp_pitch / beta_pitch + kp_yaw / beta_yaw := by
  have hrp := adaptive_3d_roll_pitch_torque_cap
    kp_roll beta_roll eps_roll kp_pitch beta_pitch eps_pitch
    h_kpr h_br h_er h_kpp h_bp h_ep
  have hy := Coupled.adaptive_drift_torque_uniform_bound
    kp_yaw beta_yaw eps_yaw h_kpy h_by h_ey
  linarith

/-- Full 3-axis passive blackout damping across roll, pitch, and yaw joints strictly
    dissipates rotational kinetic energy (nonpositive total mechanical power). -/
theorem passive_3axis_blackout_dissipates
    (c_roll c_pitch c_yaw dq_roll dq_pitch dq_yaw : ℝ)
    (h_cr : 0 ≤ c_roll) (h_cp : 0 ≤ c_pitch) (h_cy : 0 ≤ c_yaw) :
    (-c_roll * dq_roll) * dq_roll +
      (-c_pitch * dq_pitch) * dq_pitch +
      (-c_yaw * dq_yaw) * dq_yaw ≤ 0 := by
  have hrp := passive_3d_blackout_dissipates c_roll c_pitch dq_roll dq_pitch h_cr h_cp
  have hy : 0 ≤ c_yaw * dq_yaw ^ 2 := mul_nonneg h_cy (sq_nonneg dq_yaw)
  nlinarith

/-- Yaw-axis passive blackout damping respects yaw actuator saturation `tau_yaw_max`. -/
theorem yaw_blackout_envelope_safe (c_yaw dq_yaw tau_yaw_max : ℝ)
    (h_c : 0 ≤ c_yaw) (h_bound : c_yaw * |dq_yaw| ≤ tau_yaw_max) :
    |-c_yaw * dq_yaw| ≤ tau_yaw_max :=
  blackout_passive_envelope_safe c_yaw dq_yaw tau_yaw_max h_c h_bound

/-- Torsional-translational 3D foot traction cone: when horizontal shear `|fx| + |fy|`
    plus normalized yaw torque `|tau_z| / r_eff` stays within `mu * fn`, both the
    3D linear Coulomb cone and torsional spin-out bound hold simultaneously. -/
theorem yaw_friction_torque_cone_safe
    (fx fy tau_z r_eff fn mu : ℝ)
    (h_r : 0 < r_eff) (h_mu : 0 ≤ mu) (h_fn : 0 ≤ fn)
    (h_comb : |fx| + |fy| + |tau_z| / r_eff ≤ mu * fn) :
    fx ^ 2 + fy ^ 2 ≤ (mu * fn) ^ 2 ∧ |tau_z| ≤ r_eff * (mu * fn) := by
  have h_tau_div_nonneg : 0 ≤ |tau_z| / r_eff := div_nonneg (abs_nonneg tau_z) (le_of_lt h_r)
  have h_l1 : |fx| + |fy| ≤ mu * fn := by linarith
  have h_cone := coulomb_3d_friction_cone_safe fx fy fn mu h_mu h_fn h_l1
  have h_tau_div_le : |tau_z| / r_eff ≤ mu * fn := by
    have h_abs_nonneg : 0 ≤ |fx| + |fy| := add_nonneg (abs_nonneg fx) (abs_nonneg fy)
    linarith
  have h_tau_le : |tau_z| ≤ r_eff * (mu * fn) := by
    rw [div_le_iff₀ h_r] at h_tau_div_le
    linarith
  exact ⟨h_cone, h_tau_le⟩

/-- World-corridor forward progress lower bound: if average body-frame forward speed
    obeys `v_fwd ≥ v_min ≥ 0` and heading projection obeys `cos_yaw ≥ c_min ≥ 0` over
    horizon `T ≥ 0`, then net forward progress along `+X` is at least `c_min * v_min * T`. -/
theorem forward_stride_progress_lower_bound
    (v_fwd v_min cos_yaw c_min T : ℝ)
    (h_vmin : 0 ≤ v_min) (h_cmin : 0 ≤ c_min) (h_T : 0 ≤ T)
    (h_v : v_min ≤ v_fwd) (h_c : c_min ≤ cos_yaw) :
    c_min * v_min * T ≤ cos_yaw * v_fwd * T := by
  have h_cv : c_min * v_min ≤ cos_yaw * v_fwd :=
    mul_le_mul h_c h_v h_vmin (le_trans h_cmin h_c)
  exact mul_le_mul_of_nonneg_right h_cv h_T

/-- Uneven-terrain 3D stride Lyapunov contraction: if total 3D energy
    `V(k) = V_sag(k) + V_lat(k) + V_yaw(k)` contracts across stance (`α`) and uneven
    step touchdown (`γ`), then `V(k) ≤ (α * γ)^k * V(0)` for all strides `k : ℕ`. -/
theorem coupled3d_uneven_poincare_contraction
    (V_sag V_lat V_yaw V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha) (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * (V_sag k + V_lat k + V_yaw k))
    (h_impact : ∀ k : ℕ, V_sag (k + 1) + V_lat (k + 1) + V_yaw (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V_sag k + V_lat k + V_yaw k ≤
      (alpha * gamma) ^ k * (V_sag 0 + V_lat 0 + V_yaw 0) := by
  exact Biped3Link.hzd_biped_exponential_stability
    (fun k => V_sag k + V_lat k + V_yaw k) V_pre alpha gamma h_alpha h_gamma h_stance h_impact

/-- Constant-memory ring-bank perception latency certificate: under `ringBankKV`,
    per-frame perception inference latency scaled by per-token cost `c_tok ≥ 0` stays
    uniformly bounded for every walk frame `t : ℕ`, preventing control-loop overrun on
    long 3D traverses. -/
theorem ring_bank_bounded_perception_latency
    (s : GCAState) (k_win bank_cap : ℕ) (c_tok : ℝ) (h_c : 0 ≤ c_tok) :
    ∀ t : ℕ,
      c_tok * (ringBankKV { s with t_step := t } k_win bank_cap : ℝ) ≤
        c_tok * (((s.n_anchor + k_win) * s.m_tokens + bank_cap : ℕ) : ℝ) := by
  intro t
  have h_nat : ringBankKV { s with t_step := t } k_win bank_cap ≤
      (s.n_anchor + k_win) * s.m_tokens + bank_cap := by
    unfold ringBankKV
    dsimp only
    have h_min : min (s.c_compact * t) bank_cap ≤ bank_cap := min_le_right _ _
    omega
  have h_real :
      (ringBankKV { s with t_step := t } k_win bank_cap : ℝ) ≤
        (((s.n_anchor + k_win) * s.m_tokens + bank_cap : ℕ) : ℝ) := by
    exact_mod_cast h_nat
  exact mul_le_mul_of_nonneg_left h_real h_c

end Coupled3D

end
