module

public import Axioms.Quadruped3D

@[expose] public section

namespace VerifiedShield

open Quadruped3D

/-- Box projection onto `[lo, hi]`. -/
def clip (x lo hi : ℝ) : ℝ := max lo (min hi x)

/-- Rate-limited and torque-saturated actuator safety filter applied to raw neural torque `tau_nn`. -/
def rateSatShield (tau_prev tau_nn dtau_max tau_max : ℝ) : ℝ :=
  clip (tau_prev + clip (tau_nn - tau_prev) (-dtau_max) dtau_max) (-tau_max) tau_max

/-- Perception-health gated neural torque blend with passive joint damping. -/
def gatedNeuralTorque (alpha c_d tau_nn dq : ℝ) : ℝ :=
  alpha * tau_nn - c_d * dq

lemma clip_bounds (x lo hi : ℝ) (h : lo ≤ hi) :
    lo ≤ clip x lo hi ∧ clip x lo hi ≤ hi := by
  unfold clip
  constructor
  · exact le_max_left _ _
  · exact max_le h (min_le_left _ _)

lemma clip_sym_abs (x b : ℝ) (hb : 0 ≤ b) : |clip x (-b) b| ≤ b := by
  have h := clip_bounds x (-b) b (by linarith)
  exact abs_le.mpr ⟨h.1, h.2⟩

lemma clip_eq_self (x lo hi : ℝ) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clip x lo hi = x := by
  unfold clip
  rw [min_eq_right hhi, max_eq_right hlo]

/-- Projection onto `[lo, hi]` is minimally invasive: no safe `v ∈ [lo, hi]` is closer to `x`. -/
lemma clip_minimal_intervention (x lo hi v : ℝ) (hv_lo : lo ≤ v) (hv_hi : v ≤ hi) :
    |clip x lo hi - x| ≤ |v - x| := by
  unfold clip
  rcases le_total x lo with hxl | hxl
  · have hmin : min hi x = x := min_eq_right (le_trans hxl (le_trans hv_lo hv_hi))
    rw [hmin, max_eq_left hxl]
    rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]
    linarith
  · rcases le_total x hi with hxh | hxh
    · rw [min_eq_right hxh, max_eq_right hxl, sub_self, abs_zero]
      exact abs_nonneg _
    · rw [min_eq_left hxh, max_eq_right (le_trans hv_lo hv_hi)]
      rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]
      linarith

/-- Theorem 1 (Minimal Intervention & Optimality of Symmetric Box Shield):
    Projecting a raw neural command `u_nn` onto `[-u_max, u_max]` guarantees hard safety,
    passes already-safe neural commands through unmodified, and minimizes `|u_safe - u_nn|`
    over all safe commands `|v| ≤ u_max`. -/
theorem shield_minimal_intervention_box (u_nn u_max : ℝ) (hu : 0 ≤ u_max) :
    |clip u_nn (-u_max) u_max| ≤ u_max ∧
      (|u_nn| ≤ u_max → clip u_nn (-u_max) u_max = u_nn) ∧
      (∀ v : ℝ, |v| ≤ u_max → |clip u_nn (-u_max) u_max - u_nn| ≤ |v - u_nn|) := by
  refine ⟨clip_sym_abs u_nn u_max hu, ?_, ?_⟩
  · intro hsafe
    have hb := abs_le.mp hsafe
    exact clip_eq_self u_nn (-u_max) u_max hb.1 hb.2
  · intro v hv
    have hvb := abs_le.mp hv
    exact clip_minimal_intervention u_nn (-u_max) u_max v hvb.1 hvb.2

/-- Theorem 2 (Actuator Rate-Limit & Saturation Invariant for Arbitrary Neural Spikes):
    For any raw neural torque command `tau_nn ∈ ℝ` (even an unbounded OOD hallucination spike),
    whenever `|tau_prev| ≤ tau_max`, `rateSatShield` enforces BOTH hard torque saturation
    `|tau_out| ≤ tau_max` AND slew-rate continuity `|tau_out - tau_prev| ≤ dtau_max`. -/
theorem shield_rate_and_saturation_safe
    (tau_prev tau_nn dtau_max tau_max : ℝ)
    (h_dtau : 0 ≤ dtau_max)
    (h_tmax : 0 ≤ tau_max)
    (h_prev : |tau_prev| ≤ tau_max) :
    |rateSatShield tau_prev tau_nn dtau_max tau_max| ≤ tau_max ∧
      |rateSatShield tau_prev tau_nn dtau_max tau_max - tau_prev| ≤ dtau_max := by
  unfold rateSatShield
  set delta := clip (tau_nn - tau_prev) (-dtau_max) dtau_max
  set u_step := tau_prev + delta
  have h_delta : |delta| ≤ dtau_max := clip_sym_abs (tau_nn - tau_prev) dtau_max h_dtau
  have h_sat : |clip u_step (-tau_max) tau_max| ≤ tau_max :=
    clip_sym_abs u_step tau_max h_tmax
  refine ⟨h_sat, ?_⟩
  have hpb := abs_le.mp h_prev
  have hdb := abs_le.mp h_delta
  have h_step_diff : u_step - tau_prev = delta := by ring
  have h_clip_close : |clip u_step (-tau_max) tau_max - tau_prev| ≤ |u_step - tau_prev| := by
    unfold clip
    rcases le_total u_step (-tau_max) with hlo | hlo
    · have hmin : min tau_max u_step = u_step := min_eq_right (by linarith)
      rw [hmin, max_eq_left hlo]
      rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]
      linarith
    · rcases le_total u_step tau_max with hhi | hhi
      · rw [min_eq_right hhi, max_eq_right hlo]
      · rw [min_eq_left hhi, max_eq_right (by linarith)]
        rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]
        linarith
  calc
    |clip u_step (-tau_max) tau_max - tau_prev| ≤ |u_step - tau_prev| := h_clip_close
    _ = |delta| := by rw [h_step_diff]
    _ ≤ dtau_max := h_delta

/-- Theorem 3 (Universal Friction-Cone Invariant for Trust-Region + Cone-Shielded Neural GRFs):
    For any arbitrary neural tangential force command `(fx_nn, fy_nn) ∈ ℝ²`, applying trust-region
    clipping around `(fx_nom, fy_nom)` followed by adaptive `coneScale` projection with
    `0 ≤ mu_eff ≤ mu_surface` strictly enforces both the L1 and Euclidean surface Coulomb cones,
    while passing already-safe in-trust-region neural commands through unmodified. -/
theorem shield_neural_grf_cone_invariant
    (fx_nom fy_nom fx_nn fy_nn fn r_trust mu_eff mu_surface : ℝ)
    (h_eff_nn : 0 ≤ mu_eff)
    (h_eff_le : mu_eff ≤ mu_surface)
    (h_fn : 0 ≤ fn) :
    let fx_tr := fx_nom + clip (fx_nn - fx_nom) (-r_trust) r_trust
    let fy_tr := fy_nom + clip (fy_nn - fy_nom) (-r_trust) r_trust
    let s := coneScale fx_tr fy_tr fn mu_eff
    (|s * fx_tr| + |s * fy_tr| ≤ mu_surface * fn ∧
      (s * fx_tr) ^ 2 + (s * fy_tr) ^ 2 ≤ (mu_surface * fn) ^ 2) ∧
    (|fx_nn - fx_nom| ≤ r_trust → |fy_nn - fy_nom| ≤ r_trust →
      |fx_nn| + |fy_nn| ≤ mu_eff * fn →
      s * fx_tr = fx_nn ∧ s * fy_tr = fy_nn) := by
  dsimp only
  set fx_tr := fx_nom + clip (fx_nn - fx_nom) (-r_trust) r_trust
  set fy_tr := fy_nom + clip (fy_nn - fy_nom) (-r_trust) r_trust
  have h_cone := adaptive_ice_friction_cone_safe fx_tr fy_tr fn mu_eff mu_surface h_eff_nn h_eff_le h_fn
  refine ⟨h_cone, ?_⟩
  intro hrx hry h_in_cone
  have hbx := abs_le.mp hrx
  have hby := abs_le.mp hry
  have hfx_eq : fx_tr = fx_nn := by
    change fx_nom + clip (fx_nn - fx_nom) (-r_trust) r_trust = fx_nn
    rw [clip_eq_self (fx_nn - fx_nom) (-r_trust) r_trust hbx.1 hbx.2]
    ring
  have hfy_eq : fy_tr = fy_nn := by
    change fy_nom + clip (fy_nn - fy_nom) (-r_trust) r_trust = fy_nn
    rw [clip_eq_self (fy_nn - fy_nom) (-r_trust) r_trust hby.1 hby.2]
    ring
  rw [hfx_eq, hfy_eq]
  exact (friction_cone_projection_safe fx_nn fy_nn fn mu_eff h_eff_nn h_fn).2.2 h_in_cone

/-- Theorem 4 (Discrete Support Foothold Barrier for Neural Foot-Placement Residuals):
    For any raw neural foothold target `x_nn ∈ ℝ` (even commanding a step straight into an
    open chasm), clamping `x_nn` into `[x_est - r_safe, x_est + r_safe]` with
    `r_safe = half_stone - eps_x - m_stone ≥ 0` guarantees the physical foot lands strictly
    inside the stone with clearance `≥ m_stone > 0`, and leaves safe neural commands untouched. -/
theorem shield_neural_foothold_barrier
    (x_nn x_est x_center half_stone eps_x m_stone : ℝ)
    (h_mpos : 0 < m_stone)
    (h_r_nn : 0 ≤ half_stone - eps_x - m_stone)
    (h_loc : |x_est - x_center| ≤ eps_x) :
    let r_safe := half_stone - eps_x - m_stone
    let x_safe := clip x_nn (x_est - r_safe) (x_est + r_safe)
    (|x_safe - x_center| ≤ half_stone - m_stone ∧
      m_stone ≤ half_stone - |x_safe - x_center| ∧
      0 < half_stone - |x_safe - x_center|) ∧
    (|x_nn - x_est| ≤ r_safe → x_safe = x_nn) := by
  dsimp only
  set r_safe := half_stone - eps_x - m_stone
  set x_safe := clip x_nn (x_est - r_safe) (x_est + r_safe)
  have h_bounds := clip_bounds x_nn (x_est - r_safe) (x_est + r_safe) (by linarith)
  have h_cmd : |x_safe - x_est| ≤ half_stone - eps_x - m_stone := by
    exact abs_le.mpr ⟨by linarith [h_bounds.1], by linarith [h_bounds.2]⟩
  refine ⟨foothold_inside_stone_safe x_safe x_est x_center half_stone eps_x m_stone h_mpos h_loc h_cmd, ?_⟩
  intro hsafe
  have hb := abs_le.mp hsafe
  exact clip_eq_self x_nn (x_est - r_safe) (x_est + r_safe) (by linarith) (by linarith)

/-- Theorem 5 (Discrete-Time Control Barrier Function Forward Invariance for Trunk Tilt):
    Given safe trunk tilt envelope `|theta| ≤ theta_max` and discrete CBF decay `0 ≤ gamma_dt ≤ 1`,
    projecting the neural next-step tilt `theta_nn` into the CBF-admissible interval
    `[(1 - gamma_dt) * theta - gamma_dt * theta_max, (1 - gamma_dt) * theta + gamma_dt * theta_max]`
    guarantees:
    1. Hard forward invariance `|theta_safe| ≤ theta_max`;
    2. Both upper and lower discrete CBF barrier inequalities `h(theta_safe) ≥ (1 - gamma_dt) * h(theta)`;
    3. Zero intervention whenever `theta_nn` already satisfies both discrete CBF inequalities. -/
theorem shield_cbf_tilt_invariance
    (theta theta_nn theta_max gamma_dt : ℝ)
    (h_tmax : 0 < theta_max)
    (h_g_lo : 0 ≤ gamma_dt)
    (h_g_hi : gamma_dt ≤ 1)
    (h_cur : |theta| ≤ theta_max) :
    let lo := (1 - gamma_dt) * theta - gamma_dt * theta_max
    let hi := (1 - gamma_dt) * theta + gamma_dt * theta_max
    let theta_safe := clip theta_nn lo hi
    |theta_safe| ≤ theta_max ∧
      theta_max - theta_safe ≥ (1 - gamma_dt) * (theta_max - theta) ∧
      theta_max + theta_safe ≥ (1 - gamma_dt) * (theta_max + theta) ∧
      (lo ≤ theta_nn → theta_nn ≤ hi → theta_safe = theta_nn) := by
  dsimp only
  set lo := (1 - gamma_dt) * theta - gamma_dt * theta_max
  set hi := (1 - gamma_dt) * theta + gamma_dt * theta_max
  set theta_safe := clip theta_nn lo hi
  have h_lohi : lo ≤ hi := by
    have hg : 0 ≤ gamma_dt * theta_max := mul_nonneg h_g_lo (le_of_lt h_tmax)
    linarith
  have h_cb := clip_bounds theta_nn lo hi h_lohi
  have h_cur_b := abs_le.mp h_cur
  have h_1mg : 0 ≤ 1 - gamma_dt := by linarith
  have h_lo_ge : -theta_max ≤ lo := by
    have hm : (1 - gamma_dt) * (-theta_max) ≤ (1 - gamma_dt) * theta :=
      mul_le_mul_of_nonneg_left h_cur_b.1 h_1mg
    linarith
  have h_hi_le : hi ≤ theta_max := by
    have hm : (1 - gamma_dt) * theta ≤ (1 - gamma_dt) * theta_max :=
      mul_le_mul_of_nonneg_left h_cur_b.2 h_1mg
    linarith
  have h_abs : |theta_safe| ≤ theta_max :=
    abs_le.mpr ⟨le_trans h_lo_ge h_cb.1, le_trans h_cb.2 h_hi_le⟩
  refine ⟨h_abs, ?_, ?_, ?_⟩
  · linarith [h_cb.2]
  · linarith [h_cb.1]
  · intro h1 h2
    exact clip_eq_self theta_nn lo hi h1 h2

/-- Theorem 6 (Blackout & Occlusion Isolation: Corrupted Neural Torques Cannot Inject Energy):
    When perception health fails (`alpha = 0`) and passive damping `c_d ≥ 0` engages,
    total mechanical power across all 12 quadruped joints is strictly non-positive for ANY
    arbitrary (even unbounded/corrupted) neural torque vector `tau_nn`. -/
theorem shield_blackout_isolation_dissipates
    (c_abd c_hip c_knee : ℝ)
    (hc_a : 0 ≤ c_abd) (hc_h : 0 ≤ c_hip) (hc_k : 0 ≤ c_knee)
    (t_a1 t_h1 t_k1 t_a2 t_h2 t_k2 t_a3 t_h3 t_k3 t_a4 t_h4 t_k4 : ℝ)
    (dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4 : ℝ) :
    (gatedNeuralTorque 0 c_abd t_a1 dq_a1 * dq_a1 +
      gatedNeuralTorque 0 c_hip t_h1 dq_h1 * dq_h1 +
      gatedNeuralTorque 0 c_knee t_k1 dq_k1 * dq_k1) +
    (gatedNeuralTorque 0 c_abd t_a2 dq_a2 * dq_a2 +
      gatedNeuralTorque 0 c_hip t_h2 dq_h2 * dq_h2 +
      gatedNeuralTorque 0 c_knee t_k2 dq_k2 * dq_k2) +
    (gatedNeuralTorque 0 c_abd t_a3 dq_a3 * dq_a3 +
      gatedNeuralTorque 0 c_hip t_h3 dq_h3 * dq_h3 +
      gatedNeuralTorque 0 c_knee t_k3 dq_k3 * dq_k3) +
    (gatedNeuralTorque 0 c_abd t_a4 dq_a4 * dq_a4 +
      gatedNeuralTorque 0 c_hip t_h4 dq_h4 * dq_h4 +
      gatedNeuralTorque 0 c_knee t_k4 dq_k4 * dq_k4) ≤ 0 := by
  unfold gatedNeuralTorque
  simp only [zero_mul, zero_sub, ← neg_mul]
  exact quad_blackout_four_leg_dissipates c_abd c_hip c_knee hc_a hc_h hc_k
    dq_a1 dq_h1 dq_k1 dq_a2 dq_h2 dq_k2 dq_a3 dq_h3 dq_k3 dq_a4 dq_h4 dq_k4

/-- Theorem 7 (12-DOF Biped Blackout & Occlusion Neural Isolation):
    When perception health fails (`alpha = 0`) on a 12-DOF bipedal robot (6 DOF per leg:
    hip yaw, hip roll, hip pitch, knee, ankle pitch, ankle roll), arbitrary corrupted
    neural torques are annihilated and passive joint damping strictly dissipates total
    mechanical power across all 12 joints. -/
theorem shield_biped_blackout_isolation_dissipates
    (c_hy c_hr c_hp c_k c_ap c_ar : ℝ)
    (h_hy : 0 ≤ c_hy) (h_hr : 0 ≤ c_hr) (h_hp : 0 ≤ c_hp)
    (h_k : 0 ≤ c_k) (h_ap : 0 ≤ c_ap) (h_ar : 0 ≤ c_ar)
    (tl_hy tl_hr tl_hp tl_k tl_ap tl_ar tr_hy tr_hr tr_hp tr_k tr_ap tr_ar : ℝ)
    (dql_hy dql_hr dql_hp dql_k dql_ap dql_ar dqr_hy dqr_hr dqr_hp dqr_k dqr_ap dqr_ar : ℝ) :
    (gatedNeuralTorque 0 c_hy tl_hy dql_hy * dql_hy +
      gatedNeuralTorque 0 c_hr tl_hr dql_hr * dql_hr +
      gatedNeuralTorque 0 c_hp tl_hp dql_hp * dql_hp +
      gatedNeuralTorque 0 c_k tl_k dql_k * dql_k +
      gatedNeuralTorque 0 c_ap tl_ap dql_ap * dql_ap +
      gatedNeuralTorque 0 c_ar tl_ar dql_ar * dql_ar) +
    (gatedNeuralTorque 0 c_hy tr_hy dqr_hy * dqr_hy +
      gatedNeuralTorque 0 c_hr tr_hr dqr_hr * dqr_hr +
      gatedNeuralTorque 0 c_hp tr_hp dqr_hp * dqr_hp +
      gatedNeuralTorque 0 c_k tr_k dqr_k * dqr_k +
      gatedNeuralTorque 0 c_ap tr_ap dqr_ap * dqr_ap +
      gatedNeuralTorque 0 c_ar tr_ar dqr_ar * dqr_ar) ≤ 0 := by
  unfold gatedNeuralTorque
  simp only [zero_mul, zero_sub]
  have h1 : 0 ≤ c_hy * dql_hy ^ 2 := mul_nonneg h_hy (sq_nonneg _)
  have h2 : 0 ≤ c_hr * dql_hr ^ 2 := mul_nonneg h_hr (sq_nonneg _)
  have h3 : 0 ≤ c_hp * dql_hp ^ 2 := mul_nonneg h_hp (sq_nonneg _)
  have h4 : 0 ≤ c_k * dql_k ^ 2 := mul_nonneg h_k (sq_nonneg _)
  have h5 : 0 ≤ c_ap * dql_ap ^ 2 := mul_nonneg h_ap (sq_nonneg _)
  have h6 : 0 ≤ c_ar * dql_ar ^ 2 := mul_nonneg h_ar (sq_nonneg _)
  have h7 : 0 ≤ c_hy * dqr_hy ^ 2 := mul_nonneg h_hy (sq_nonneg _)
  have h8 : 0 ≤ c_hr * dqr_hr ^ 2 := mul_nonneg h_hr (sq_nonneg _)
  have h9 : 0 ≤ c_hp * dqr_hp ^ 2 := mul_nonneg h_hp (sq_nonneg _)
  have h10 : 0 ≤ c_k * dqr_k ^ 2 := mul_nonneg h_k (sq_nonneg _)
  have h11 : 0 ≤ c_ap * dqr_ap ^ 2 := mul_nonneg h_ap (sq_nonneg _)
  have h12 : 0 ≤ c_ar * dqr_ar ^ 2 := mul_nonneg h_ar (sq_nonneg _)
  nlinarith

/-- Fixed-PD joint torque produced from joint position target `q_des` without mutating `(kp, kd)`. -/
def fixedPDTorque (kp kd q dq q_des : ℝ) : ℝ :=
  kp * (q_des - q) - kd * dq

/-- Closed-form joint position target projector enforcing `|fixedPDTorque| ≤ tau_limit`
    at strictly fixed `(kp, kd)`. -/
noncomputable def fixedPDQDesShield (kp kd q dq q_des tau_limit : ℝ) : ℝ :=
  clip q_des (q + (kd * dq - tau_limit) / kp) (q + (kd * dq + tau_limit) / kp)

/-- Closed-form joint position target projector enforcing BOTH torque headroom
    `|fixedPDTorque| ≤ tau_limit` AND slew continuity `|tau - tau_prev| ≤ dtau_max`
    at strictly fixed `(kp, kd)`. -/
noncomputable def fixedPDQDesRateShield
    (kp kd q dq q_des tau_prev dtau_max tau_limit : ℝ) : ℝ :=
  let tau_lo := max (-tau_limit) (tau_prev - dtau_max)
  let tau_hi := min tau_limit (tau_prev + dtau_max)
  clip q_des (q + (kd * dq + tau_lo) / kp) (q + (kd * dq + tau_hi) / kp)

/-- Theorem 8 (Fixed-PD Joint-Target Torque-Headroom Shield — Zero `kp` Mutation):
    For any fixed `kp > 0`, `kd`, joint state `(q, dq)`, and arbitrary neural target
    `q_des ∈ ℝ` (independent of daily-retrained ONNX weights), projecting `q_des` via
    `fixedPDQDesShield` with `tau_limit = tau_max - tau_margin ≥ 0` guarantees:
    1. Hard torque headroom `|tau| ≤ tau_max - tau_margin ≤ tau_max` at unchanged `(kp, kd)`;
    2. Exact transparency `q_safe = q_des` whenever `q_des` is already within headroom;
    3. Minimal L1 intervention over all headroom-safe targets `v`. -/
theorem fixed_pd_qdes_torque_headroom
    (kp kd q dq q_des tau_max tau_margin : ℝ)
    (h_kp : 0 < kp)
    (h_margin_nn : 0 ≤ tau_margin)
    (h_limit_nn : 0 ≤ tau_max - tau_margin) :
    let tau_limit := tau_max - tau_margin
    let q_safe := fixedPDQDesShield kp kd q dq q_des tau_limit
    (|fixedPDTorque kp kd q dq q_safe| ≤ tau_limit ∧
      |fixedPDTorque kp kd q dq q_safe| ≤ tau_max) ∧
    (|fixedPDTorque kp kd q dq q_des| ≤ tau_limit → q_safe = q_des) ∧
    (∀ v : ℝ, |fixedPDTorque kp kd q dq v| ≤ tau_limit →
      |q_safe - q_des| ≤ |v - q_des|) := by
  dsimp only
  set tau_limit := tau_max - tau_margin
  set lo := q + (kd * dq - tau_limit) / kp
  set hi := q + (kd * dq + tau_limit) / kp
  set q_safe := fixedPDQDesShield kp kd q dq q_des tau_limit
  have h_kp_ne : kp ≠ 0 := ne_of_gt h_kp
  have h_lo_hi : lo ≤ hi := by
    have hdiv : (kd * dq - tau_limit) / kp ≤ (kd * dq + tau_limit) / kp :=
      div_le_div_of_nonneg_right (by linarith) (le_of_lt h_kp)
    linarith
  have h_cb : lo ≤ q_safe ∧ q_safe ≤ hi := clip_bounds q_des lo hi h_lo_hi
  have h_tau_lo : -tau_limit ≤ fixedPDTorque kp kd q dq q_safe := by
    unfold fixedPDTorque
    have h1 : (kd * dq - tau_limit) / kp ≤ q_safe - q := by linarith [h_cb.1]
    have h2 : kp * ((kd * dq - tau_limit) / kp) ≤ kp * (q_safe - q) :=
      mul_le_mul_of_nonneg_left h1 (le_of_lt h_kp)
    have h3 : kp * ((kd * dq - tau_limit) / kp) = kd * dq - tau_limit :=
      mul_div_cancel₀ _ h_kp_ne
    linarith
  have h_tau_hi : fixedPDTorque kp kd q dq q_safe ≤ tau_limit := by
    unfold fixedPDTorque
    have h1 : q_safe - q ≤ (kd * dq + tau_limit) / kp := by linarith [h_cb.2]
    have h2 : kp * (q_safe - q) ≤ kp * ((kd * dq + tau_limit) / kp) :=
      mul_le_mul_of_nonneg_left h1 (le_of_lt h_kp)
    have h3 : kp * ((kd * dq + tau_limit) / kp) = kd * dq + tau_limit :=
      mul_div_cancel₀ _ h_kp_ne
    linarith
  have h_abs : |fixedPDTorque kp kd q dq q_safe| ≤ tau_limit :=
    abs_le.mpr ⟨h_tau_lo, h_tau_hi⟩
  refine ⟨⟨h_abs, by linarith⟩, ?_, ?_⟩
  · intro h_ok
    have hb := abs_le.mp h_ok
    unfold fixedPDTorque at hb
    have hq_lo : lo ≤ q_des := by
      have h1 : (kd * dq - tau_limit) / kp ≤ q_des - q :=
        (div_le_iff₀ h_kp).mpr (by linarith [hb.1])
      linarith
    have hq_hi : q_des ≤ hi := by
      have h1 : q_des - q ≤ (kd * dq + tau_limit) / kp :=
        (le_div_iff₀ h_kp).mpr (by linarith [hb.2])
      linarith
    exact clip_eq_self q_des lo hi hq_lo hq_hi
  · intro v hv
    have hb := abs_le.mp hv
    unfold fixedPDTorque at hb
    have hv_lo : lo ≤ v := by
      have h1 : (kd * dq - tau_limit) / kp ≤ v - q :=
        (div_le_iff₀ h_kp).mpr (by linarith [hb.1])
      linarith
    have hv_hi : v ≤ hi := by
      have h1 : v - q ≤ (kd * dq + tau_limit) / kp :=
        (le_div_iff₀ h_kp).mpr (by linarith [hb.2])
      linarith
    exact clip_minimal_intervention q_des lo hi v hv_lo hv_hi

/-- Theorem 9 (Fixed-PD Joint-Target Torque-Headroom & Slew-Rate Shield):
    Intersecting the torque-headroom and torque-slew target intervals guarantees BOTH
    `|fixedPDTorque| ≤ tau_limit` AND `|fixedPDTorque - tau_prev| ≤ dtau_max` at
    strictly fixed `(kp, kd)`, while passing already-safe neural commands through untouched. -/
theorem fixed_pd_qdes_rate_slew_safe
    (kp kd q dq q_des tau_prev dtau_max tau_limit : ℝ)
    (h_kp : 0 < kp)
    (h_dtau : 0 ≤ dtau_max)
    (h_prev : |tau_prev| ≤ tau_limit) :
    let q_safe := fixedPDQDesRateShield kp kd q dq q_des tau_prev dtau_max tau_limit
    let tau_out := fixedPDTorque kp kd q dq q_safe
    (|tau_out| ≤ tau_limit ∧ |tau_out - tau_prev| ≤ dtau_max) ∧
    (|fixedPDTorque kp kd q dq q_des| ≤ tau_limit →
      |fixedPDTorque kp kd q dq q_des - tau_prev| ≤ dtau_max →
      q_safe = q_des) := by
  dsimp only
  set tau_lo := max (-tau_limit) (tau_prev - dtau_max)
  set tau_hi := min tau_limit (tau_prev + dtau_max)
  set lo := q + (kd * dq + tau_lo) / kp
  set hi := q + (kd * dq + tau_hi) / kp
  set q_safe := fixedPDQDesRateShield kp kd q dq q_des tau_prev dtau_max tau_limit
  have h_kp_ne : kp ≠ 0 := ne_of_gt h_kp
  have hpb := abs_le.mp h_prev
  have h_tlo_thi : tau_lo ≤ tau_hi := by
    have h1 : -tau_limit ≤ tau_limit := by linarith
    have h2 : -tau_limit ≤ tau_prev + dtau_max := by linarith
    have h3 : tau_prev - dtau_max ≤ tau_limit := by linarith
    have h4 : tau_prev - dtau_max ≤ tau_prev + dtau_max := by linarith
    exact max_le (le_min h1 h2) (le_min h3 h4)
  have h_lo_hi : lo ≤ hi := by
    have hdiv : (kd * dq + tau_lo) / kp ≤ (kd * dq + tau_hi) / kp :=
      div_le_div_of_nonneg_right (by linarith) (le_of_lt h_kp)
    linarith
  have h_cb : lo ≤ q_safe ∧ q_safe ≤ hi := clip_bounds q_des lo hi h_lo_hi
  have h_out_lo : tau_lo ≤ fixedPDTorque kp kd q dq q_safe := by
    unfold fixedPDTorque
    have h1 : (kd * dq + tau_lo) / kp ≤ q_safe - q := by linarith [h_cb.1]
    have h2 : kp * ((kd * dq + tau_lo) / kp) ≤ kp * (q_safe - q) :=
      mul_le_mul_of_nonneg_left h1 (le_of_lt h_kp)
    have h3 : kp * ((kd * dq + tau_lo) / kp) = kd * dq + tau_lo :=
      mul_div_cancel₀ _ h_kp_ne
    linarith
  have h_out_hi : fixedPDTorque kp kd q dq q_safe ≤ tau_hi := by
    unfold fixedPDTorque
    have h1 : q_safe - q ≤ (kd * dq + tau_hi) / kp := by linarith [h_cb.2]
    have h2 : kp * (q_safe - q) ≤ kp * ((kd * dq + tau_hi) / kp) :=
      mul_le_mul_of_nonneg_left h1 (le_of_lt h_kp)
    have h3 : kp * ((kd * dq + tau_hi) / kp) = kd * dq + tau_hi :=
      mul_div_cancel₀ _ h_kp_ne
    linarith
  have h_sat : |fixedPDTorque kp kd q dq q_safe| ≤ tau_limit :=
    abs_le.mpr ⟨le_trans (le_max_left _ _) h_out_lo, le_trans h_out_hi (min_le_left _ _)⟩
  have h_slew : |fixedPDTorque kp kd q dq q_safe - tau_prev| ≤ dtau_max := by
    have h1 : tau_prev - dtau_max ≤ fixedPDTorque kp kd q dq q_safe :=
      le_trans (le_max_right _ _) h_out_lo
    have h2 : fixedPDTorque kp kd q dq q_safe ≤ tau_prev + dtau_max :=
      le_trans h_out_hi (min_le_right _ _)
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  refine ⟨⟨h_sat, h_slew⟩, ?_⟩
  intro h_ok_sat h_ok_slew
  have hs := abs_le.mp h_ok_sat
  have hr := abs_le.mp h_ok_slew
  unfold fixedPDTorque at hs hr
  have h_ge_lo : tau_lo ≤ kp * (q_des - q) - kd * dq := max_le hs.1 (by linarith [hr.1])
  have h_le_hi : kp * (q_des - q) - kd * dq ≤ tau_hi := le_min hs.2 (by linarith [hr.2])
  have hq_lo : lo ≤ q_des := by
    have h1 : (kd * dq + tau_lo) / kp ≤ q_des - q :=
      (div_le_iff₀ h_kp).mpr (by linarith)
    linarith
  have hq_hi : q_des ≤ hi := by
    have h1 : q_des - q ≤ (kd * dq + tau_hi) / kp :=
      (le_div_iff₀ h_kp).mpr (by linarith)
    linarith
  exact clip_eq_self q_des lo hi hq_lo hq_hi

/-- Monotone fallen-state latch: once triggered (e.g., inverted torso), remains latched
    until an explicit operator reset. -/
def updateFallLatch (latched fall_trigger : Bool) : Bool :=
  latched || fall_trigger

/-- Joint torque emitted under latched-fallen protection: zero neural torque plus
    pure passive damping once latched. -/
def latchedFallSafeTorque (latched : Bool) (c_d tau_nn dq : ℝ) : ℝ :=
  if latched then gatedNeuralTorque 0 c_d tau_nn dq else tau_nn

/-- Theorem 10 (Latched-Fallen State Persistence & Passive Dissipation):
    1. Once `latched = true`, `updateFallLatch` stays `true` regardless of subsequent sensor ticks;
    2. Triggering `fall_trigger = true` latches the fallen state immediately;
    3. While latched, arbitrary neural commands `tau_nn` cannot inject mechanical power
       (`latchedFallSafeTorque true c_d tau_nn dq * dq ≤ 0` for any `c_d ≥ 0`). -/
theorem latched_fallen_passive_safe (c_d tau_nn dq : ℝ) (h_cd : 0 ≤ c_d) :
    (∀ trig : Bool, updateFallLatch true trig = true) ∧
    (∀ lat : Bool, updateFallLatch lat true = true) ∧
    latchedFallSafeTorque true c_d tau_nn dq * dq ≤ 0 := by
  refine ⟨?_, ?_, ?_⟩
  · intro trig
    simp [updateFallLatch]
  · intro lat
    cases lat <;> simp [updateFallLatch]
  · simp only [latchedFallSafeTorque, ↓reduceIte, gatedNeuralTorque, zero_mul, zero_sub]
    have hsq : 0 ≤ c_d * dq ^ 2 := mul_nonneg h_cd (sq_nonneg dq)
    nlinarith

/-- Theorem 11 (Uncertainty-Gated High-Level Navigation Velocity Envelope):
    Scaling the high-level velocity command box by map/perception confidence `conf ∈ [0, 1]`
    enforces `|v_safe| ≤ v_max * conf ≤ v_max` and commands a full stop (`v_safe = 0`)
    when confidence drops to zero, without modifying inner-loop PD gains. -/
theorem nav_velocity_envelope_from_map_uncertainty
    (v_cmd v_max conf : ℝ)
    (h_vmax : 0 ≤ v_max)
    (h_conf_lo : 0 ≤ conf)
    (h_conf_hi : conf ≤ 1) :
    let bound := v_max * conf
    let v_safe := clip v_cmd (-bound) bound
    |v_safe| ≤ bound ∧
      |v_safe| ≤ v_max ∧
      (conf = 0 → v_safe = 0) := by
  dsimp only
  set bound := v_max * conf
  have h_b_nn : 0 ≤ bound := mul_nonneg h_vmax h_conf_lo
  have h_b_le : bound ≤ v_max := by nlinarith
  have h_abs : |clip v_cmd (-bound) bound| ≤ bound := clip_sym_abs v_cmd bound h_b_nn
  refine ⟨h_abs, le_trans h_abs h_b_le, ?_⟩
  intro h0
  have hb0 : bound = 0 := by simp [bound, h0]
  have h_abs0 : |clip v_cmd (-bound) bound| ≤ 0 := by simpa [hb0] using h_abs
  exact abs_eq_zero.mp (le_antisymm h_abs0 (abs_nonneg _))

end VerifiedShield

end
