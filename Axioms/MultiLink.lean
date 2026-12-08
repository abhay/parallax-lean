module

public import Axioms.CoDesign

/-!
# Multi-Link Hybrid-Impact Legged Robotics Axioms

First-principles formalization of a 2-DOF (hip + knee) planar legged robot
with biarticular parallel elastic tendons, hardening polynomial springs,
symmetric positive-definite inertia matrices, and inelastic/restitution
hybrid foot-strike impact energy dissipation.
-/

@[expose] public section

namespace MultiLink

/-- 2-DOF planar leg parameters (hip link 1 + shin link 2). -/
structure TwoLinkLeg where
  m1 : ℝ
  m2 : ℝ
  l1 : ℝ
  l2 : ℝ
  i1 : ℝ
  i2 : ℝ
  h_m1 : 0 < m1
  h_m2 : 0 < m2
  h_l1 : 0 < l1
  h_l2 : 0 < l2
  h_i1 : 0 < i1
  h_i2 : 0 < i2

/-- Biarticular parallel elastic tendon coupling hip `q1` and knee `q2`,
    plus optional cubic hardening stiffness `k_cubic ≥ 0`. -/
structure BiarticularTendon where
  k_hip : ℝ
  k_knee : ℝ
  k_bi : ℝ
  k_cubic : ℝ
  c_hip : ℝ
  c_knee : ℝ
  h_kh : 0 ≤ k_hip
  h_kk : 0 ≤ k_knee
  h_kbi : 0 ≤ k_bi
  h_kc : 0 ≤ k_cubic
  h_ch : 0 ≤ c_hip
  h_ck : 0 ≤ c_knee

/-- Symmetric 2×2 mass-inertia matrix entries at knee angle `q2` (`c2 = cos q2`):
    `M11 = i1 + i2 + m1*(l1/2)^2 + m2*(l1^2 + (l2/2)^2 + l1*l2*c2)`,
    `M12 = i2 + m2*((l2/2)^2 + (l1*l2/2)*c2)`,
    `M22 = i2 + m2*(l2/2)^2`. -/
noncomputable def massM11 (leg : TwoLinkLeg) (c2 : ℝ) : ℝ :=
  leg.i1 + leg.i2 + leg.m1 * (leg.l1 / 2) ^ 2 +
    leg.m2 * (leg.l1 ^ 2 + (leg.l2 / 2) ^ 2 + leg.l1 * leg.l2 * c2)

noncomputable def massM12 (leg : TwoLinkLeg) (c2 : ℝ) : ℝ :=
  leg.i2 + leg.m2 * ((leg.l2 / 2) ^ 2 + (leg.l1 * leg.l2 / 2) * c2)

noncomputable def massM22 (leg : TwoLinkLeg) : ℝ :=
  leg.i2 + leg.m2 * (leg.l2 / 2) ^ 2

/-- Kinetic energy `T = 1/2 (M11 dq1^2 + 2 M12 dq1 dq2 + M22 dq2^2)`. -/
noncomputable def kineticEnergy (leg : TwoLinkLeg) (c2 dq1 dq2 : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (massM11 leg c2 * dq1 ^ 2 + 2 * massM12 leg c2 * dq1 * dq2 + massM22 leg * dq2 ^ 2)

/-- Exact sum-of-squares decomposition proving `2 T ≥ 0` for any `|cos q2| ≤ 1`:
    `M11 dq1^2 + 2 M12 dq1 dq2 + M22 dq2^2` splits into rotational inertias plus
    planar link-COM kinetic energies `m1 (l1/2)^2 dq1^2` and
    `m2 (l1^2 dq1^2 + l1 l2 c2 dq1 (dq1 + dq2) + (l2/2)^2 (dq1 + dq2)^2)`. -/
theorem kineticEnergy_nonneg (leg : TwoLinkLeg) (c2 dq1 dq2 : ℝ)
    (h_c2 : c2 ^ 2 ≤ 1) :
    0 ≤ kineticEnergy leg c2 dq1 dq2 := by
  unfold kineticEnergy massM11 massM12 massM22
  have h_rot1 : 0 ≤ leg.i1 * dq1 ^ 2 := mul_nonneg (le_of_lt leg.h_i1) (sq_nonneg dq1)
  have h_rot2 : 0 ≤ leg.i2 * (dq1 + dq2) ^ 2 := mul_nonneg (le_of_lt leg.h_i2) (sq_nonneg _)
  have h_com1 : 0 ≤ leg.m1 * (leg.l1 / 2) ^ 2 * dq1 ^ 2 :=
    mul_nonneg (mul_nonneg (le_of_lt leg.h_m1) (sq_nonneg _)) (sq_nonneg _)
  have h_quad :
      0 ≤ (leg.l1 * dq1 + (leg.l2 / 2) * c2 * (dq1 + dq2)) ^ 2 +
          ((leg.l2 / 2) ^ 2 * (1 - c2 ^ 2)) * (dq1 + dq2) ^ 2 := by
    have h1 : 0 ≤ (leg.l1 * dq1 + (leg.l2 / 2) * c2 * (dq1 + dq2)) ^ 2 := sq_nonneg _
    have h2 : 0 ≤ 1 - c2 ^ 2 := by linarith
    have h3 : 0 ≤ ((leg.l2 / 2) ^ 2 * (1 - c2 ^ 2)) * (dq1 + dq2) ^ 2 :=
      mul_nonneg (mul_nonneg (sq_nonneg _) h2) (sq_nonneg _)
    linarith
  have h_com2 :
      0 ≤ leg.m2 * ((leg.l1 * dq1 + (leg.l2 / 2) * c2 * (dq1 + dq2)) ^ 2 +
          ((leg.l2 / 2) ^ 2 * (1 - c2 ^ 2)) * (dq1 + dq2) ^ 2) :=
    mul_nonneg (le_of_lt leg.h_m2) h_quad
  have h_id :
      (leg.i1 + leg.i2 + leg.m1 * (leg.l1 / 2) ^ 2 +
        leg.m2 * (leg.l1 ^ 2 + (leg.l2 / 2) ^ 2 + leg.l1 * leg.l2 * c2)) * dq1 ^ 2 +
      2 * (leg.i2 + leg.m2 * ((leg.l2 / 2) ^ 2 + (leg.l1 * leg.l2 / 2) * c2)) * dq1 * dq2 +
      (leg.i2 + leg.m2 * (leg.l2 / 2) ^ 2) * dq2 ^ 2 =
      leg.i1 * dq1 ^ 2 + leg.i2 * (dq1 + dq2) ^ 2 + leg.m1 * (leg.l1 / 2) ^ 2 * dq1 ^ 2 +
      leg.m2 * ((leg.l1 * dq1 + (leg.l2 / 2) * c2 * (dq1 + dq2)) ^ 2 +
        ((leg.l2 / 2) ^ 2 * (1 - c2 ^ 2)) * (dq1 + dq2) ^ 2) := by
    ring
  rw [h_id]
  linarith

/-- Stored elastic potential energy of monoarticular + biarticular + cubic hardening springs. -/
noncomputable def elasticEnergy (t : BiarticularTendon) (q1 q2 : ℝ) : ℝ :=
  (1 / 2 : ℝ) * t.k_hip * q1 ^ 2 +
  (1 / 2 : ℝ) * t.k_knee * q2 ^ 2 +
  (1 / 2 : ℝ) * t.k_bi * (q1 + q2) ^ 2 +
  (1 / 4 : ℝ) * t.k_cubic * (q1 ^ 4 + q2 ^ 4)

theorem elasticEnergy_nonneg (t : BiarticularTendon) (q1 q2 : ℝ) :
    0 ≤ elasticEnergy t q1 q2 := by
  unfold elasticEnergy
  have h1 : 0 ≤ (1 / 2 : ℝ) * t.k_hip * q1 ^ 2 := by positivity [t.h_kh]
  have h2 : 0 ≤ (1 / 2 : ℝ) * t.k_knee * q2 ^ 2 := by positivity [t.h_kk]
  have h3 : 0 ≤ (1 / 2 : ℝ) * t.k_bi * (q1 + q2) ^ 2 := by positivity [t.h_kbi]
  have h4 : 0 ≤ (1 / 4 : ℝ) * t.k_cubic * (q1 ^ 4 + q2 ^ 4) := by positivity [t.h_kc]
  linarith

/-- Continuous-phase mechanical energy dissipation rate under passive + active damping. -/
noncomputable def dampingPower (t : BiarticularTendon) (kd1 kd2 dq1 dq2 : ℝ) : ℝ :=
  -((t.c_hip + kd1) * dq1 ^ 2 + (t.c_knee + kd2) * dq2 ^ 2)

theorem dampingPower_nonpos (t : BiarticularTendon) (kd1 kd2 dq1 dq2 : ℝ)
    (h_kd1 : 0 ≤ kd1) (h_kd2 : 0 ≤ kd2) :
    dampingPower t kd1 kd2 dq1 dq2 ≤ 0 := by
  unfold dampingPower
  have h1 : 0 ≤ (t.c_hip + kd1) * dq1 ^ 2 := mul_nonneg (by linarith [t.h_ch]) (sq_nonneg _)
  have h2 : 0 ≤ (t.c_knee + kd2) * dq2 ^ 2 := mul_nonneg (by linarith [t.h_ck]) (sq_nonneg _)
  linarith

/-- Hybrid foot-strike impact model: post-impact joint velocities contract by restitution
    factor `e ∈ [0, 1]`, guaranteeing kinetic energy never increases across ground impact. -/
theorem hybrid_impact_energy_nonincreasing (leg : TwoLinkLeg) (c2 dq1 dq2 e : ℝ)
    (h_c2 : c2 ^ 2 ≤ 1) (h_e0 : 0 ≤ e) (h_e1 : e ≤ 1) :
    kineticEnergy leg c2 (e * dq1) (e * dq2) ≤ kineticEnergy leg c2 dq1 dq2 := by
  have h_scale :
      kineticEnergy leg c2 (e * dq1) (e * dq2) = e ^ 2 * kineticEnergy leg c2 dq1 dq2 := by
    unfold kineticEnergy
    ring
  rw [h_scale]
  have h_ke : 0 ≤ kineticEnergy leg c2 dq1 dq2 := kineticEnergy_nonneg leg c2 dq1 dq2 h_c2
  have h_e2 : e ^ 2 ≤ 1 := by nlinarith
  nlinarith

end MultiLink

end
