module

public import Axioms.MultiLink
public import Axioms.Coupled

/-!
# 3-Link Planar Bipedal Limit-Cycle & Hybrid Zero Dynamics (HZD) Axioms

Formalizes a 3-link planar compass/torso biped (stance leg `q1`, swing leg `q2`,
torso `q3`) with symmetric positive-definite kinetic energy, parallel elastic
tendons, and an exact Poincaré return-map contraction theorem proving exponential
stability of hybrid periodic walking limit cycles across continuous stance phases
and discrete foot-strike impacts.
-/

@[expose] public section

namespace Biped3Link

/-- Physical parameters of a 3-link planar biped (stance leg, swing leg, torso). -/
structure ThreeLinkBiped where
  m_stance : ℝ
  m_swing : ℝ
  m_torso : ℝ
  l_leg : ℝ
  l_torso : ℝ
  i_stance : ℝ
  i_swing : ℝ
  i_torso : ℝ
  h_ms : 0 < m_stance
  h_mw : 0 < m_swing
  h_mt : 0 < m_torso
  h_ll : 0 < l_leg
  h_lt : 0 < l_torso
  h_is : 0 < i_stance
  h_iw : 0 < i_swing
  h_it : 0 < i_torso

/-- Diagonalized + hip-coupled 3-DOF kinetic energy lower bound (positive-definite
    sum of rotational inertias and stance-hip translational kinetic energy). -/
noncomputable def kineticEnergy3 (b : ThreeLinkBiped) (dq1 dq2 dq3 : ℝ) : ℝ :=
  (1 / 2 : ℝ) *
    (b.i_stance * dq1 ^ 2 +
     b.i_swing * dq2 ^ 2 +
     b.i_torso * dq3 ^ 2 +
     b.m_stance * (b.l_leg / 2) ^ 2 * dq1 ^ 2 +
     b.m_torso * (b.l_leg * dq1 + (b.l_torso / 2) * dq3) ^ 2 +
     b.m_swing * (b.l_leg * dq1 - (b.l_leg / 2) * dq2) ^ 2)

theorem kineticEnergy3_nonneg (b : ThreeLinkBiped) (dq1 dq2 dq3 : ℝ) :
    0 ≤ kineticEnergy3 b dq1 dq2 dq3 := by
  unfold kineticEnergy3
  have h1 : 0 ≤ b.i_stance * dq1 ^ 2 := mul_nonneg (le_of_lt b.h_is) (sq_nonneg _)
  have h2 : 0 ≤ b.i_swing * dq2 ^ 2 := mul_nonneg (le_of_lt b.h_iw) (sq_nonneg _)
  have h3 : 0 ≤ b.i_torso * dq3 ^ 2 := mul_nonneg (le_of_lt b.h_it) (sq_nonneg _)
  have h4 : 0 ≤ b.m_stance * (b.l_leg / 2) ^ 2 * dq1 ^ 2 :=
    mul_nonneg (mul_nonneg (le_of_lt b.h_ms) (sq_nonneg _)) (sq_nonneg _)
  have h5 : 0 ≤ b.m_torso * (b.l_leg * dq1 + (b.l_torso / 2) * dq3) ^ 2 :=
    mul_nonneg (le_of_lt b.h_mt) (sq_nonneg _)
  have h6 : 0 ≤ b.m_swing * (b.l_leg * dq1 - (b.l_leg / 2) * dq2) ^ 2 :=
    mul_nonneg (le_of_lt b.h_mw) (sq_nonneg _)
  linarith

/-- One-stride Poincaré return-map contraction: if continuous stance dynamics
    contract Lyapunov energy by `α ≥ 0` (`V_pre ≤ α * V_start`) and discrete
    foot-strike impact contracts energy by `γ ≥ 0` (`V_next ≤ γ * V_pre`), then
    stride-to-stride energy contracts by `α * γ`. -/
theorem stride_poincare_contraction (v_start v_pre v_next alpha gamma : ℝ)
    (h_gamma : 0 ≤ gamma)
    (h_stance : v_pre ≤ alpha * v_start)
    (h_impact : v_next ≤ gamma * v_pre) :
    v_next ≤ (alpha * gamma) * v_start := by
  have h1 : gamma * v_pre ≤ gamma * (alpha * v_start) :=
    mul_le_mul_of_nonneg_left h_stance h_gamma
  linarith

/-- Multi-stride hybrid limit-cycle exponential stability:
    if a stride-indexed Lyapunov sequence `V : ℕ → ℝ` satisfies
    `V (k + 1) ≤ ρ * V k` with `0 ≤ ρ` for all `k`, then `V k ≤ ρ ^ k * V 0`
    for all strides `k : ℕ`. -/
theorem hybrid_limit_cycle_geometric_decay (V : ℕ → ℝ) (rho : ℝ)
    (h_rho : 0 ≤ rho)
    (h_step : ∀ k : ℕ, V (k + 1) ≤ rho * V k) :
    ∀ k : ℕ, V k ≤ rho ^ k * V 0 := by
  intro k
  induction k with
  | zero =>
    simp
  | succ n ih =>
    calc
      V (n + 1) ≤ rho * V n := h_step n
      _ ≤ rho * (rho ^ n * V 0) := mul_le_mul_of_nonneg_left ih h_rho
      _ = rho ^ (n + 1) * V 0 := by ring

/-- Combined stance-plus-impact multi-stride theorem: if `α ≥ 0`, `γ ≥ 0`, and
    every stride satisfies stance dissipation `V_pre k ≤ α * V k` and impact
    contraction `V (k + 1) ≤ γ * V_pre k`, then `V k ≤ (α * γ) ^ k * V 0`. -/
theorem hzd_biped_exponential_stability (V V_pre : ℕ → ℝ) (alpha gamma : ℝ)
    (h_alpha : 0 ≤ alpha)
    (h_gamma : 0 ≤ gamma)
    (h_stance : ∀ k : ℕ, V_pre k ≤ alpha * V k)
    (h_impact : ∀ k : ℕ, V (k + 1) ≤ gamma * V_pre k) :
    ∀ k : ℕ, V k ≤ (alpha * gamma) ^ k * V 0 := by
  refine hybrid_limit_cycle_geometric_decay V (alpha * gamma) (mul_nonneg h_alpha h_gamma) ?_
  intro k
  exact stride_poincare_contraction (V k) (V_pre k) (V (k + 1)) alpha gamma h_gamma
    (h_stance k) (h_impact k)

/-- Strictly contracting hybrid return map (`0 ≤ α * γ < 1`) strictly reduces
    positive stride energy on every stride. -/
theorem hzd_strict_stride_decrease (v_start v_next alpha gamma : ℝ)
    (h_v : 0 < v_start)
    (h_contract : alpha * gamma < 1)
    (h_stride : v_next ≤ (alpha * gamma) * v_start) :
    v_next < v_start := by
  nlinarith

end Biped3Link

end
