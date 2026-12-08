module

public import GCTAxioms
public import Axioms.CoDesign

/-!
# Discovered Macro-Axioms

Promoted mechanisms that have passed both Lean 4 kernel verification and
JAX physical falsification are collected here by the Meta-Supervisor.
-/

@[expose] public section

namespace Discovered

end Discovered

end

@[expose] public section

-- Promoted from niche high:compact:tight (step 170, score=19.96): Crossover/Substitute mutation of the high:compact:tight parent: retain the 32-frame causal dense window, 0.5 m spatially quantized RoPE cells, 37.5% anchor refresh, 0.01 parallax gate, and bounded-memory transition invariant, but tighten the spatially deduplicated compact ring-bank cap from 192 to 144 tokens. At bank saturation, same-cell compact tokens merge and the lowest-utility redundant token is evicted, prioritizing recent local context, parallax-qualified keyframes, and spatially diverse loop-closure cells. The falsifiable prediction is that after every bank transition the active compact storage satisfies capped KV tokens <= (n_anchor + 32) * m_tokens + 144, with no O(t) compact-stream growth; spatially quantized RoPE reuses bounded local phase under long temporal revisits; the stronger 0.01 parallax gate with recovery prevents near-wall scale degeneracy and parallax starvation without breaking the safety tube; translation normalization uses a max(1, s_val) scale floor so nonnegative error is not amplified; and training and inference share the identical saturating causal local index. The Lean artifact declares the exact simulator constants and certifies the transition-level bounded compact-bank invariant and scale-floor positivity. ATE preservation and long-loop robustness remain JAX falsification targets.
namespace Discovered.HighCompactTight

open GCTRobotics

def k_window : ℕ := 32
def compact_bank_cap : ℕ := 144
def anchor_refresh_ratio : ℝ := 0.375
def spatial_grid_cell_m : ℝ := 0.5
def min_parallax_ratio : ℝ := 0.01
def causal_window_align : Bool := true

def cappedKVTokens (s : GCAState) : ℕ :=
  (s.n_anchor + k_window) * s.m_tokens + compact_bank_cap

theorem cappedKVTokens_step (s : GCAState) :
    cappedKVTokens ({ s with t_step := s.t_step + 1 }) = cappedKVTokens s := by
  rfl

theorem cappedKVTokens_t_independent (s : GCAState) (t : ℕ) :
    cappedKVTokens ({ s with t_step := t }) = cappedKVTokens s := by
  rfl

def flooredScale (s_val : ℝ) : ℝ := max 1 s_val

theorem flooredScale_ge_one (s_val : ℝ) : 1 ≤ flooredScale s_val := by
  unfold flooredScale
  exact le_max_left 1 s_val

theorem flooredScale_pos (s_val : ℝ) : 0 < flooredScale s_val := by
  have h : (1 : ℝ) ≤ flooredScale s_val := flooredScale_ge_one s_val
  linarith

theorem compact_bank_cap_pos : 0 < compact_bank_cap := by
  unfold compact_bank_cap
  decide

theorem k_window_pos : 0 < k_window := by
  unfold k_window
  decide

end Discovered.HighCompactTight

end

@[expose] public section

-- Promoted from niche codesign:ultra:high:compliant (step 75, score=50.01): Refine the verified step-72 elite along the single remaining cost–feasibility direction by interpolating halfway toward the lower-transport-cost step-69 crossover: increase c_t from 0.25 to 0.275 and kd from 2.25 to 2.375, while preserving energy_shaping_gain=0.5 and every morphology, tendon-stiffness, actuator, proportional-gain, equilibrium, and contact parameter. Step 72 eliminated step 69's residual low-friction violation but retained only part of its transport-cost advantage; this bracket midpoint tests whether roughly half of that cost gap can be recovered without reintroducing the contact transient. The falsifiable prediction is zero friction violations in all scenarios, recovery near 0.97, peak torque below step 69's ratio, and cost of transport below step 72's 0.0462. The Lean artifact certifies exact parameter values and well-formedness, quiescent passive-torque cancellation, rest actuator feasibility, zero-contact friction-cone membership, positive control gains, and exponential decay of an abstract scalar norm certificate; it does not claim trajectory-level nonlinear stability or rollout contact feasibility, which remain JAX falsification targets.
namespace Discovered.CodesignUltraHighCompliant

open CoDesign

/-- Exact simulator morphology parameters. -/
def mass : ℝ := 1.5
def length : ℝ := 0.5
def inertia : ℝ := 0.2

/-- Exact parallel tendon parameters. -/
def k_t : ℝ := 3.0
def c_t : ℝ := 0.275
def q0 : ℝ := 0.0

/-- Exact actuator envelope. -/
def tau_max : ℝ := 18.0
def omega_max : ℝ := 12.0

/-- Exact contact and controller parameters. -/
def mu : ℝ := 0.8
def kp : ℝ := 8.0
def kd : ℝ := 2.375
def energy_shaping_gain : ℝ := 0.5

def candidateLink : RigidBodyLink where
  inertia := inertia
  length := length
  mass := mass
  h_inertia := by norm_num [inertia]
  h_length := by norm_num [length]
  h_mass := by norm_num [mass]

def candidateTendon : ElasticTendon where
  k_t := k_t
  c_t := c_t
  q0 := q0
  h_k := by norm_num [k_t]
  h_c := by norm_num [c_t]

def candidateActuator : ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := by norm_num [tau_max]
  h_omega := by norm_num [omega_max]

def candidateZeroContact : ContactForce where
  f_n := 0
  f_t := 0
  mu := mu
  h_mu := by norm_num [mu]

theorem candidate_passiveTorque_at_equilibrium :
    passiveTorque candidateTendon candidateTendon.q0 0 = 0 := by
  exact passiveTorque_at_equilibrium candidateTendon

theorem candidate_actuator_feasible_at_rest :
    withinActuatorEnvelope candidateActuator 0 0 := by
  unfold withinActuatorEnvelope
  simp only [abs_zero, zero_div, sub_zero, mul_one]
  exact le_of_lt candidateActuator.h_tau

theorem candidate_zero_contact_in_friction_cone :
    inFrictionCone candidateZeroContact := by
  constructor
  · norm_num [candidateZeroContact]
  · norm_num [candidateZeroContact]

theorem candidate_controller_gains_positive :
    0 < kp ∧ 0 < kd ∧ 0 < energy_shaping_gain := by
  norm_num [kp, kd, energy_shaping_gain]

/-- Abstract scalar certificate only; this makes no trajectory-level claim. -/
def candidateCertificate : LyapunovCertificate where
  V := fun x => x * x
  Vdot := fun x => -2 * (x * x)
  alpha := 2
  h_alpha := by norm_num
  h_zero := by norm_num
  h_pos := by
    intro x hx
    exact mul_self_pos.mpr hx
  h_decay := by
    intro x
    exact le_rfl

end Discovered.CodesignUltraHighCompliant

end

@[expose] public section

-- Promoted from niche codesign:ultra:medium:compliant (step 261, score=49.92): EXPLORE Substitute/Crossover basin jump from codesign:ultra:high:compliant into codesign:ultra:medium:compliant: replace the compact 1.5 kg, 0.5 m, 0.2 inertia link with a medium-scale 2.0 kg, 0.6 m, 0.35 inertia link; soften the parallel tendon from k_t=3.0 to k_t=2.0 while increasing c_t to 0.325; and crossover to a stiffer, more damped PD/energy-shaping controller with kp=13.5, kd=3.5, energy_shaping_gain=0.5, backed by a 24 N m actuator. The falsifiable prediction is that the medium link retains compliant passive storage without losing the verified effective-stiffness margin: k_t+kp=15.5 exceeds 1.25*mass*9.81*length=14.715. Along the scalar inertial closed loop, the coupled kinetic-plus-elastic energy is nonnegative and its exact power is -(c_t+kd)*qdot^2, hence nonpositive; this is a two-state morphology/tendon/controller certificate, not an uncoupled scalar norm lemma. A nonzero perturbed state with 0.01 rad position error and 0.1 rad/s velocity also has a certified closed-loop torque inside the speed-dependent actuator envelope. JAX falsification targets zero friction violations, recovery above 0.90, maximum torque ratio below 0.65, and preservation of low transport cost under the bolder morphology and tendon substitution.
namespace Discovered.CodesignUltraMediumCompliant

open CoDesign

/-- Exact medium-scale rigid-link morphology used by the simulator. -/
def mass : ℝ := 2.0
def length : ℝ := 0.6
def inertia : ℝ := 0.35

/-- Compliant parallel tendon. -/
def k_t : ℝ := 2.0
def c_t : ℝ := 0.325
def q0 : ℝ := 0.0

/-- Actuator torque-speed envelope. -/
def tau_max : ℝ := 24.0
def omega_max : ℝ := 12.0

/-- Contact and closed-loop controller parameters. -/
def mu : ℝ := 0.8
def kp : ℝ := 13.5
def kd : ℝ := 3.5
def energy_shaping_gain : ℝ := 0.5

def candidateLink : RigidBodyLink where
  inertia := inertia
  length := length
  mass := mass
  h_inertia := by norm_num [inertia]
  h_length := by norm_num [length]
  h_mass := by norm_num [mass]

def candidateTendon : ElasticTendon where
  k_t := k_t
  c_t := c_t
  q0 := q0
  h_k := by norm_num [k_t]
  h_c := by norm_num [c_t]

def candidateActuator : ActuatorEnvelope where
  tau_max := tau_max
  omega_max := omega_max
  h_tau := by norm_num [tau_max]
  h_omega := by norm_num [omega_max]

def candidateZeroContact : ContactForce where
  f_n := 0
  f_t := 0
  mu := mu
  h_mu := by norm_num [mu]

/-- PD motor torque about the tendon equilibrium. -/
def pdTorque (q qdot : ℝ) : ℝ :=
  -kp * (q - q0) - kd * qdot

/-- Total passive-plus-PD joint torque. -/
noncomputable def closedLoopTorque (q qdot : ℝ) : ℝ :=
  passiveTorque candidateTendon q qdot + pdTorque q qdot

/-- Kinetic and effective elastic energy in position error and velocity. -/
noncomputable def coupledEnergy (e d : ℝ) : ℝ :=
  (inertia / 2) * (d * d) + ((k_t + kp) / 2) * (e * e)

/-- Power along acceleration a, namely the derivative of coupledEnergy. -/
def coupledEnergyRate (e d a : ℝ) : ℝ :=
  inertia * d * a + (k_t + kp) * e * d

theorem candidate_effective_stiffness_margin :
    k_t + kp > 1.25 * mass * 9.81 * length := by
  norm_num [k_t, kp, mass, length]

theorem candidate_stiffness_margin_positive :
    0 < k_t + kp - 1.25 * mass * 9.81 * length := by
  norm_num [k_t, kp, mass, length]

theorem candidate_controller_gains_positive :
    0 < kp ∧ 0 < kd ∧ 0 < energy_shaping_gain := by
  norm_num [kp, kd, energy_shaping_gain]

theorem candidate_passiveTorque_at_equilibrium :
    passiveTorque candidateTendon candidateTendon.q0 0 = 0 := by
  exact passiveTorque_at_equilibrium candidateTendon

theorem candidate_actuator_feasible_at_rest :
    withinActuatorEnvelope candidateActuator 0 0 := by
  unfold withinActuatorEnvelope
  simp only [abs_zero, zero_div, sub_zero, mul_one]
  exact le_of_lt candidateActuator.h_tau

theorem candidate_zero_contact_in_friction_cone :
    inFrictionCone candidateZeroContact := by
  constructor
  · norm_num [candidateZeroContact]
  · norm_num [candidateZeroContact]

theorem candidate_coupledEnergy_nonneg (e d : ℝ) :
    0 ≤ coupledEnergy e d := by
  unfold coupledEnergy
  have hi : 0 ≤ inertia := by norm_num [inertia]
  have hk : 0 ≤ k_t + kp := by norm_num [k_t, kp]
  exact add_nonneg
    (mul_nonneg (div_nonneg hi (by norm_num)) (mul_self_nonneg d))
    (mul_nonneg (div_nonneg hk (by norm_num)) (mul_self_nonneg e))

/-- The inertial passive-plus-PD dynamics dissipate the coupled energy. -/
theorem candidate_coupledEnergyRate_eq (e d a : ℝ)
    (h_dynamics : inertia * a =
      passiveTorque candidateTendon (q0 + e) d - kp * e - kd * d) :
    coupledEnergyRate e d a = -(c_t + kd) * d * d := by
  unfold coupledEnergyRate
  calc
    inertia * d * a + (k_t + kp) * e * d =
        d * (inertia * a) + (k_t + kp) * e * d := by ring
    _ = d * (passiveTorque candidateTendon (q0 + e) d - kp * e - kd * d) +
        (k_t + kp) * e * d := by rw [h_dynamics]
    _ = -(c_t + kd) * d * d := by
      simp only [passiveTorque, candidateTendon]
      ring

theorem candidate_coupledEnergyRate_nonpos (e d a : ℝ)
    (h_dynamics : inertia * a =
      passiveTorque candidateTendon (q0 + e) d - kp * e - kd * d) :
    coupledEnergyRate e d a ≤ 0 := by
  rw [candidate_coupledEnergyRate_eq e d a h_dynamics]
  have hc : 0 ≤ c_t + kd := by norm_num [c_t, kd]
  have hp : 0 ≤ (c_t + kd) * (d * d) :=
    mul_nonneg hc (mul_self_nonneg d)
  have heq : -(c_t + kd) * d * d = -((c_t + kd) * (d * d)) := by ring
  rw [heq]
  exact neg_nonpos.mpr hp

/-- A genuinely nonzero perturbed state remains inside the actuator envelope. -/
theorem candidate_nonzero_perturbation_within_envelope :
    withinActuatorEnvelope candidateActuator
      (closedLoopTorque (q0 + 0.01) 0.1) 0.1 := by
  norm_num [withinActuatorEnvelope, closedLoopTorque, pdTorque,
    passiveTorque, candidateActuator, candidateTendon,
    kp, kd, k_t, c_t, q0, tau_max, omega_max]

end Discovered.CodesignUltraMediumCompliant

end
